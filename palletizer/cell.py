"""Controllers and executors for the adaptive palletizing cell.

    Executor interface shared by DryCell, GantryCell, and SimCell:
    arrive(box_id=None) -> Box | None
    peek(k)             -> list[Box]
    place(src, pl)      -> np.ndarray | None
    to_buffer(src, slot), reject(src), time
"""

import time
from dataclasses import replace

import numpy as np

from .pallet import Z_TOL
from .optimizers import _interlock, flush_spot, plan


# Mean SimCell cycle times per action (s, measured at vmax = 2 rad/s with half-speed descents)
T_ARRIVE, T_PALLET, T_BUFFER, T_REJECT = 2.0, 8.5, 8.4, 2.0

class DryCell:
    def __init__(self, boxes):
        self.truth = {b.id: b for b in boxes}
        self.stream = [b.id for b in boxes]
        self.time = 0.0

    def peek(self, k):
        """Next k boxes approaching on the conveyor (read-only lookahead)."""
        return [self.truth[i] for i in self.stream[:k] if i in self.truth]

    # move box into station (conveyor)
    def arrive(self, box_id=None):
        if box_id is None:
            box_id = self.stream.pop(0) if self.stream else None
        if box_id in self.truth:
            self.time += T_ARRIVE
            return self.truth[box_id]
        return None

    def place(self, src, placement):
        self.time += T_PALLET

    def to_buffer(self, src, slot):
        self.time += T_BUFFER

    def reject(self, src):
        self.time += T_REJECT

def _commit(pallet, placement, measured):
    """Update the planners pallet after a placement, sensed heightmap if 
    cell returns one"""
    if measured is None:
        pallet.place(placement)
    else:
        # get part of height map the new box covers
        interior = measured[placement.i:placement.i + max(placement.nx - 1, 1), 
                            placement.j:placement.j + max(placement.ny - 1, 1)]
        top = float(np.median(interior)) if interior.size else placement.top_z # median of interior to ignore noisy edges
        # new placement with top, can't sit more than 1cm below planned top
        placement = replace(placement, top=max(top, placement.z + placement.box.h - 0.01)) 

        # Keep every placed footprint (1cm clearance included) at least at its top so neighbors won't clip it
        hm = measured.copy()
        for q in pallet.placed + [placement]:
            cells = hm[q.i:q.i + q.nx, q.j:q.j + q.ny] 
            np.maximum(cells, q.top_z, out=cells) # make sure heights are correct
        pallet.hmap = hm
        pallet.placed.append(placement)

def _mismatch(a, b, tol):
    return max(abs(a.l - b.l), abs(a.w - b.w), abs(a.h - b.h)) > tol

def run_predefined(cell, pallet, manifest, method="volume", tol=0.01, rng=None):
    """Known manifest: plan up front, check each sensed arrival, repair locally or re-plan if off-size/missing."""
    t0 = time.perf_counter()
    pending, left = plan(pallet, manifest, method, rng=rng)
    station_rejected = 0
    log = dict(replans=0, repairs=0, rejected=len(left), missing=0, plan_time=time.perf_counter() - t0)
    while pending:
        pl = pending.pop(0)
        box = cell.arrive(pl.box.id)
        if box is None:
            log["missing"] += 1
            stale = True
        else:
            box = replace(box, l=max(box.l, box.w), w=min(box.l, box.w))
            close = not _mismatch(box, pl.box, tol)
            now = pallet.check(pl.box if close else box, pl.i, pl.j, pl.rot)
            stale = not close or now is None or abs(now.z - pl.z) > tol  # re-plan if size, spot, or height drifted
            if not close and method in ("layers", "interlock") and (spot := flush_spot(pallet, box)):
                # local repair: tuck off-size box into a flush spot without scrambling interlocked layers (#35)
                log["repairs"] += 1
                _commit(pallet, spot, cell.place("station", spot))
                continue
        if stale:
            t0 = time.perf_counter()
            rest = [p.box for p in pending] + left
            pending, left = plan(pallet, ([box] if box else []) + rest, method, first=box, rng=rng, repair=True)
            log["replans"] += 1
            log["plan_time"] += time.perf_counter() - t0
            if box is None:
                log["rejected"] = station_rejected + len(left)
                continue
            if not pending or pending[0].box.id != box.id:  # sensed box fits nowhere -> reject & drop ID
                left = [b for b in left if b.id != box.id]
                station_rejected += 1
                log["rejected"] = station_rejected + len(left)
                cell.reject("station")
                continue
            log["rejected"] = station_rejected + len(left)
            pl = pending.pop(0)
        else:
            pl = now  # place at measured surface height now.z
        _commit(pallet, pl, cell.place("station", pl))
    return log | pallet.metrics() | dict(robot_time=cell.time)

# keep candidate (box, placement) pairs within Z_TOL of the lowest available z
def _lowest_band(opts):
    z0 = min(pl.z for _, pl in opts)
    return z0, [o for o in opts if o[1].z <= z0 + Z_TOL]

# Real-time non-RL baseline policy
def greedy_policy(pallet, boxes, right_align=False):
    """Real-time baseline: lowest band first, then biggest footprint, then deepest-left."""
    opts = [(b, pl) for b in boxes for pl in pallet.options(b, right_align=right_align)]
    if not opts:
        return None
    _, low = _lowest_band(opts)
    # negative area so largest footprint wins, then j and i as tie-breakers (deepest-left)
    return min(low, key=lambda o: (-o[0].l * o[0].w, o[1].j, o[1].i))

def run_realtime(cell, pallet, buffer_size=4, policy=greedy_policy, max_rejects=0, peek=0):
    """FIFO conveyor + K set-aside buffer slots; max_rejects=0 closes the pallet when nothing fits,
    with optional upstream conveyor peek."""
    buffer, log = {}, dict(rejected=0, buffer_moves=0, plan_time=0.0, leftover=0)
    station = cell.arrive()
    while station or buffer:
        if station and len(buffer) < buffer_size:  # fill empty buffer slots before choosing
            slot = min(set(range(buffer_size)) - set(buffer))
            cell.to_buffer("station", slot)
            buffer[slot] = station
            log["buffer_moves"] += 1
            station = cell.arrive()
            continue  # fill all buffer_size slots before planning
        t0 = time.perf_counter()
        cands = ([station] if station else []) + list(buffer.values())
        choice = policy(pallet, cands, cell.peek(peek)) if peek else policy(pallet, cands)
        log["plan_time"] += time.perf_counter() - t0

        if choice:
            box, pl = choice
            if station is not None and box.id == station.id:
                _commit(pallet, pl, cell.place("station", pl))
            else:
                slot = next(s for s, b in buffer.items() if b.id == box.id)
                _commit(pallet, pl, cell.place(("buffer", slot), pl))
                del buffer[slot]
                if station:  # move station box into freed slot so the conveyor can advance
                    cell.to_buffer("station", slot)
                    buffer[slot] = station
                    log["buffer_moves"] += 1
            station = cell.arrive()
        elif station is None or (max_rejects is not None and log["rejected"] >= max_rejects):
            log["leftover"] = len(buffer) + (station is not None)
            break
        else:
            cell.reject("station")
            log["rejected"] += 1
            station = cell.arrive()

    return log | pallet.metrics() | dict(robot_time=cell.time)

# Non-RL policies for comparison
def flat_policy(pallet, boxes, right_align=False):
    """Build flat layers: lowest band, then most level with neighbors (flush), then biggest footprint."""
    opts = [(b, pl) for b in boxes for pl in pallet.options(b, right_align=right_align)]
    if not opts:
        return None
    _, low = _lowest_band(opts)
    return min(low, key=lambda o: (-round(pallet.flush(o[1]), 1), -o[0].l * o[0].w, o[1].j, o[1].i))


def interlock_policy(pallet, boxes, right_align=False):
    """Lowest band, then bridging and spire avoidance, then flush, then biggest footprint."""
    opts = [(b, pl) for b in boxes for pl in pallet.options(b, right_align=right_align)]
    if not opts:
        return None
    _, low = _lowest_band(opts)
    return min(low, key=lambda o: _interlock(pallet, o[1])[:3] + (-round(pallet.flush(o[1]), 1), -o[0].l * o[0].w, o[1].j, o[1].i))

def brick_key(pallet, o, z_ref=None):
    """Sort key: lowest band, flush, bridging and spire avoidance, low protrusion above neighbors, size."""
    b, pl = o
    z_band = 0 if (z_ref is not None and pl.z <= z_ref + Z_TOL) else round(pl.z, 2)  # group lowest Z_TOL into band 0
    protrude = round(max(pl.top_z - pallet.border_mean(pl), 0.0), 2)
    return (z_band, -round(pallet.flush(pl), 1)) + _interlock(pallet, pl)[:3] + (protrude, -b.l * b.w, pl.j, pl.i)

def brick_policy(pallet, boxes, right_align=False):
    """Flat policy + brick-bond half-box anchors and real bridging/spire avoidance as tie-break"""
    opts = [(b, pl) for b in boxes for pl in pallet.options(b, brick=True, right_align=right_align)]
    if not opts:
        return None
    z0, low = _lowest_band(opts)
    return min(low, key=lambda o: brick_key(pallet, o, z0))



