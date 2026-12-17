# (0,0,0) is origin, far-left corner of the pallet
"""1 cm heightmap pallet state, physical feasibility of stacks, anchor generation, and stacking metrics"""
import math
from dataclasses import dataclass
import numpy as np
from .boxes import Box
from . import reach, scene
import cv2

# m, near-square boxes will reserve a square footprint, hard for the overhead depth 
# camera to tell which side of a 20x19 cm box is longer
SQUARE = 0.015           
MIN_BRIDGE_SHARE = 0.15  # min share off primary support box to count as a real bridge
Z_TOL = 0.008            # m, height tolerance for flush neighbors and support matching

# Pallet is divided into a 1 cm grid (1.20 m x 0.80 m -> 120 x 80 cells)
@dataclass(frozen=True)  # frozen makes Placement immutable and hashable
class Placement:
    box: Box
    i: int                  # starting cell along x (0-119)
    j: int                  # starting cell along y (0-79)
    rot: int                # 0 = l along x (normal), 1 = rotated 90 deg (w along x)
    z: float                # m, bottom height above deck
    nx: int                 # reserved footprint cells along x (includes 1 cm clearance gap)
    ny: int                 # reserved footprint cells along y
    top: float | None=None  # optional camera-measured top (m above deck) in MuJoCo SimCell

    @property
    def dims(self):
        return (self.box.w, self.box.l, self.box.h) if self.rot else (self.box.l, self.box.w, self.box.h)

    @property
    def top_z(self):
        return self.z + self.box.h if self.top is None else self.top

class Pallet:
    def __init__(self, size=(1.2, 0.8), max_height=1.2, res=0.01, gap=0.01, min_support=0.8, 
                 arm=None, soft_over=0.0):
        self.size, self.max_height, self.res = size, max_height, res
        self.gap, self.min_support, self.soft_over = gap, min_support, soft_over
        self.arm = tuple(size) == tuple(scene.PALLET_SIZE) if arm is None else arm
        self.hmap = np.zeros((round(size[0] / res), round(size[1] / res))) # sets up grid
        self.placed = []


    # So planners can simulate hypothetical placements without modifying the actual pallet.
    def copy(self):
        p = Pallet(self.size, self.max_height, self.res, self.gap, self.min_support, self.arm, self.soft_over)
        p.hmap, p.placed = self.hmap.copy(), list(self.placed)
        return p
    
    @property
    def hmap(self):
        return self._hmap


    @hmap.setter
    def hmap(self, value):
        # Replacing hmap invalidates the cached 5 cm arm-clearance grid (_stacks)
        self._hmap, self._stacks = value, None
    
    def footprint(self, box, rot):
        l, w = (box.w, box.l) if rot else (box.l, box.w)
        if abs(box.l - box.w) < SQUARE:
            l = w = max(box.l, box.w)
        # -1e-6 prevents float rounding like 0.40/0.01 = 40.0000000001 from ceil()-ing to 41
        return math.ceil((l + self.gap) / self.res - 1e-6), math.ceil((w + self.gap) / self.res - 1e-6)

    def check(self, box, i, j, rot):
        """ Return Placement if the box fits at (i, j, rot), else None"""
        nx, ny = self.footprint(box, rot)
        # actually on pallet
        if i < 0 or j < 0 or i + nx > self.hmap.shape[0] or j + ny > self.hmap.shape[1]:
            return None

        under = self.hmap[i:i + nx, j:j + ny]
        z = under.max() # box rests on the highest surface/point underneath it
        if z + box.h > self.max_height + self.soft_over + 1e-9: # not over height cap
            return None

        # cells within 5mm of peak height will bear the load
        # closing <=2-cell seams won't turn <50% support into >=80%, fail before you actually do it
        level = under >= z - 0.005
        support = level.mean()
        if support < self.min_support and (support < 0.5 or _close_seams(level).mean() < self.min_support):
            return None

        # CoM balance check: require supported cells on both sides of the box midline in x and y
        ri, rj = level.any(axis=1), level.any(axis=0)
        if not (ri[:(nx+1)//2].any() and ri[(nx)//2:].any() 
                and rj[:(ny+1)//2].any() and rj[(ny)//2:].any()):
            return None

        if self.arm:
            if self._stacks is None:
                self._stacks = reach.stacks(self.hmap, self.res)  # coarse 5 cm heightmap + 3 cm arm margin
            if not reach.clear(self._stacks, ((i + nx / 2) * self.res, (j + ny / 2) * self.res), z + box.h):
                return None

        return Placement(box, i, j, rot, float(z), nx, ny)


    def dead_sliver(self, p, min_box=10):
        """Share of pallet area trapped in unfillable (< min_box cells, narrowest possible box is 10cm) gaps along p's 4 sides against
        pallet walls or boxes sticking above p.z. Zero when p sits flush or leaves >= 10 cm fillable space.""" 
        H = self.hmap
        X, Y = H.shape
        i0, i1, j0, j1 = p.i, min(p.i + p.nx, X), p.j, min(p.j + p.ny, Y)
        dx, dy = i1 - i0, j1 - j0
        thr = p.z + Z_TOL
        dead = 0

        def _gap(occ, wall_dist):
            # distance to the nearest taller neighbor, or to the pallet wall if < min_box away (can't put anything there)
            hit = np.flatnonzero(occ)
            if hit.size:
                return int(hit[0])
            return wall_dist if wall_dist < min_box else 0

        # scan outward from each of the 4 sides ([::-1] scans left/back moving away from the box)
        if i0 > 0:
            dead += _gap((H[max(0, i0 - min_box):i0, j0:j1] > thr).any(axis=1)[::-1], i0) * dy
        if i1 < X:
            dead += _gap((H[i1:min(X, i1 + min_box), j0:j1] > thr).any(axis=1), X - i1) * dy
        if j0 > 0:
            dead += _gap((H[i0:i1, max(0, j0 - min_box):j0] > thr).any(axis=0)[::-1], j0) * dx
        if j1 < Y:
            dead += _gap((H[i0:i1, j1:min(Y, j1 + min_box)] > thr).any(axis=0), Y - j1) * dx
        return dead / (X * Y)

    def place (self, p):
        self._hmap[p.i:p.i + p.nx, p.j:p.j + p.ny] = p.top_z
        self._stacks = None # reset stacks
        self.placed.append(p)

    def anchors(self, brick=False):
        """Extreme-point anchors: pallet corners/corners next to and on top of
        each placed box, brick=True adds half-box edges and center offsets so boxes can use seams"""
        pts = {(0,0)}
        for p in self.placed:
            # candidate anchors, drop duplicates
            pts |= {(p.i + p.nx, p.j), (p.i, p.j+p.ny), (p.i + p.nx, 0), 
                    (0, p.j + p.ny), (p.i, p.j)}
            if brick:
                hi, hj = p.i + p.nx // 2, p.j + p.ny // 2
                pts |= {(hi, p.j), (p.i, hj), (hi, hj)} # non duplicates
        return pts
        

    def options(self, box, brick=False, right_align=False):
        """ All possible placements of the box at candidate anchors"""
        X, Y = self.hmap.shape
        rots = (0, ) if self.footprint(box, 0) == self.footprint(box, 1) else (0, 1)
        base = self.anchors(brick)
        out = []
        for rot in rots:
            pts = base
            # Right align helps support the 4-corner anchors in rl
            if right_align:
                nx, ny = self.footprint(box, rot)
                # anchors flush with the right/front pallet walls and opposing faces of placed boxes
                extra = {(X - nx, 0), (0, Y - ny), (X - nx, Y - ny)}
                for q in self.placed:
                    extra |= {(X - nx, q.j), (q.i, Y - ny), (q.i - nx, q.j), (q.i, q.j - ny),
                                (q.i + q.nx - nx, q.j), (q.i, q.j + q.ny - ny)}
                pts = base | extra
            for i, j in pts:
                if (p := self.check(box, i, j, rot)):
                    out.append(p)
        return out

    def best(self, box):
        """Deepest/bottom/left rule: lowest z, then farthest from robot (small j), then small i."""
        return min(self.options(box), key=score, default=None)

    def center(self, p):
        return np.array([(p.i + p.nx / 2) * self.res, (p.j + p.ny / 2) * self.res, 
                         p.z + p.box.h / 2])

    def metrics(self):
        L, W = self.size
        if not self.placed:
            return dict(n=0, volume=0.0, util=0.0, util_height=0.0, height=0.0, com_z=0.0, com_offset=0.0,
                    bridged=0.0, unbridged=0.0, tower=0.0, seam=0.0)
        vol = sum(p.box.volume for p in self.placed)
        top = max(p.z + p.box.h for p  in self.placed)
        m = np.array([p.box.mass for p in self.placed])
        com = m @ np.array([self.center(p) for p in self.placed]) / m.sum() if m.sum() > 0 else np.zeros(3)        
        return dict(n=len(self.placed), volume=vol, util=vol / (L * W * self.max_height),
                    util_height=vol / (L * W * top), height=top, com_z=float(com[2]),
                    com_offset=float(math.hypot(com[0] - L / 2, com[1] - W / 2))) | self.stacking()



    def flush(self, p):
        """Make sure cells bordering placement (p) are level with its top, pallet edges count as level"""
        top, H = p.top_z, self.hmap
        X,Y = H.shape
        # make sure to bound within pallet
        i0, i1, j0, j1 = p.i, min(p.i + p.nx, X), p.j, min(p.j + p.ny, Y)
        dx, dy = i1 - i0, j1 - j0
        total = 2* (dx + dy)
        if total <= 0:
            return 0.0

        # Count the flush cells along each side, including pallet edges
        level = int((np.abs(H[i0 - 1, j0:j1] - top) < Z_TOL).sum()) if i0 > 0 else dy
        level += int((np.abs(H[i1, j0:j1] - top) < Z_TOL).sum()) if i1 < X else dy
        level += int((np.abs(H[i0:i1, j0 - 1] - top) < Z_TOL).sum()) if j0 > 0 else dx
        level += int((np.abs(H[i0:i1, j1] - top) < Z_TOL).sum()) if j1 < Y else dx
        return level / total

    def support_shares(self, p, placed=None):
        if p.z <= 0.01:
            return []
        area = max((p.nx - 1) * (p.ny - 1), 1)  # exclude 1 cm margin for footprint
        pairs = []
        for q in (self.placed if placed is None else placed):
            if abs(q.top_z - p.z) >= Z_TOL:
                continue
            gx = min(p.i + p.nx, q.i + q.nx) - max(p.i, q.i)
            gy = min(p.j + p.ny, q.j + q.ny) - max(p.j, q.j)
            if gx > 1 and gy > 1:  # exclude 1 cm clearance-only edge grazes
                pairs.append((q, ((gx - 1) * (gy - 1)) / area))
        pairs.sort(key=lambda x: -x[1])

        # count as bridged if secondary supports carry >= MIN_BRIDGE_SHARE, else primary support
        if len(pairs) >= 2 and sum(s for _, s in pairs[1:]) >= MIN_BRIDGE_SHARE:
            return [(q, s) for q, s in pairs if s >= 0.05]
        return pairs[:1]

    # What placed boxes placement actually rests on
    def under(self, p, placed=None):
        return [q for q, _ in self.support_shares(p, placed)]

    def spire_height(self, p, placed=None):
        """Height (m) of the unbridged, single-box chain directly under p (0 if on deck or bridged)."""
        pool = self.placed if placed is None else placed
        u = self.under(p, pool)
        if len(u) != 1:
            return 0.0
        h, cur = 0.00, u[0]
        seen = set()
        # find out how tall the tower is
        while cur is not None and id(cur) not in seen:
            seen.add(id(cur))
            h += cur.box.h
            if cur.z <= 0.01:
                break
            idx = next((k for k, q in enumerate(pool) if q is cur), len(pool))
            below = self.under(cur, pool[:idx])
            if len(below) != 1:
                break
            cur = below[0]
        return h

    def supports(self, k):
        """What the k-th box rests on"""
        return self.under(self.placed[k], self.placed[:k])

    def stacking(self):
        """Gets num/share bridged (resting on >=2 boxes meaningfully), unbridged (1 box),
        and tower (same footprint)"""
        sup = [(p, self.supports(k)) for k, p in enumerate(self.placed) if p.z > 0.01]
        n = max(len(sup), 1)
        foot = sum(p.nx * p.ny for p in self.placed) * self.res**2
        return dict(bridged=sum(len(s) >= 2 for _, s in sup) / n,
                    unbridged=sum(len(s) == 1 for _, s in sup) / n,
                    tower=sum(len(s) == 1 and (s[0].nx, s[0].ny) == (p.nx, p.ny) for p, s in sup) / n,
                    seam=1 - sum(p.box.l * p.box.w for p in self.placed) / foot if foot else 0.0)

    def border_mean(self, p):
        """Mean height of cells bordering placement, pallet edges count as flush"""
        top, H = p.top_z, self.hmap
        X, Y = H.shape
        i0, i1, j0, j1 = p.i, min(p.i + p.nx, X), p.j, min(p.j + p.ny, Y)
        dx, dy = i1 - i0, j1 - j0
        total = 2 * (dx + dy)
        if total <= 0:
            return top
        s = float(H[i0 - 1, j0:j1].sum()) if i0 > 0 else top * dy
        s += float(H[i1, j0:j1].sum()) if i1 < X else top * dy
        s += float(H[i0:i1, j0 - 1].sum()) if j0 > 0 else top * dx
        s += float(H[i0:i1, j1].sum()) if j1 < Y else top * dx
        return s / total

    def wall_contact(self, p):
        """Share of placements perimeter flush with pallet edges (0 = interior, 0.5 = corner)"""
        X, Y = self.hmap.shape
        i0, i1, j0, j1 = p.i, min(p.i + p.nx, X), p.j, min(p.j + p.ny, Y)
        dx, dy = i1 - i0, j1 - j0
        total = 2 * (dx + dy)
        if total <= 0:
            return 0.0
        w = (dy if i0 == 0 else 0) + (dy if i1 == X else 0) + (dx if j0 == 0 else 0) + (dx if j1 == Y else 0)
        return w / total
    

    def plateau_area(self, p):
        """% of pallet area in a connected flat plateau at p's new top (p.top_z +- Z_TOL), for the 4-connected"""
        top = p.z + p.box.h
        flat = (np.abs(self.hmap - top) < Z_TOL).astype(np.uint8)
        flat[p.i:p.i + p.nx, p.j:p.j + p.ny] = 1
        _, labels = cv2.connectedComponents(flat, connectivity=4)
        return float((labels == labels[p.i, p.j]).sum()) / flat.size

    
# Helpers, not part of Pallet class

def _close_seams(supported):
    """Fill gaps of at most 2 cells between supported cells"""
    m = supported
    g = m.copy()  # grow and shrink by one cell along rows...
    g[1:] |= m[:-1]
    g[:-1] |= m[1:]
    m = g.copy()
    m[1:] &= g[:-1]
    m[:-1] &= g[1:]
    g = m.copy()  # then along columns...
    g[:, 1:] |= m[:, :-1]
    g[:, :-1] |= m[:, 1:]
    out = g.copy()
    out[:, 1:] &= g[:, :-1]
    out[:, :-1] &= g[:, 1:]
    return out


def score(p):
    return (round(p.z, 3), p.j, p.i)

