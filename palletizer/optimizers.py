"""Offline layout optimizers: greedy sorts, simulated annealing, pymoo GA, and interlocked layer builder."""
import math
import numpy as np

from .pallet import score as _score

SORT_KEYS = {
    "volume": lambda b: -b.volume,
    "weight": lambda b: -b.mass,
    "density": lambda b: -b.mass / (b.l * b.w),  # planar density: heavy/rigid boxes low
}

def decode(pallet, order):
    """Place boxes in order on a copy of the pallet. Returns (pallet copy, placements, rejected)."""
    p = pallet.copy()
    placements, rejected, failed = [], [], set()
    for b in order:
        key = (b.l, b.w, b.h)
        if key in failed:  # identical size has already failed on the current surface
            rejected.append(b) 
            continue 
        pl = p.best(b)
        if pl:
            p.place(pl)
            placements.append(pl)
            failed.clear()
        else:
            failed.add(key)
            rejected.append(b)
    return p, placements, rejected

def _interlock(p, o):
    """Interlocking sort key: prefer real multi-box bridges, avoid same-size columns & tall spires."""
    on_deck = o.z <= 0.01  # sensed deck reads 1-4 mm
    under = [] if on_deck else p.under(o)
    unbridged = 0 if (on_deck or len(under) >= 2) else 1  # 0 = bridged or on deck, 1 = single-box support
    same = sum((q.nx, q.ny) == (o.nx, o.ny) for q in under)
    spire = 0.0 if on_deck else round(p.spire_height(o), 2)
    return (unbridged, same, spire) + _score(o)

def _fill(p, boxes, level, interlock=False):
    """Place the boxes (one height class) on p, level only, largest footprint first."""
    out, failed = [], set()
    for b in sorted(boxes, key=lambda b: -b.l * b.w):
        key = (b.l, b.w, b.h)
        if key in failed:
            continue
        opts = [o for o in p.options(b, brick=interlock) if abs(o.z - level) < 0.005]  # stay on this flat level
        if opts:
            out.append(min(opts, key=(lambda o: _interlock(p, o)) if interlock else _score))
            p.place(out[-1])
        else:
            failed.add(key)
    return out


def flush_spot(p, box):
    """Where the box is flush most neighbors (then deepest-bottom-left), or None."""
    return min(p.options(box), key=lambda o: (-round(p.flush(o), 1),) + _score(o), default=None)


def layers(pallet, boxes, first=None, interlock=False):
    """Layer builder: fill the lowest open level with whichever box height covers the most area."""
    p, placements, rejected, rest = pallet.copy(), [], [], list(boxes)
    if first:  # during a re-plan, tuck the waiting station box into a flush spot first
        pl = flush_spot(p, first)
        if pl is None:
            rejected.append(first)
        else:
            p.place(pl)
            placements.append(pl)
    while rest:
        # find the lowest surface level where at least one remaining box size still fits
        seen_dims, spots = set(), []
        for b in rest:
            key = (b.l, b.w, b.h)
            if key in seen_dims:
                continue
            seen_dims.add(key)
            if pl := p.best(b):
                spots.append(pl)
        if not spots:
            break
        level = min(pl.z for pl in spots)
        # trial-fill level with each height class and commit the one covering the most area
        classes = {}
        for b in rest:
            classes.setdefault(round(b.h, 3), []).append(b)
        trial = {h: _fill(p.copy(), group, level, interlock) for h, group in classes.items()}
        h = max(trial, key=lambda h: (sum(pl.box.l * pl.box.w for pl in trial[h]), h))
        for pl in trial[h]:
            p.place(pl)
        placements += trial[h]
        done = {pl.box.id for pl in trial[h]}
        rest = [b for b in rest if b.id not in done]
    return p, placements, rejected + rest

def fitness(pallet, order):
    """Lower is better, maximize packed volume, then keep load CoM low."""
    m = decode(pallet, order)[0].metrics()
    return -m["util"] + 0.05 * m["com_z"] / pallet.max_height


def anneal(pallet, boxes, first=None, iters=600, t0=0.02, rng=None, keep_order=False):
    """Simulated annealing over box order; keep_order=True warm-starts from an existing plan."""
    rng = np.random.default_rng(rng)
    head = [first] if first else []
    order = list(boxes) if keep_order else sorted(boxes, key=SORT_KEYS["volume"])
    cur = best_f = fitness(pallet, head + order)
    best = order
    for k in range(iters):
        if len(order) < 2:
            break
        t = t0 * (1 - k / iters) + 1e-9  # linear cooling
        a, b = rng.choice(len(order), 2, replace=False)
        cand = list(order)
        cand[a], cand[b] = cand[b], cand[a]
        f = fitness(pallet, head + cand)
        if f < cur or rng.random() < math.exp((cur - f) / t):  # Metropolis acceptance
            order, cur = cand, f
            if f < best_f:
                best, best_f = cand, f
    return head + best


def genetic(pallet, boxes, first=None, pop=30, gens=25, rng=None, keep_order=False):
    """pymoo GA with OrderCrossover + InversionMutation, seeded with greedy sort orders."""
    from pymoo.algorithms.soo.nonconvex.ga import GA
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.operators.crossover.ox import OrderCrossover
    from pymoo.operators.mutation.inversion import InversionMutation
    from pymoo.optimize import minimize

    head = [first] if first else []
    n = len(boxes)
    if n < 3:
        return head + sorted(boxes, key=SORT_KEYS["volume"])

    class Order(ElementwiseProblem):
        def __init__(self):
            super().__init__(n_var=n, n_obj=1, xl=0, xu=n - 1, vtype=int)

        def _evaluate(self, x, out, *args, **kwargs):
            out["F"] = fitness(pallet, head + [boxes[k] for k in x])

    rng = np.random.default_rng(rng)
    idx = {b: k for k, b in enumerate(boxes)}
    seeds = ([list(range(n))] if keep_order else []) + [[idx[b] for b in sorted(boxes, key=key)] for key in SORT_KEYS.values()]
    x0 = np.array(seeds + [rng.permutation(n) for _ in range(pop - len(seeds))])
    res = minimize(Order(), GA(pop_size=pop, sampling=x0, crossover=OrderCrossover(),
                               mutation=InversionMutation(), eliminate_duplicates=True),
                   ("n_gen", gens), seed=int(rng.integers(1 << 31)), verbose=False)
    return head + [boxes[k] for k in res.X.astype(int)]


def plan(pallet, boxes, method="volume", first=None, rng=None, repair=False):
    """Plan remaining `boxes` on `pallet` (forcing `first` first). repair=True runs fast warm-started GA/SA."""
    rest = [b for b in boxes if first is None or b.id != first.id]
    if method == "fifo":
        order = ([first] if first else []) + rest
    elif method in SORT_KEYS:
        order = ([first] if first else []) + sorted(rest, key=SORT_KEYS[method])
    elif method == "sa":
        order = anneal(pallet, rest, first, rng=rng, **(dict(iters=60, keep_order=True) if repair else {}))
    elif method == "ga":
        order = genetic(pallet, rest, first, rng=rng, **(dict(pop=10, gens=6, keep_order=True) if repair else {}))
    elif method in ("layers", "interlock"):
        return layers(pallet, rest, first, interlock=method == "interlock")[1:]
    else:
        raise ValueError(f"unknown method {method!r}")
    return decode(pallet, order)[1:]