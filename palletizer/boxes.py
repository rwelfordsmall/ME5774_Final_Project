"""ISO 3394 modular box catalog, CSV for I/O, and mislabel/corruption"""
import csv
from dataclasses import dataclass, replace
import numpy as np

MAX_PAYLOAD = 12.0  # kg, UR10e rated for 12.5 so keep 0.5 margin
MIN_MASS = 0.2      # kg, above 0.05 kg pick-station scale noise
MODULE_GAP = 0.01   # m, how big of a gap between boxes, subtracted from ISO module 
                    # so box + 1cm clearance can properly tile 1200 x 800 mm pallet 

# 9 footprints tiling 1200 x 800 mm Euro pallet (always stored as l >= w)
CATALOG_FOOTPRINTS = np.array([
    [0.40, 0.30], [0.40, 0.20], [0.30, 0.30], [0.30, 0.20], [0.30, 0.15],
    [0.20, 0.20], [0.20, 0.15], [0.20, 0.10], [0.15, 0.10],
])
CATALOG_HEIGHTS = np.array([0.10, 0.15, 0.20, 0.25, 0.30])
HELD_OUT_IDX = (1,4) # 400x200 and 300x150 mm are held out of training for OOD evaluation


@dataclass(frozen=True) #frozen makes the Box immutable and hashable
class Box:
    id: int     
    l: float    # m, long horizontal side (at 0 rotation aligns L along pallet x)
    w: float    # m, short horizontal side (by convention L >= w)
    h: float    # height, m
    mass: float # kg

    @property
    def volume(self):
        return self.l * self.w * self.h


def generate(n, rng=None, held_out=None):
    """Draws n independent random boxes from the ISO 3394 catalog.
        held_out=None: all 9 footprints; False: 7 training footprints; True: 2 OOD footprints"""

    rng = np.random.default_rng(rng)
    if held_out is True:
        idx = list(HELD_OUT_IDX)
    elif held_out is False:
        # ensure you don't accidentally overlap
        idx = [k for k in range(len(CATALOG_FOOTPRINTS)) if k not in HELD_OUT_IDX]
    else:
        idx = list(range(len(CATALOG_FOOTPRINTS)))

    fps = CATALOG_FOOTPRINTS[idx] # footprints

    # Pick a random footprint, minus 1cm gap, and an independent random height for each box
    dims = np.column_stack([fps[rng.integers(len(fps), size=n)] - MODULE_GAP, 
                            rng.choice(CATALOG_HEIGHTS, size=n),
                        ])
    dims = np.round(dims, 2)  # avoid floating-point subtraction noise (e.g., 0.40 - 0.01)
    # kg/m^3, nothing exceptionally heavy - allows for good variation at lower end, cap catches higher end
    # Arm capped at 12.5 kg
    density = rng.uniform(200, 800, n)
    mass = np.clip(dims.prod(axis=1) * density, MIN_MASS, MAX_PAYLOAD)
    return [Box(i, *map(float, dims[i]), round(float(mass[i]), 2)) for i in range(n)]


def corrupt(boxes, rate, rng=None):
    """Simulate manifest errors: `rate` fraction of boxes differ by +-0-15% per dimension (rounded to 1 cm)."""
    rng = np.random.default_rng(rng)
    out = []
    for b in boxes:
        if rng.random() < rate:
            l, w, h = np.round(np.array([b.l, b.w, b.h]) * rng.uniform(0.85, 1.15, 3), 2)

            # Make sure l >= w after independent scaling
            b = replace(b, l=float(max(l, w)), w=float(min(l, w)), h=float(h))
        out.append(b)
    return out

def save_csv(boxes, path):
    with open(path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["id", "length", "width", "height", "weight"])
        wr.writerows([b.id, b.l, b.w, b.h, b.mass] for b in boxes)

def load_csv(path):
    boxes = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            l, w, h, m = float(r["length"]), float(r["width"]), float(r["height"]), float(r["weight"])
            if min(l, w, h, m) <= 0:
                raise ValueError(f"box {r['id']} must have positive dimensions and weight")
            boxes.append(Box(int(r["id"]), max(l, w), min(l, w), h, m))
    return boxes