"""Arm-clearance map: how low the UR10e's links come over each 5 cm pallet cell during placement."""
import math
import os
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

from . import scene
from .robot import GAP, HOME, Robot

CELL = 0.05  # m: map resolution
TOPS = np.round(np.concatenate([[0.02], np.arange(0.05, 1.351, 0.05)]), 3)  # up to 1.20 + 0.15 m soft cap
LIFT = 0.30  # m: descent segment checked above box top
MARGIN = 0.03  # m: clearance kept between arm capsules and stacks
CACHE = Path(__file__).resolve().parents[1] / "models" / "arm_map.npz"


def _key():
    """Rebuild cache automatically if cell layout or gripper length changes."""
    return np.array([scene.PEDESTAL_H, scene.PEDESTAL_HALF, scene.DECK_Z, *scene.PALLET_CENTER, *scene.PALLET_SIZE,
                     GAP, CELL, LIFT, *TOPS])


def _arm_low(m, d, caps, centers):
    """Lowest arm point (m above deck) over each 5 cm map cell for the current pose."""
    low = np.full(len(centers), np.inf)
    for g in caps:
        r, hl = m.geom_size[g][:2]
        axis = d.geom_xmat[g].reshape(3, 3)[:, 2]
        pts = d.geom_xpos[g] + np.linspace(-hl, hl, 9)[:, None] * axis  # 9 samples along capsule axis
        xy = np.c_[pts[:, 0] - scene.PALLET_ORIGIN[0], scene.PALLET_ORIGIN[1] - pts[:, 1]]
        near = np.linalg.norm(centers[None] - xy[:, None], axis=2) < r + CELL / math.sqrt(2)
        z = np.where(near, (pts[:, 2] - r - scene.DECK_Z)[:, None], np.inf).min(axis=0)
        low = np.minimum(low, z)
    return low


def compute():
    """low[ti, tj, k, ci, cj]: lowest arm height over cell (ci, cj) while placing at (ti, tj, TOPS[k]); -1 if unreachable."""
    m = scene.build([])
    r = Robot(m, mujoco.MjData(m))
    caps = [g for g in range(m.ngeom) if r.link_mask[m.geom_bodyid[g]] and m.geom_group[g] == 3]
    nx, ny = round(scene.PALLET_SIZE[0] / CELL), round(scene.PALLET_SIZE[1] / CELL)
    centers = np.array([((i + 0.5) * CELL, (j + 0.5) * CELL) for i in range(nx) for j in range(ny)])
    zs = np.unique(np.round(np.r_[np.arange(TOPS[-1] + LIFT, TOPS[0] - 1e-9, -0.025), TOPS], 4))[::-1]
    low = np.full((nx, ny, len(TOPS), nx, ny), -1.0, np.float32)
    for ti in range(nx):
        for tj in range(ny):
            w = scene.pallet_to_world([(ti + 0.5) * CELL, (tj + 0.5) * CELL, 0])
            pan = math.atan2(w[1], w[0]) - math.pi
            q, poses = HOME.copy(), {}
            q[0] = pan
            for z in zs:
                qz = r.ik(w + [0, 0, z + GAP], pan + math.pi / 2, q)
                if qz is None:
                    continue
                q, poses[z] = qz, _arm_low(m, r.scratch, caps, centers)
            for k, top in enumerate(TOPS):
                seen = [v for z, v in poses.items() if top - 1e-6 <= z <= top + LIFT + 1e-6]
                if top in poses and seen:
                    low[ti, tj, k] = np.min(seen, axis=0).reshape(nx, ny)
    return low


@lru_cache(maxsize=1)
def arm_map():
    key = _key()
    if CACHE.exists():
        with np.load(CACHE) as f:
            if f["key"].shape == key.shape and np.allclose(f["key"], key):
                return f["low"]
    low = compute()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    tmp = CACHE.with_name(f"{CACHE.stem}.{os.getpid()}.tmp.npz")  # atomic rename for parallel workers
    np.savez_compressed(tmp, low=low, key=key)
    os.replace(tmp, CACHE)
    return low


def stacks(hmap, res):
    """Downsample heightmap to 5 cm map resolution and pre-add MARGIN."""
    f = round(CELL / res)
    return hmap.reshape(hmap.shape[0] // f, f, hmap.shape[1] // f, f).max(axis=(1, 3)) + MARGIN


def clear(stacks, center, top):
    """True if every stack cell stays MARGIN below the arm during placement at (center, top)."""
    low = arm_map()
    nx, ny = low.shape[:2]
    ti = min(max(int(center[0] / CELL), 0), nx - 1)
    tj = min(max(int(center[1] / CELL), 0), ny - 1)
    k = max(int(np.searchsorted(TOPS, top + 1e-9)) - 1, 0)
    return bool((stacks < low[ti, tj, k]).all())

def arm_shadow(hmap, p):
    """Fraction of pallet area behind placement p (farther from robot, j < p.j) sitting > 5 cm below p's new top.
    Teaches the UR10e RL policy to build back-to-front instead of raising a tall front wall."""
    if p.j <= 0:
        return 0.0
    X, Y = hmap.shape
    top = p.z + p.box.h
    i0, i1 = max(0, p.i - 5), min(X, p.i + p.nx + 5)
    behind = hmap[i0:i1, :p.j]
    return float((behind < top - 0.05).sum()) / (X * Y)
