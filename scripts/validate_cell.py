"""MuJoCo cell validation with current defaults: the same calls as scripts/run_cell.py (180 catalog boxes, 1.2 m +
0.15 m, buffer 4, zero rejects), plus the DryCell result of the same order for comparison.
Placement error is horizontal (x, y) only.

  python scripts/validate_cell.py [out csv] [workers]          (results/cell_validation.csv, 15)
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT)
os.chdir(ROOT)

PREDEFINED = ["interlock", "layers", "volume", "ga"]
REALTIME = ["flat", "brick", "interlock", "greedy", "rl"]
SEEDS = [1, 2, 3]


def episode(job):
    mode, planner, seed = job
    from palletizer.boxes import generate
    from palletizer.cell import (DryCell, brick_policy, flat_policy, greedy_policy, interlock_policy,
                                 run_predefined, run_realtime)
    from palletizer.pallet import Pallet
    from palletizer.sim import SimCell
    boxes = generate(180, rng=seed)
    pallet = lambda: Pallet(max_height=1.2, arm=True, soft_over=0.15)
    t0 = time.perf_counter()
    if mode == "predefined":
        run = lambda cell, p: run_predefined(cell, p, boxes, planner, rng=seed)
    else:
        if planner == "rl":
            from palletizer.rl_env import load_policy
            pol = load_policy("models/ppo_packing.zip")
        else:
            pol = dict(flat=flat_policy, brick=brick_policy, interlock=interlock_policy, greedy=greedy_policy)[planner]
        run = lambda cell, p: run_realtime(cell, p, 4, pol, max_rejects=0, peek=getattr(pol, "peek", 0))
    cell = SimCell(boxes, rng=seed)
    try:
        r = run(cell, pallet())
        err = np.linalg.norm(np.array(cell.place_errors)[:, :2], axis=1) * 1000
        sim = dict(collisions=cell.robot.collisions, err_mean=err.mean(), err_max=err.max(),
                   s_per_box=r["robot_time"] / max(r["n"], 1))
    except Exception as e:  # an IK failure etc. is a result too
        r, sim = dict(n=len(cell.place_errors)), dict(error=f"{type(e).__name__}: {e}")
    finally:
        cell.close()
    wall = time.perf_counter() - t0
    dry = run(DryCell(boxes), pallet())
    keep = ["n", "util", "bridged", "tower", "height", "rejected", "leftover", "replans"]
    return (dict(mode=mode, planner=planner, seed=seed, wall_s=wall) | {k: r.get(k) for k in keep} | sim
            | {f"dry_{k}": dry.get(k) for k in ["n", "util", "bridged", "tower"]})


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "results/cell_validation.csv"
    from palletizer import reach
    reach.arm_map()
    jobs = [("predefined", p, s) for p in PREDEFINED for s in SEEDS] + [("realtime", p, s) for p in REALTIME for s in SEEDS]
    jobs.sort(key=lambda j: j[1] != "ga")  # slowest first
    rows = []
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 15) as ex:
        for f in as_completed([ex.submit(episode, j) for j in jobs]):
            rows.append(f.result())
            r = rows[-1]
            print(f"[{len(rows)}/{len(jobs)}] {r['mode']} {r['planner']} seed {r['seed']}: n {r['n']} util {r.get('util')} "
                  f"coll {r.get('collisions')} max {r.get('err_max')} {r.get('error', '')} ({r['wall_s']:.0f} s)", flush=True)
    df = pd.DataFrame(rows).sort_values(["mode", "planner", "seed"])
    df.to_csv(out, index=False)
    print(df.round(3).to_string())
