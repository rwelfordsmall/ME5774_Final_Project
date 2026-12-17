"""Beam-search benchmark: brick rule, heuristic beam (no RL), 1-step RL and RL-guided beam on held-out orders.

  python scripts/bench_beam.py        (500 episodes -> results/beam_eval.csv, about 20 min on 14 workers)
"""
import os, sys, time
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
torch.set_num_threads(1)
from palletizer import reach
from palletizer.boxes import generate
from palletizer.cell import DryCell, brick_policy, run_realtime
from palletizer.pallet import Pallet
from palletizer.rl_env import heuristic_beam_policy, load_policy

_cache = {}

def _get_pol(kind, model_path):
    key = (kind, model_path)
    if key not in _cache:
        if kind == "brick":
            _cache[key] = brick_policy
        elif kind == "heur_d2":
            _cache[key] = heuristic_beam_policy(beam=4, depth=2, branch=4)
        elif kind == "rl_d1":
            _cache[key] = load_policy(model_path, beam=1, depth=1)
        elif kind == "rl_d2":
            _cache[key] = load_policy(model_path, beam=4, depth=2, branch=3)
        elif kind == "rl_d3":
            _cache[key] = load_policy(model_path, beam=4, depth=3, branch=3)
    return _cache[key]

def run_one(args):
    mode, arm, model_path, mix, kind, seed = args
    pol = _get_pol(kind, model_path)
    boxes = generate(220, rng=1000 + seed, held_out=(mix == "ood"))
    p = Pallet(max_height=1.2, arm=arm, soft_over=0.15)
    r = run_realtime(DryCell(boxes), p, 4, pol, max_rejects=0, peek=getattr(pol, "peek", 0))
    hi = [(pl, p.supports(i)) for i, pl in enumerate(p.placed) if pl.z >= 0.6]
    hi_n = len(hi)
    hi_br = sum(len(s) >= 2 for _, s in hi) / max(hi_n, 1)
    hi_tw = sum(len(s) == 1 and (s[0].nx, s[0].ny) == (pl.nx, pl.ny) for pl, s in hi) / max(hi_n, 1)
    return dict(
        mode=mode, mix=mix, policy=kind, seed=seed,
        util=r["util"], bridged=r["bridged"], tower=r["tower"], height=r["height"], n=r["n"],
        hi_n=hi_n, hi_bridged=hi_br, hi_tower=hi_tw,
        ms_box=1000.0 * r["plan_time"] / max(r["n"], 1),
    )

if __name__ == "__main__":
    reach.arm_map()
    t0 = time.perf_counter()
    workers = max(1, (os.cpu_count() or 2) - 2)
    configs = [
        ("ur10e", True, "models/ppo_packing.zip"),
        ("gantry", False, "models/ppo_gantry.zip"),
    ]
    kinds = ("brick", "heur_d2", "rl_d1", "rl_d2")
    jobs = [
        (mode, arm, mpath, mix, kind, seed)
        for mode, arm, mpath in configs
        for mix in ("catalog", "ood")
        for kind in kinds
        for seed in range(30)
    ] + [
        (mode, arm, mpath, "catalog", "rl_d3", seed)
        for mode, arm, mpath in configs
        for seed in range(10)
    ]
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for idx, row in enumerate(ex.map(run_one, jobs, chunksize=2), 1):
            rows.append(row)
            if idx % 60 == 0 or idx == len(jobs):
                print(f"  progress: {idx}/{len(jobs)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv("results/beam_eval.csv", index=False)
    cols = ["util", "bridged", "tower", "height", "n", "hi_n", "hi_bridged", "hi_tower", "ms_box"]
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 150)
    print(f"Done {len(jobs)} episodes in {time.perf_counter() - t0:.1f}s ({workers} workers)\n", flush=True)
    print(df.groupby(["mode", "mix", "policy"])[cols].mean().round(3).to_string(), flush=True)
    print("\n=== Paired diffs vs rl_d1 (mean +- SE across 30 seeds) ===", flush=True)
    for mode in ("ur10e", "gantry"):
        for mix in ("catalog", "ood"):
            base = df[(df.mode == mode) & (df.mix == mix) & (df.policy == "rl_d1")].set_index("seed")
            for kind in ("heur_d2", "rl_d2", "rl_d3"):
                cur = df[(df.mode == mode) & (df.mix == mix) & (df.policy == kind)].set_index("seed")
                if cur.empty:
                    continue
                idx = base.index.intersection(cur.index)
                d = cur.loc[idx, ["util", "bridged", "tower", "hi_bridged", "hi_tower"]] - base.loc[idx, ["util", "bridged", "tower", "hi_bridged", "hi_tower"]]
                se = d.std() / np.sqrt(len(d))
                s = "  ".join(f"{c} {d[c].mean():+.3f}+-{se[c]:.3f}" for c in d)
                print(f"{mode:6s} {mix:7s} {kind:7s} - rl_d1 (n={len(idx):2d}):  {s}", flush=True)
