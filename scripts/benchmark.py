"""Packing-only benchmark on DryCell (no physics) across offline, mislabel-error, and real-time modes.

  python scripts/benchmark.py --seeds 5
Writes results/benchmark.csv, results/offline_methods.png, and results/realtime_buffer.png.
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from palletizer import reach  # noqa: E402
from palletizer.boxes import corrupt, generate  # noqa: E402
from palletizer.cell import DryCell, brick_policy, flat_policy, greedy_policy, interlock_policy, run_predefined, run_realtime  # noqa: E402
from palletizer.pallet import Pallet  # noqa: E402

METHODS = ["fifo", "density", "weight", "volume", "sa", "ga", "layers", "interlock"]
ERROR_METHODS = ["volume", "ga", "interlock"]
_policies = {}


def policy(name, model_path="models/ppo_packing.zip"):
    key = (name, model_path) if name == "rl" else name
    if key not in _policies:  # loaded once per worker process
        if name == "rl":
            from palletizer.rl_env import load_policy
            _policies[key] = load_policy(model_path)
        else:
            _policies[key] = {"greedy": greedy_policy, "flat": flat_policy, "interlock": interlock_policy,
                              "brick": brick_policy}[name]
    return _policies[key]


def job(args, exp, seed, method, extra):
    """One benchmark run; returns its result row."""
    boxes = generate(args.n, rng=seed)
    pallet = Pallet(max_height=args.max_height, arm=not args.gantry, soft_over=args.soft_over)
    if exp == "offline":
        r = run_predefined(DryCell(boxes), pallet, boxes, method, rng=seed)
        return dict(exp=exp, method=method, seed=seed) | r
    if exp == "errors":
        r = run_predefined(DryCell(corrupt(boxes, extra, rng=seed)), pallet, boxes, method, rng=seed)
        return dict(exp=exp, method=method, seed=seed, error_rate=extra) | r
    pol = policy(method, args.model)
    r = run_realtime(DryCell(boxes), pallet, extra, pol, peek=getattr(pol, "peek", 0))
    return dict(exp=exp, method=method, seed=seed, buffer=extra) | r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n", type=int, default=250, help="boxes per order (more than fit on one pallet)")
    ap.add_argument("--gantry", action="store_true", help="top-down gantry mode (arm=False)")
    ap.add_argument("--model", default=None, help="RL model zip path")
    ap.add_argument("--max-height", type=float, default=1.2)
    ap.add_argument("--soft-over", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="parallel processes")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    args.model = args.model or ("models/ppo_gantry.zip" if args.gantry else "models/ppo_packing.zip")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.gantry:
        reach.arm_map()  # build/verify cache before spawning the workers

    names = ["greedy", "flat", "brick", "interlock"] + (["rl"] if Path(args.model).exists() else [])
    jobs = [("offline", s, m, None) for s in range(args.seeds) for m in METHODS]
    jobs += [("errors", s, m, rate) for s in range(args.seeds) for rate in (0.0, 0.1, 0.3) for m in ERROR_METHODS]
    jobs += [("realtime", s, m, k) for s in range(args.seeds) for m in names for k in (0, 1, 2, 4)]
    jobs.sort(key=lambda j: j[2] not in ("ga", "sa"))  # schedule slowest runs first
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        futures = [ex.submit(job, args, *j) for j in jobs]
        for k, f in enumerate(as_completed(futures), 1):
            rows.append(f.result())
            r = rows[-1]
            print(f"[{k}/{len(jobs)}] {r['exp']} {r['method']} seed {r['seed']}: util {r['util']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "benchmark.csv", index=False)
    cols = ["util", "n", "bridged", "tower", "height", "com_z", "replans", "rejected", "buffer_moves", "robot_time", "plan_time"]
    for exp, g in df.groupby("exp"):
        keys = [c for c in ["method", "error_rate", "buffer"] if g[c].notna().any()]
        print(f"\n== {exp} (mean over {args.seeds} seeds) ==")
        print(g.groupby(keys)[[c for c in cols if g[c].notna().any()]].mean().round(3).to_string())

    off = df[df.exp == "offline"].assign(method=lambda x: pd.Categorical(x.method, METHODS)).groupby("method", observed=True)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(off.util.mean().index, off.util.mean(), yerr=off.util.std(), capsize=3, color="#4C78A8")
    ax.set(ylabel="volume utilization", title="Offline layout methods (predefined manifest)")
    fig.tight_layout()
    fig.savefig(out / "offline_methods.png", dpi=150)

    rt = df[df.exp == "realtime"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.5))
    for name, g in rt.groupby("method"):
        m = g.groupby("buffer")[["util", "robot_time"]].mean()
        axs[0].plot(m.index, m.util, "o-", label=name)
        axs[1].plot(m.index, m.robot_time / g.groupby("buffer").n.mean(), "o-", label=name)
    axs[0].set(xlabel="buffer size K", ylabel="volume utilization", title="Real-time mode")
    axs[1].set(xlabel="buffer size K", ylabel="robot time per packed box (s)")
    axs[0].legend()
    fig.tight_layout()
    fig.savefig(out / "realtime_buffer.png", dpi=150)
    print(f"\nwrote {out}/benchmark.csv and plots")


if __name__ == "__main__":
    main()
