"""Pack a pallet with any real-time policy and shake-test its physical stability in MuJoCo.

  python scripts/shake_test.py --planner rl --viewer --speed 0.7
  python scripts/shake_test.py --planner flat --gantry --viewer --seed 1000
  python scripts/shake_test.py --bench --seeds 15
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from palletizer import reach  # noqa: E402
from palletizer.boxes import generate  # noqa: E402
from palletizer.cell import DryCell, brick_policy, flat_policy, greedy_policy, interlock_policy, run_realtime  # noqa: E402
from palletizer.pallet import Pallet  # noqa: E402
from palletizer.rl_env import heuristic_beam_policy, load_policy  # noqa: E402
from palletizer.stability import shake_test  # noqa: E402

_POL = {}


def _policy(name, gantry=False, model=None):
    key = (name, gantry, model)
    if key not in _POL:
        if name == "rl":
            _POL[key] = load_policy(model or ("models/ppo_gantry.zip" if gantry else "models/ppo_packing.zip"))
        elif name == "beam":
            _POL[key] = heuristic_beam_policy(beam=4, depth=2, branch=4)
        else:
            _POL[key] = {"flat": flat_policy, "brick": brick_policy,
                         "interlock": interlock_policy, "greedy": greedy_policy}[name]
    return _POL[key]


def _run_one(args):
    mode, gantry, name, seed, max_g, duration, max_h, soft_over = args
    pol = _policy(name, gantry=gantry)
    boxes = generate(220, rng=1000 + seed, held_out=False)
    p = Pallet(max_height=max_h, arm=not gantry, soft_over=soft_over)
    r = run_realtime(DryCell(boxes), p, 4, pol, max_rejects=0, peek=getattr(pol, "peek", 0))
    st = shake_test(p.placed, max_g=max_g, duration=duration)
    return dict(mode=mode, policy=name, seed=seed, util=r["util"], bridged=r["bridged"],
                tower=r["tower"], height=r["height"], **st)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--planner", choices=["flat", "brick", "interlock", "greedy", "beam", "rl"], default="rl")
    ap.add_argument("--gantry", action="store_true", help="pack without UR10e arm limits")
    ap.add_argument("--model", default=None)
    ap.add_argument("--max-height", type=float, default=1.2)
    ap.add_argument("--soft-over", type=float, default=0.15)
    ap.add_argument("--max-g", type=float, default=0.50, help="peak lateral shake acceleration in g")
    ap.add_argument("--duration", type=float, default=5.0, help="shake ramp duration (s)")
    ap.add_argument("--seed", type=int, default=None, help="RNG seed (default: random each run)")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--snapshot", help="save PNG after shake")
    ap.add_argument("--bench", action="store_true", help="benchmark flat/brick/interlock/beam/rl over --seeds orders")
    ap.add_argument("--seeds", type=int, default=15)
    ap.add_argument("--out", default="results/shake_eval.csv")
    args = ap.parse_args()

    if args.bench:
        reach.arm_map()
        t0 = time.perf_counter()
        workers = max(1, (os.cpu_count() or 2) - 2)
        jobs = [
            (mode, gantry, name, s, args.max_g, args.duration, args.max_height, args.soft_over)
            for mode, gantry in (("ur10e", False), ("gantry", True))
            for name in ("flat", "brick", "interlock", "beam", "rl")
            for s in range(args.seeds)
        ]
        with ProcessPoolExecutor(workers) as ex:
            df = pd.DataFrame(ex.map(_run_one, jobs, chunksize=2))
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False)
        cols = ["util", "bridged", "tower", "height", "static_fallen", "a_fail_g", "a_10pct_g", "fallen_pct"]
        pd.set_option("display.max_columns", 20)
        pd.set_option("display.width", 140)
        print(f"Shake benchmark ({len(jobs)} stacks) done in {time.perf_counter() - t0:.1f}s -> {args.out}\n")
        print(df.groupby(["mode", "policy"])[cols].mean().round(3).to_string())
        return

    seed = int(np.random.default_rng().integers(0, 2**31 - 1)) if args.seed is None else args.seed
    print(f"seed: {seed}")
    pol = _policy(args.planner, gantry=args.gantry, model=args.model)
    boxes = generate(220, rng=seed, held_out=False)
    p = Pallet(max_height=args.max_height, arm=not args.gantry, soft_over=args.soft_over)
    r = run_realtime(DryCell(boxes), p, 4, pol, max_rejects=0, peek=getattr(pol, "peek", 0))
    st = shake_test(p.placed, max_g=args.max_g, duration=args.duration,
                    viewer=args.viewer, speed=args.speed, snapshot=args.snapshot)
    print(f"packed: n={r['n']} util={r['util']:.3f} h={r['height']:.2f}m bridged={r['bridged']:.3f} tower={r['tower']:.3f}")
    print(f"shake (0 -> {args.max_g:.2f}g): {st}")


if __name__ == "__main__":
    main()
