"""Run one palletizing episode in MuJoCo.

  python scripts/run_cell.py --gantry --viewer --speed 15
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from palletizer import scene  # noqa: E402
from palletizer.boxes import generate, corrupt, load_csv  # noqa: E402
from palletizer.cell import greedy_policy, run_realtime, run_predefined, brick_policy, flat_policy, interlock_policy  # noqa: E402
from palletizer.pallet import Pallet  # noqa: E402
from palletizer.sim import SimCell, GantryCell  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--gantry", action="store_true", default=False)
ap.add_argument("--planner", default=None)
ap.add_argument("--buffer", type=int, default=4)
ap.add_argument("--max-rejects", type=int, default=0)
ap.add_argument("--max-height", type=float, default=1.2)
ap.add_argument("--soft-over", type=float, default=0.15)
ap.add_argument("--n", type=int, default=180)
ap.add_argument("--seed", type=int, default=None, help="RNG seed (default: random each run)")
ap.add_argument("--viewer", action="store_true")
ap.add_argument("--speed", type=float, default=1.0)
ap.add_argument("--snapshot", help="save PNG of the final pallet")
ap.add_argument("--mode", choices=["predefined", "realtime"], default="realtime")
ap.add_argument("--errors", type=float, default=0.0, help="predefined: fraction of mislabeled boxes")
ap.add_argument("--manifest", help="predefined: CSV with id,length,width,height,weight")
ap.add_argument("--model", default=None)
ap.add_argument("--beam", type=int, default=1, help="beam width (default 1 = off; e.g. 4)")
ap.add_argument("--depth", type=int, default=1, help="beam lookahead depth (default 1 = off; e.g. 2)")
ap.add_argument("--branch", type=int, default=3, help="top actions expanded per beam node")

args = ap.parse_args()
if args.speed <= 0:
    ap.error("--speed must be > 0")
if not 0 <= args.buffer <= len(scene.BUFFER_ANGLES):
    ap.error(f"--buffer must be in 0..{len(scene.BUFFER_ANGLES)}")


if args.seed is None:
    args.seed = int(np.random.default_rng().integers(0, 2**31 - 1))
print(f"seed: {args.seed}")

boxes = load_csv(args.manifest) if args.manifest else generate(args.n, rng=args.seed)
pallet = Pallet(max_height=args.max_height, arm=not args.gantry, soft_over=args.soft_over)
t0 = time.perf_counter()

def _make_cell(bs):
    if args.gantry:
        return GantryCell(bs, viewer=args.viewer, speed=args.speed)
    return SimCell(bs, viewer=args.viewer, rng=args.seed, speed=args.speed)


if args.mode == "predefined":
    cell = _make_cell(corrupt(boxes, args.errors, rng=args.seed))
    r = run_predefined(cell, pallet, boxes, args.planner or "interlock", rng=args.seed)
else:
    policies = {"flat": flat_policy, "greedy": greedy_policy, "interlock": interlock_policy, "brick": brick_policy, "rl": None, "beam": None}
    name = args.planner or "flat"
    if name not in policies:
        ap.error(f"unknown realtime --planner {name!r} (choose from {', '.join(policies)})")

    beam, depth = args.beam, args.depth
    if beam > 1 and depth == 1:
        depth = 2
    elif depth > 1 and beam == 1:
        beam = 4
    if name == "rl":
        from palletizer.rl_env import load_policy
        model_path = args.model or ("models/ppo_gantry.zip" if args.gantry else "models/ppo_packing.zip")
        policy = load_policy(model_path, beam=beam, depth=depth, branch=args.branch)
    elif name == "beam":
        from palletizer.rl_env import heuristic_beam_policy
        # heuristic beam defaults to beam=4 and depth=2 when neither flag is overridden
        policy = heuristic_beam_policy(beam=4 if args.beam == 1 else args.beam,
                                       depth=2 if args.depth == 1 else args.depth, branch=args.branch)
    else:
        policy = policies[name]
    
    cell = _make_cell(boxes)  
    max_rej = None if args.max_rejects < 0 else args.max_rejects
    # forward policy.peek (3 for RL, 0 for simple rules) so run_realtime previews the conveyor only when needed
    r = run_realtime(cell, pallet, args.buffer, policy, max_rejects=max_rej, peek=getattr(policy, "peek", 0))

err = np.linalg.norm(np.array(cell.place_errors)[:, :2], axis=1) * 1000 if cell.place_errors else np.zeros(1)
cols = getattr(getattr(cell, "robot", None), "collisions", 0)
print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})
print(f"placement error mean {err.mean():.1f} mm, max {err.max():.1f} mm | collisions {cols} | "
      f"robot time per packed box {r['robot_time'] / max(r['n'], 1):.1f} s | wall {time.perf_counter() - t0:.1f} s")
if args.snapshot:
    cell.snapshot(args.snapshot)
if cell.viewer:
    print("close the viewer window to exit")
    while cell.viewer.is_running():
        cell.viewer.sync()
        time.sleep(0.05)
cell.close()