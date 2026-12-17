"""Train the Transformer MaskablePPO policy and test it on 30 held-out catalog and OOD orders

  python scripts/train_rl.py --steps 450000 --w-over 1.8
  python scripts/train_rl.py --steps 450000 --gantry --w-over 1.8
  python scripts/train_rl.py --eval-only
"""
import argparse, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from palletizer import reach  # noqa: E402
from palletizer.boxes import generate  # noqa: E402
from palletizer.cell import DryCell, brick_policy, flat_policy, greedy_policy, interlock_policy, run_realtime  # noqa: E402
from palletizer.pallet import Pallet  # noqa: E402
from palletizer.rl_env import (  # noqa: E402
    DEFAULT_HEIGHT, DEFAULT_SOFT_OVER, PEEK,
    W_BRIDGE, W_EDGE, W_OVER, W_PLATEAU, W_ROUGH, W_SHADOW, W_SLIVER, W_SPIRE, W_TRAP,
    CandidateScorerPolicy, PackingEnv, load_policy,
)

RULES = {"greedy": greedy_policy, "flat": flat_policy, "brick": brick_policy, "interlock": interlock_policy}
# *_ra versions give the rules the same right-aligned anchors RL gets so comparisons stay fair
RULES |= {f"{name}_ra": partial(rule, right_align=True) for name, rule in RULES.items()}
MIXES = ("catalog", "ood")
# per-worker cache so each process only loads the RL zip once
_rl = {}


def evaluate_one(args):
    """Run one (policy, order) test episode on DryCell and return fill plus upper-layer stability stats"""
    name, model, seed, k, mix, arm, max_height, soft_over = args
    if name == "rl":
        if model not in _rl:
            _rl[model] = load_policy(model)
        pol = _rl[model]
    else:
        pol = RULES[name]
    # offset seeds by 1000 so eval orders stay separate from training seeds
    boxes = generate(220, rng=1000 + seed, held_out=(mix == "ood"))
    p = Pallet(max_height=max_height, arm=arm, soft_over=soft_over)
    r = run_realtime(DryCell(boxes), p, k, pol, max_rejects=0, peek=getattr(pol, "peek", 0))
    # check upper-layer stability (boxes starting at or above half the target height)
    hi = [(pl, p.supports(i)) for i, pl in enumerate(p.placed) if pl.z >= 0.5 * max_height]
    hi_n = len(hi)
    hi_br = sum(len(s) >= 2 for _, s in hi) / max(hi_n, 1)
    hi_tw = sum(len(s) == 1 and (s[0].nx, s[0].ny) == (pl.nx, pl.ny) for pl, s in hi) / max(hi_n, 1)
    return dict(policy=name, mix=mix, seed=seed, buffer=k, util=r["util"], bridged=r["bridged"],
                unbridged=r["unbridged"], tower=r["tower"], height=r["height"], n=r["n"],
                hi_n=hi_n, hi_bridged=hi_br, hi_tower=hi_tw, peek=getattr(pol, "peek", 0))


def evaluate(model, orders, workers, out, arm=True, max_height=DEFAULT_HEIGHT, soft_over=DEFAULT_SOFT_OVER,
             buffers=(4,), ref="brick"):
    """Benchmark all rules and the trained RL model in parallel, save CSV, and print mean metrics"""
    jobs = [(name, model, s, k, mix, arm, max_height, soft_over)
            for mix in MIXES for name in [*RULES, "rl"] for s in range(orders) for k in buffers]
    with ProcessPoolExecutor(workers) as ex:
        df = pd.DataFrame(ex.map(evaluate_one, jobs, chunksize=2))
    df.to_csv(out, index=False)
    cols = ["util", "bridged", "unbridged", "tower", "height", "hi_n", "hi_bridged", "hi_tower"]
    print(df.groupby(["mix", "buffer", "policy"])[cols].mean().round(3).to_string())
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=450_000)
    ap.add_argument("--envs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--gantry", action="store_true")
    ap.add_argument("--max-height", type=float, default=DEFAULT_HEIGHT)
    ap.add_argument("--soft-over", type=float, default=DEFAULT_SOFT_OVER)
    ap.add_argument("--peek", type=int, default=PEEK)
    ap.add_argument("--w-bridge", type=float, default=W_BRIDGE)
    ap.add_argument("--w-spire", type=float, default=W_SPIRE)
    ap.add_argument("--w-trap", type=float, default=W_TRAP)
    ap.add_argument("--w-rough", type=float, default=W_ROUGH)
    ap.add_argument("--w-sliver", type=float, default=W_SLIVER)
    ap.add_argument("--w-edge", type=float, default=W_EDGE)
    ap.add_argument("--w-plateau", type=float, default=W_PLATEAU)
    ap.add_argument("--w-shadow", type=float, default=W_SHADOW)
    ap.add_argument("--w-over", type=float, default=W_OVER)
    ap.add_argument("--ent-coef", type=float, default=0.003)
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", default=None)
    ap.add_argument("--eval-orders", type=int, default=30)
    ap.add_argument("--eval-out", default=None)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    arm = not args.gantry
    args.out = args.out or ("models/ppo_gantry.zip" if args.gantry else "models/ppo_packing.zip")
    args.eval_out = args.eval_out or ("results/rl_eval_gantry.csv" if args.gantry else "results/rl_eval.csv")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.eval_out).parent.mkdir(parents=True, exist_ok=True)
    if arm:
        # build or verify the arm-clearance lookup once so worker processes don't race to generate it
        reach.arm_map()

    if not args.eval_only:
        from sb3_contrib import MaskablePPO
        from stable_baselines3.common.callbacks import CheckpointCallback
        from stable_baselines3.common.env_util import make_vec_env
        from stable_baselines3.common.vec_env import SubprocVecEnv

        # train only on the 7 in-distribution footprints (held_out=False) so the 2 OOD footprints stay unseen
        env_kwargs = dict(
            max_height=args.max_height, soft_over=args.soft_over, arm=arm, peek=args.peek,
            w_bridge=args.w_bridge, w_spire=args.w_spire, w_trap=args.w_trap, w_rough=args.w_rough,
            w_sliver=args.w_sliver, w_edge=args.w_edge, w_plateau=args.w_plateau,
            w_shadow=args.w_shadow, w_over=args.w_over, held_out=False,
        )
        env = make_vec_env(PackingEnv, n_envs=args.envs, seed=0, env_kwargs=env_kwargs, vec_env_cls=SubprocVecEnv)
        # run on CPU because the 58k-param model is small enough that GPU transfer overhead slows it down
        model = MaskablePPO(
            CandidateScorerPolicy, env, n_steps=256, batch_size=512, gamma=args.gamma, gae_lambda=0.95,
            ent_coef=args.ent_coef, learning_rate=args.lr, policy_kwargs=dict(peek=args.peek),
            seed=0, verbose=0, device="cpu",
        )
        # save a checkpoint roughly every 150k total env steps across all parallel workers
        ckpt = CheckpointCallback(max(150_000 // args.envs, 1), str(Path(args.out).parent / "checkpoints"),
                                  name_prefix=Path(args.out).stem)
        t0 = time.perf_counter()
        model.learn(total_timesteps=args.steps, callback=ckpt)
        model.save(args.out)
        env.close()
        n_params = sum(p.numel() for p in model.policy.parameters())
        print(f"trained {args.steps} steps ({n_params} params) in {(time.perf_counter() - t0) / 60:.1f} min -> {args.out}")

    evaluate(args.out, args.eval_orders, max(1, (os.cpu_count() or 2) - 1), args.eval_out,
             arm=arm, max_height=args.max_height, soft_over=args.soft_over)


if __name__ == "__main__":
    main()
