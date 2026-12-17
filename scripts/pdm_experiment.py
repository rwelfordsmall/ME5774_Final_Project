"""Predictive-maintenance experiment: simulate wearing robots, train health models, evaluate.

  python scripts/pdm_experiment.py --lives 10 --cycles 80
Writes results/pdm_data.csv (cached), results/pdm_wear.png, results/pdm_loop.csv, and models/pdm.joblib.
"""
import argparse
import hashlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Calibri", "Arial", "DejaVu Sans"],
    "axes.edgecolor": "#B8BDC7",
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": "#E5E7EB",
    "grid.linewidth": 0.7,
    "axes.axisbelow": True,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
})

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from palletizer import reach  # noqa: E402
from palletizer.maintenance import HealthMonitor, lifetime_boxes, run_lifetime  # noqa: E402


def loop_episode(args):
    """One pallet packed by a robot at constant wear with the monitor in the loop -> did it slow down, and when?"""
    from palletizer.boxes import generate
    from palletizer.cell import run_realtime
    from palletizer.pallet import Pallet
    from palletizer.sim import SimCell
    wear, seed, mon = args
    with SimCell(generate(60, rng=seed), rng=seed, wear=wear, monitor=mon) as cell:
        vmax = cell.robot.vmax
        r = run_realtime(cell, Pallet(max_height=0.8), 4)
        est = np.array([h[2] for h in cell.health])
        over = np.flatnonzero(est[mon.window - 1:] >= mon.alarm_wear)
        return dict(wear=wear, seed=seed, cycles=len(est), est=est.mean(), derated=cell.robot.vmax < vmax,
                    derate_cycle=over[0] + mon.window if len(over) else None, s_per_box=r["robot_time"] / r["n"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lives", type=int, default=10)
    ap.add_argument("--cycles", type=int, default=80)
    ap.add_argument("--test", type=int, default=3, help="lifetimes held out for testing")
    ap.add_argument("--rebuild", action="store_true", help="re-simulate results/pdm_data.csv instead of reusing cache")
    args = ap.parse_args()
    if not 0 < args.test < args.lives:
        ap.error("--test must be between 1 and --lives - 1")
    out, models = Path("results"), Path("models")
    out.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    reach.arm_map()  # build/verify cache once before spawning workers

    data = out / "pdm_data.csv"
    boxes_key = hashlib.sha1(repr([lifetime_boxes(s) for s in range(args.lives)]).encode()).hexdigest()[:12]
    if data.exists() and not args.rebuild:
        df = pd.read_csv(data)
        n_lives, min_cyc = df.life.nunique(), int(df.groupby("life").size().min())
        if n_lives != args.lives or min_cyc != args.cycles:
            ap.error(f"{data} has {n_lives} lives x {min_cyc} cycles (requested {args.lives} x {args.cycles}); pass --rebuild")
        if "boxes_key" not in df or (df.boxes_key != boxes_key).any():
            ap.error(f"{data} was simulated with different box orders than run_lifetime draws now; pass --rebuild")
    else:
        powers = np.random.default_rng(0).uniform(1, 3, args.lives)  # each robot wears at its own pace
        with ProcessPoolExecutor(4) as ex:
            df = pd.concat(ex.map(run_lifetime, [args.cycles] * args.lives, powers, range(args.lives)))
        df.assign(boxes_key=boxes_key).to_csv(data, index=False)
    hit = df.collisions > 0  # a real robot stops on a collision, and its torque spike isn't wear
    print(f"left out {hit.sum()} of {len(df)} cycles with a collision (lives {sorted(df.life[hit].unique().tolist())})")
    df = df[~hit]
    train, test = df[df.life < df.life.max() + 1 - args.test], df[df.life >= df.life.max() + 1 - args.test]
    mon = HealthMonitor().fit(train)
    joblib.dump(mon, models / "pdm.joblib")

    life_colors = ["#861F41", "#0B796D", "#3558A4"]
    ink_color = "#1F2429"
    thresh_color = "#C2550C"

    fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.0), dpi=300)
    for idx, (life, g) in enumerate(test.groupby("life")):
        clr = life_colors[idx % len(life_colors)]
        bad, wear = mon.predict(g)
        first = lambda arr: (round(g.wear.iloc[arr[0]], 2), int(g.rul.iloc[arr[0]])) if len(arr) else (None, "-")
        (aw, ar), (mw, mr) = first(np.flatnonzero(bad)), first(np.flatnonzero(wear >= mon.alarm_wear))
        print(f"life {life}: wear MAE {np.abs(wear - g.wear).mean():.3f} | anomaly alarm at wear {aw} ({ar} cycles "
              f"before failure) | maintenance call at wear {mw} ({mr} cycles before failure)")
        axs[0].plot(g.cycle, g.wear, color=ink_color, lw=1.6,
                    label="True wear" if idx == 0 else None)
        axs[0].plot(g.cycle, wear, "o", ms=3.4, color=clr, alpha=0.88, label=f"Robot {life} (pred.)")
        score = mon.score(g)
        axs[1].plot(g.cycle, score, lw=1.7, color=clr, label=f"Robot {life}")
    axs[0].axhline(mon.alarm_wear, color=thresh_color, ls="--", lw=1.4, label=f"Alarm (w={mon.alarm_wear:.1f})")
    axs[0].set_xlabel("Cycle", fontsize=10.5, color=ink_color)
    axs[0].set_ylabel("Wear Index (0 = new, 1 = EOL)", fontsize=10.5, color=ink_color)
    axs[0].set_ylim(-0.04, 1.08)
    axs[0].set_title("A. Wear Regression (Gradient Boosting, Held-Out Robots)",
                     fontsize=11.0, fontweight="bold", color=ink_color, pad=8)
    axs[0].tick_params(labelsize=9.5, colors=ink_color)
    axs[0].legend(frameon=False, fontsize=8.8, loc="upper left", ncol=2,
                  columnspacing=1.0, handletextpad=0.5)

    axs[1].axhline(mon.threshold, color=thresh_color, ls="--", lw=1.4, label="Alarm threshold")
    axs[1].set_xlabel("Cycle", fontsize=10.5, color=ink_color)
    axs[1].set_ylabel(f"−Mahalanobis² ({mon.window}-cycle median)", fontsize=10.5, color=ink_color)
    axs[1].set_title("B. Payload-Corrected Mahalanobis Anomaly Score",
                     fontsize=11.0, fontweight="bold", color=ink_color, pad=8)
    axs[1].tick_params(labelsize=9.5, colors=ink_color)
    axs[1].legend(frameon=False, fontsize=9.0, loc="lower left")

    fig.tight_layout(w_pad=2.4)
    fig.savefig(out / "pdm_wear.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    imp = pd.Series(mon.reg.feature_importances_, mon.reg.feature_names_in_).sort_values()[-8:]
    print("top features:", imp.round(3).to_dict())

    # closed-loop check: monitor derates speed once estimated wear >= alarm_wear
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as ex:
        loop = pd.DataFrame(ex.map(loop_episode, [(wear, s, mon) for wear in (0.0, 0.5, 0.9) for s in range(100, 112)]))
    loop.to_csv(out / "pdm_loop.csv", index=False)
    print(loop.groupby("wear").agg(robots=("seed", "size"), est=("est", "mean"), derated=("derated", "sum"),
                                   first=("derate_cycle", "min"), last=("derate_cycle", "max"),
                                   s_per_box=("s_per_box", "mean")).round(2).to_string())


if __name__ == "__main__":
    main()
