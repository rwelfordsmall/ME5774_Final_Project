"""Generate headline comparison plots from saved evaluation CSVs (no re-running required).

Produces:
  docs/figures/v2_rl_comparison.png  — UR10e vs Gantry fill, heuristic beam vs RL, and Layer 3+ stability
  docs/figures/shake_stability.png   — MuJoCo dynamic shake-test survival g-load and fallen-box percentage
"""
from pathlib import Path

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

DOCS = Path("docs/figures")
RES = Path("results")

C_UR = "#861F41"        # Chicago Maroon — UR10e arm
C_GA = "#0B796D"        # Teal — Top-down Gantry
C_UR_DARK = "#63142F"   # Deep Maroon — UR10e L3+ tower overlay
C_GA_RUST = "#A84D1C"   # Rust — Gantry L3+ tower overlay
C_INK = "#1F2429"       # Primary dark ink
C_ORANGE = "#E5751F"    # Burnt Orange — UR10e first-fail marker
C_NAVY = "#3558A4"      # Navy — Gantry first-fail marker


def _mean_se(series):
    return float(series.mean()), float(series.std(ddof=1) / np.sqrt(max(len(series), 1)))


def plot_v2_rl():
    ur_path, ga_path = RES / "rl_eval.csv", RES / "rl_eval_gantry.csv"
    if not (ur_path.exists() and ga_path.exists()):
        print("skipping v2_rl_comparison.png (run train_rl.py for both UR10e and --gantry first)")
        return
    ur = pd.read_csv(ur_path)
    ga = pd.read_csv(ga_path)
    ur = ur[ur["mix"] == "catalog"]
    ga = ga[ga["mix"] == "catalog"]

    order = [
        ("brick", "Brick\n(rule)"),
        ("interlock", "Interlock\n(rule)"),
        ("flat", "Flat\n(rule)"),
        ("flat_ra", "Flat + RL's\nanchors (rule)"),
    ]
    bm_path = RES / "beam_eval.csv"
    bm_ur = bm_ga = None
    if bm_path.exists():
        bm = pd.read_csv(bm_path)
        bm_ur = bm[(bm["mode"] == "ur10e") & (bm["mix"] == "catalog") & (bm["policy"] == "heur_d2")]
        bm_ga = bm[(bm["mode"] == "gantry") & (bm["mix"] == "catalog") & (bm["policy"] == "heur_d2")]
        order.append(("heur_d2", "Beam d=2\n(no RL, peek=3)"))
    order.append(("rl", "Transformer\nRL (peek=3)"))

    def _get(mode_df, bm_df, pol, col):
        sub = bm_df if pol == "heur_d2" else mode_df[mode_df["policy"] == pol]
        m, e = _mean_se(sub[col])
        return m * 100.0, e * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=300)
    x = np.arange(len(order))
    w = 0.36

    # Panel A: Volume utilization (UR10e vs Gantry) in %
    ur_m, ur_e = zip(*[_get(ur, bm_ur, p, "util") for p, _ in order])
    ga_m, ga_e = zip(*[_get(ga, bm_ga, p, "util") for p, _ in order])
    b1 = ax1.bar(x - w / 2, ur_m, w, yerr=ur_e, capsize=3, color=C_UR,
                 error_kw={"ecolor": C_INK, "elinewidth": 1.0}, label="UR10e arm (1.30 m reach)")
    b2 = ax1.bar(x + w / 2, ga_m, w, yerr=ga_e, capsize=3, color=C_GA,
                 error_kw={"ecolor": C_INK, "elinewidth": 1.0}, label="Top-down Gantry (no arm)")
    for bars, errs in ((b1, ur_e), (b2, ga_e)):
        for bar, err in zip(bars, errs):
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + err + 1.4, f"{h:.1f}%",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_INK)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in order], fontsize=9.5, color=C_INK)
    ax1.tick_params(axis="y", labelsize=9.5, colors=C_INK)
    ax1.set_ylim(0, 88)
    ax1.set_ylabel("Volume Utilization (%)", fontsize=10.5, color=C_INK)
    ax1.set_title("A. Catalog Packing Fill: UR10e vs. Gantry (30 orders, K=4)",
                  fontsize=11.5, fontweight="bold", color=C_INK, pad=10)
    ax1.legend(frameon=False, fontsize=9.5, loc="upper left")

    # Panel B: Upper-layer (Layer 3+, z >= 0.60 m) bridging & tower share in %
    ur_br_m, ur_br_e = zip(*[_get(ur, bm_ur, p, "hi_bridged") for p, _ in order])
    ga_br_m, ga_br_e = zip(*[_get(ga, bm_ga, p, "hi_bridged") for p, _ in order])
    ur_tw_m, _ = zip(*[_get(ur, bm_ur, p, "hi_tower") for p, _ in order])
    ga_tw_m, _ = zip(*[_get(ga, bm_ga, p, "hi_tower") for p, _ in order])

    b3 = ax2.bar(x - w / 2, ur_br_m, w, yerr=ur_br_e, capsize=3, color=C_UR,
                 error_kw={"ecolor": C_INK, "elinewidth": 1.0}, label="UR10e L3+ bridged (↑ better)")
    b4 = ax2.bar(x + w / 2, ga_br_m, w, yerr=ga_br_e, capsize=3, color=C_GA,
                 error_kw={"ecolor": C_INK, "elinewidth": 1.0}, label="Gantry L3+ bridged (↑ better)")
    ax2.plot(x - w / 2, ur_tw_m, "o--", color=C_UR_DARK, lw=1.7, ms=5.5,
             markeredgecolor="white", markeredgewidth=0.6, label="UR10e L3+ tower (↓ better)")
    ax2.plot(x + w / 2, ga_tw_m, "s--", color=C_GA_RUST, lw=1.7, ms=5.5,
             markeredgecolor="white", markeredgewidth=0.6, label="Gantry L3+ tower (↓ better)")
    for bars, errs in ((b3, ur_br_e), (b4, ga_br_e)):
        for bar, err in zip(bars, errs):
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + err + 1.3, f"{h:.1f}%",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_INK)
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in order], fontsize=9.5, color=C_INK)
    ax2.tick_params(axis="y", labelsize=9.5, colors=C_INK)
    ax2.set_ylim(0, 72)
    ax2.set_ylabel("Share of Layer 3+ Boxes, z ≥ 0.60 m (%)", fontsize=10.5, color=C_INK)
    ax2.set_title("B. Upper-Layer Interlocking vs. Unbridged Towers",
                  fontsize=11.5, fontweight="bold", color=C_INK, pad=10)
    ax2.legend(frameon=False, fontsize=9.0, loc="upper left", ncol=2)

    fig.tight_layout(w_pad=2.4)
    DOCS.mkdir(parents=True, exist_ok=True)
    out = DOCS / "v2_rl_comparison.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


def plot_shake():
    path = RES / "shake_eval.csv"
    if not path.exists():
        print("skipping shake_stability.png (run scripts/shake_test.py --bench first)")
        return
    df = pd.read_csv(path)
    order = [
        ("flat", "Flat\n(rule)"),
        ("brick", "Brick\n(rule)"),
        ("interlock", "Interlock\n(rule)"),
        ("beam", "Beam d=2\n(no RL)"),
        ("rl", "Transformer\nRL"),
    ]
    x = np.arange(len(order))
    w = 0.36

    def _ms(mode, pol, col):
        return _mean_se(df[(df["mode"] == mode) & (df["policy"] == pol)][col])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=300)
    # Panel A: Collapse acceleration a_10pct_g (and first-box a_fail_g markers)
    ur_m, ur_e = zip(*[_ms("ur10e", p, "a_10pct_g") for p, _ in order])
    ga_m, ga_e = zip(*[_ms("gantry", p, "a_10pct_g") for p, _ in order])
    ur_f, _ = zip(*[_ms("ur10e", p, "a_fail_g") for p, _ in order])
    ga_f, _ = zip(*[_ms("gantry", p, "a_fail_g") for p, _ in order])
    b1 = ax1.bar(x - w / 2, ur_m, w, yerr=ur_e, capsize=3, color=C_UR,
                 error_kw={"ecolor": C_INK, "elinewidth": 1.0}, label="UR10e: 10%-collapse g (↑ better)")
    b2 = ax1.bar(x + w / 2, ga_m, w, yerr=ga_e, capsize=3, color=C_GA,
                 error_kw={"ecolor": C_INK, "elinewidth": 1.0}, label="Gantry: 10%-collapse g (↑ better)")
    ax1.scatter(x - w / 2, ur_f, color=C_ORANGE, edgecolor="white", linewidths=0.6,
                marker="D", s=38, zorder=5, label="First-box failure g (UR10e)")
    ax1.scatter(x + w / 2, ga_f, color=C_NAVY, edgecolor="white", linewidths=0.6,
                marker="D", s=38, zorder=5, label="First-box failure g (Gantry)")
    for bars, errs in ((b1, ur_e), (b2, ga_e)):
        for bar, err in zip(bars, errs):
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + err + 0.012, f"{h:.2f} g",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_INK)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in order], fontsize=9.5, color=C_INK)
    ax1.tick_params(axis="y", labelsize=9.5, colors=C_INK)
    ax1.set_ylim(0, 0.64)
    ax1.set_ylabel("Lateral Acceleration (g)", fontsize=10.5, color=C_INK)
    ax1.set_title(f"A. MuJoCo Shake Survival (0 → 0.50 g, {df['seed'].nunique()} orders)",
                  fontsize=11.5, fontweight="bold", color=C_INK, pad=10)
    ax1.legend(frameon=False, fontsize=8.8, loc="upper left", ncol=2)

    # Panel B: Fallen box percentage
    ur_fp, ur_fpe = zip(*[_ms("ur10e", p, "fallen_pct") for p, _ in order])
    ga_fp, ga_fpe = zip(*[_ms("gantry", p, "fallen_pct") for p, _ in order])
    b3 = ax2.bar(x - w / 2, ur_fp, w, yerr=ur_fpe, capsize=3, color=C_UR,
                 error_kw={"ecolor": C_INK, "elinewidth": 1.0}, label="UR10e arm")
    b4 = ax2.bar(x + w / 2, ga_fp, w, yerr=ga_fpe, capsize=3, color=C_GA,
                 error_kw={"ecolor": C_INK, "elinewidth": 1.0}, label="Top-down Gantry")
    for bars, errs in ((b3, ur_fpe), (b4, ga_fpe)):
        for bar, err in zip(bars, errs):
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + err + 1.0, f"{h:.1f}%",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_INK)
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in order], fontsize=9.5, color=C_INK)
    ax2.tick_params(axis="y", labelsize=9.5, colors=C_INK)
    ax2.set_ylim(0, max(max(ur_fp), max(ga_fp)) * 1.28 + 6)
    ax2.set_ylabel("Boxes Toppled / Fallen by 0.50 g (%)", fontsize=10.5, color=C_INK)
    ax2.set_title("B. Dynamic Shake Casualties (↓ better, μ = 0.50 cardboard)",
                  fontsize=11.5, fontweight="bold", color=C_INK, pad=10)
    ax2.legend(frameon=False, fontsize=9.5, loc="upper right")

    fig.tight_layout(w_pad=2.4)
    DOCS.mkdir(parents=True, exist_ok=True)
    out = DOCS / "shake_stability.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    plot_v2_rl()
    plot_shake()
