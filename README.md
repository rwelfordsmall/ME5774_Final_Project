# Adaptive Robotic Palletizer

A Python and MuJoCo simulation of a robotic cell that stacks mixed-size boxes on a 1.2 x 0.8 m Euro pallet. It compares offline optimizers, real-time rules, beam search and a reinforcement learning (RL) policy, on either a UR10e arm or a top-down gantry. It also shake-tests finished stacks and predicts joint wear on the arm.

Final project for ME 5774: Machine Learning for Mechanical Engineers. The full write-up is in [docs/main.pdf](docs/main.pdf), and a headless walkthrough notebook is in [colab/adaptive_palletizer_walkthrough.ipynb](colab/adaptive_palletizer_walkthrough.ipynb) ([Open in Colab](https://colab.research.google.com/github/rwelfordsmall/ME5774_Final_Project/blob/main/colab/adaptive_palletizer_walkthrough.ipynb)).

![UR10e palletizing cell](docs/figures/cell.png)

## Setup

Use Python 3.12. No GPU is needed; training runs on the CPU.

With conda:

```bash
conda create -n palletizer python=3.12
conda activate palletizer
pip install -r requirements.txt
```

Or with venv (Windows PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS or Linux, use `python3.12 -m venv .venv` and `source .venv/bin/activate`.

PyTorch is installed as a dependency of `stable-baselines3`. The trained models, the robot meshes and the saved results are included, so there is nothing else to download.

Check the install (13 tests, under a minute):

```bash
python -m pytest
```

## Quick start

Run everything from the repo root, because the scripts use relative paths such as `models/`.

```bash
# Watch the trained RL policy pack a pallet with the gantry, at 15x speed
python scripts/run_cell.py --gantry --planner rl --viewer --speed 15

# Same policy family on the UR10e arm, with full physics, cameras and a short order
python scripts/run_cell.py --planner rl --n 20 --viewer --speed 5

# No window: save a picture of the final pallet instead
python scripts/run_cell.py --gantry --planner rl --seed 1000 --snapshot pallet.png

# Known box list, with 10% of the boxes mislabeled
python scripts/run_cell.py --mode predefined --planner interlock --errors 0.1 --n 30

# Pack a pallet, then shake it
python scripts/shake_test.py --planner rl --viewer
```

Each run prints its seed; pass it back with `--seed` to repeat the run. With `--viewer`, `run_cell.py` stays open until you close the window.

## Running one pallet: `run_cell.py`

| Option | Default | Meaning |
|---|---|---|
| `--mode` | `realtime` | `realtime`: boxes arrive in unknown order. `predefined`: the full list is known and planned first. |
| `--planner` | `flat` / `interlock` | See the planner list below. The default depends on the mode. |
| `--gantry` | off | Use the gantry, which has no arm-reach limits, instead of the UR10e |
| `--n` | 180 | Number of random boxes |
| `--manifest` | none | CSV of boxes to use instead of random ones |
| `--errors` | 0 | Fraction of mislabeled boxes (`predefined` only) |
| `--buffer` | 4 | Set-aside tables available (`realtime` only) |
| `--max-height`, `--soft-over` | 1.2, 0.15 | Target height, and the extra height allowed above it (m) |
| `--model` | shipped model | RL model `.zip` to load |
| `--beam`, `--depth`, `--branch` | 1, 1, 3 | Lookahead search settings for `rl` and `beam` |

Run `python scripts/run_cell.py --help` for the rest.

**Real-time planners:** `flat`, `greedy`, `brick`, `interlock`, `beam`, `rl`

**Predefined planners:** `fifo`, `density`, `weight`, `volume`, `sa`, `ga`, `layers`, `interlock`. `sa` and `ga` take minutes to plan a full order; the others take seconds.

A manifest has these columns, in meters and kilograms (full example: [data/manifest_example.csv](data/manifest_example.csv)):

```csv
id,length,width,height,weight
0,0.19,0.15,0.19,1.23
```

The main output metrics are:

- `util`: packed volume divided by the pallet volume at the target height
- `bridged`: share of stacked boxes that rest across two or more boxes (higher is better)
- `tower`: share of stacked boxes that sit on a single box of the same footprint (lower is better)

## Reproducing the results

**These commands overwrite the saved files in `results/` and `models/`.** Copy those folders first if you want to keep the originals.

| Command | What it does | Writes |
|---|---|---|
| `python scripts/train_rl.py --eval-only` | Tests the shipped UR10e model against the rules on 30 orders per box mix (about 2 min on 16 threads) | `results/rl_eval.csv` |
| `python scripts/train_rl.py` | Trains the UR10e model for 450k steps, then tests it | `models/ppo_packing.zip`, `models/checkpoints/`, `results/rl_eval.csv` |
| `python scripts/benchmark.py --seeds 5` | Offline, mislabel and buffer-size comparisons | `results/benchmark.csv` and two plots |
| `python scripts/bench_beam.py` | Beam search vs. RL (about 20 min on 14 workers) | `results/beam_eval.csv` |
| `python scripts/validate_cell.py` | 27 full-physics UR10e runs | `results/cell_validation.csv` |
| `python scripts/shake_test.py --bench --seeds 15` | Shake-tests 150 stacks | `results/shake_eval.csv` |
| `python scripts/pdm_experiment.py` | Trains and tests the wear models (about 1 min with the saved data; `--rebuild` re-simulates it) | `models/pdm.joblib`, `results/pdm_wear.png`, `results/pdm_loop.csv` |
| `python scripts/plot_v2_results.py` | Redraws the comparison plots from the saved CSVs | `docs/figures/v2_rl_comparison.png`, `docs/figures/shake_stability.png` |

Add `--gantry` to `train_rl.py` to train or test the gantry model (`models/ppo_gantry.zip`, `results/rl_eval_gantry.csv`).

The saved `rl_eval.csv` also has rows for a `random` box mix that `train_rl.py` no longer runs, so a fresh evaluation won't recreate them.

## Results

Mean over 30 real-time orders, using the box sizes the RL policy was trained on and 4 buffer tables:

| Planner | UR10e fill | UR10e towers | Gantry fill | Gantry towers |
|---|---|---|---|---|
| Brick rule | 52.0% | 29.3% | 56.5% | 33.1% |
| Flat rule | 61.2% | 41.4% | 70.8% | 46.1% |
| Flat rule, RL's anchors | 64.9% | 34.6% | 75.8% | 39.6% |
| Beam search (no RL) | 55.9% | 19.5% | 63.2% | 25.9% |
| **Transformer RL** | **63.9%** | **16.5%** | **74.7%** | **16.8%** |

RL roughly matches the best rule on fill, with less than half the towers. When the full box list is known, the offline `interlock` planner reaches 95.3% fill with 0.9% towers on the UR10e (5 orders).

## Project layout

```text
palletizer/            Core package
  boxes.py             Box catalog, manifest CSVs, mislabeling
  pallet.py            Heightmap, placement checks, stacking metrics
  reach.py             Arm-clearance map (cached in models/arm_map.npz)
  cell.py              Controllers, real-time rules, fast no-physics cell
  optimizers.py        Offline planners
  rl_env.py            RL environment, Transformer policy, beam search
  scene.py, robot.py   MuJoCo scene and UR10e motion
  sensing.py, sim.py   Simulated cameras and scale; UR10e and gantry cells
  stability.py         Shake test
  maintenance.py       Joint wear simulation and health models
scripts/               Commands described above
colab/                 Google Colab walkthrough notebook
tests/                 pytest suite
models/                Trained models and the arm-clearance map
results/               Saved evaluation CSVs and plots
data/                  Example manifest
assets/                UR10e model and meshes
docs/                  Report, slides and figures
```

## Known limits

- On the UR10e, tall dense stacks can cause collisions, and 3 of the 27 saved full-physics runs stopped with `IK failed reaching the drop pose`. If that happens, try another seed, a lower `--max-height`, or `--gantry`.
- The RL policy does not consider box weight or crush strength.
- If you change the cell layout, the arm-clearance map is rebuilt automatically on the next UR10e run.

## Credits

The UR10e model in `assets/universal_robots_ur10e/` has its own [license](assets/universal_robots_ur10e/LICENSE) and [README](assets/universal_robots_ur10e/README.md). The project was inspired by MathWorks and Universal Robots Challenge #254.
