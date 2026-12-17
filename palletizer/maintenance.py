"""Predictive maintenance: simulated joint wear, per-cycle health features, scikit-learn models.

Wear w in [0, 1] raises viscous damping and Coulomb friction in the shoulder-lift and elbow joints.
Each pick-place cycle yields 18 features from joint torques, tracking lag, and a first-order thermal model.
"""
import math

import numpy as np
import pandas as pd
from sklearn.covariance import EllipticEnvelope
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from .boxes import generate

WEAR_JOINTS = (1, 2)  # shoulder_lift, elbow
TAU_TH, K_HEAT = 120.0, 2e-3  # motor thermal time constant (s), steady-state rise per Nm^2 (deg C)
FEATURES = ([f"tau_rms{j}" for j in range(6)] + [f"err_rms{j}" for j in range(6)]
            + [f"tau_peak{j}" for j in WEAR_JOINTS] + [f"temp_rise{j}" for j in WEAR_JOINTS] + ["duration", "payload"])


def apply_wear(m, w, base):
    """Scale damping/friction of the wear joints; `base` = (damping, frictionloss) copies of the healthy model."""
    for j in WEAR_JOINTS:
        dof = m.jnt_dofadr[j]
        m.dof_damping[dof] = base[0][dof] * (1 + 4 * w)
        m.dof_frictionloss[dof] = base[1][dof] + 25 * w


class Thermal:
    """First-order motor temperature rise above ambient per joint, driven by torque^2 (copper losses).
    Starts warmed up: the rise is the average steady state of the cycles so far, weighted by recency, so it
    tracks load and wear rather than running time, and one heavy first box can't set it for the next minutes."""

    def __init__(self):
        self.heat, self.weight = 0.0, 0.0

    def update(self, tau_rms, dt):
        steady, a = K_HEAT * tau_rms**2, math.exp(-dt / TAU_TH)
        self.heat = self.heat * a + steady * (1 - a)
        self.weight = self.weight * a + 1 - a  # -> 1; dividing by it removes the cold start
        return self.heat / self.weight


def cycle_features(moves, thermal, rng=None):
    """One feature row from the Robot.stats entries of one pick-place cycle (with sensor noise)."""
    rng = np.random.default_rng(rng)
    dur = np.array([s["duration"] for s in moves])
    tau_rms = np.sqrt(sum(s["tau_rms"] ** 2 * t for s, t in zip(moves, dur)) / dur.sum())
    err_rms = np.sqrt(sum(s["err_rms"] ** 2 * t for s, t in zip(moves, dur)) / dur.sum())
    peak = np.max([s["tau_peak"] for s in moves], axis=0)
    temp = thermal.update(tau_rms, dur.sum()) + rng.normal(0, 0.3, 6)
    row = {f"tau_rms{j}": tau_rms[j] * rng.normal(1, 0.01) for j in range(6)}
    row |= {f"err_rms{j}": err_rms[j] for j in range(6)}
    row |= {f"tau_peak{j}": peak[j] for j in WEAR_JOINTS} | {f"temp_rise{j}": temp[j] for j in WEAR_JOINTS}
    return row | dict(duration=dur.sum(), payload=max(s["payload"] for s in moves))


def lifetime_boxes(seed, n_boxes=60):
    """Box order one simulated robot life cycles through (cached by scripts/pdm_experiment.py)."""
    return generate(n_boxes, rng=seed)


def run_lifetime(n_cycles, wear_power, seed, n_boxes=60):
    """Simulate one wearing robot's life in SimCell as wear grows as (k / n)^p to failure at cycle n."""
    from .cell import _commit
    from .pallet import Pallet  # local imports: sim.py imports this module
    from .sim import SimCell
    boxes = lifetime_boxes(seed, n_boxes)
    pallet, rows = Pallet(max_height=0.8), []
    with SimCell(boxes, rng=seed) as cell:
        while len(rows) < n_cycles:
            if not cell.stream:
                cell.stream = [b.id for b in boxes if b.id not in cell.pose]  # recycle unpacked boxes
            sensed = cell.arrive() if cell.stream else None
            pl = pallet.best(sensed) if sensed else None
            if pl is None:  # pallet full: reject current box and swap in an empty pallet
                if sensed:
                    cell.reject("station")
                for p in pallet.placed:
                    cell.remove(p.box.id)
                pallet = Pallet(max_height=0.8)
                continue
            k = len(rows)
            w = (k / n_cycles) ** wear_power
            cell.set_wear(w)
            hits = cell.robot.collisions
            _commit(pallet, pl, cell.place("station", pl))
            rows.append(cell.cycles[-1] | dict(life=seed, cycle=k, wear=w, rul=n_cycles - k, collisions=cell.robot.collisions - hits))
    return pd.DataFrame(rows)


# anomaly detector watches the two most loaded joints (shoulder lift, elbow); other joints only add noise
SIGNALS = [f for f in FEATURES if f[-1] in "12" and f not in ("payload", "duration")]
CONTEXT = ["payload", "duration"]


class HealthMonitor:
    """Fit on lifetimes; then per cycle: anomaly flag + wear estimate."""

    def __init__(self, alarm_wear=0.7):
        self.alarm_wear = alarm_wear
        self.base = LinearRegression()
        self.detector = EllipticEnvelope(random_state=0)
        self.reg = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=0)

    def _residuals(self, df):
        return (df[SIGNALS].to_numpy() - self.base.predict(df[CONTEXT])) / self.scale

    def _smooth(self, score, lives):
        """Rolling median per robot so one odd cycle cannot raise an alarm."""
        return pd.Series(score).groupby(np.asarray(lives)).transform(lambda x: x.rolling(self.window).median()).to_numpy()

    def fit(self, df, healthy_below=0.15, window=5):
        df = df.reset_index(drop=True)
        healthy = df[df.wear < healthy_below]
        self.window = window
        # payload/duration baseline on healthy cycles -> robust Mahalanobis anomaly detector
        self.base.fit(healthy[CONTEXT], healthy[SIGNALS])
        self.scale = (healthy[SIGNALS].to_numpy() - self.base.predict(healthy[CONTEXT])).std(axis=0) + 1e-9
        res = self._residuals(healthy)
        self.detector.fit(res)
        smooth = self._smooth(self.detector.score_samples(res), healthy.life)
        self.threshold = np.nanpercentile(smooth, 1)  # ~1% false alarms on healthy training robots
        self.reg.fit(df[FEATURES], df.wear)
        return self

    def score(self, df):
        """Smoothed anomaly score for consecutive cycles of one robot (alarm below self.threshold)."""
        return self._smooth(self.detector.score_samples(self._residuals(df)), np.zeros(len(df)))

    def predict(self, df):
        """(anomalous, wear estimate) for consecutive cycles of one robot."""
        with np.errstate(invalid="ignore"):
            bad = self.score(df) < self.threshold  # NaN (warm-up) compares False
        return bad, np.clip(self.reg.predict(df[FEATURES]), 0, 1)
