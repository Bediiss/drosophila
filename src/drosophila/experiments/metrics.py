"""Metrics for M2 escape experiments.

Size-threshold model (von Reyn et al. 2014, after Gabbiani et al.): a response is triggered a
fixed delay after a loom crosses a fixed angular size θ_th. For a loom with size-to-speed
ratio r/v, θ reaches θ_th at (r/v) / tan(θ_th/2) before collision. So

    t_response − t_collision = −(r/v) / tan(θ_th / 2) + δ

is linear in r/v with slope −1/tan(θ_th/2) and intercept δ (the neural delay).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def response_probability(first_spike_ms: np.ndarray) -> float:
    """Fraction of trials with at least one spike (first_spike is NaN when none)."""
    x = np.asarray(first_spike_ms, dtype=float)
    return float(np.mean(~np.isnan(x))) if len(x) else float("nan")


def binomial_ci95(p: float, n: int) -> tuple[float, float]:
    """Wilson score interval for a proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    z = 1.959963984540054
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass(frozen=True)
class ThresholdFit:
    slope: float  # ms per ms of r/v
    delay_ms: float  # intercept δ
    threshold_deg: float  # θ_th implied by the slope; NaN if slope >= 0
    r2: float
    n: int


def size_threshold_fit(rv_ms: np.ndarray, t_rel_collision_ms: np.ndarray) -> ThresholdFit:
    """Least-squares fit of response time (relative to collision) against r/v."""
    x = np.asarray(rv_ms, dtype=float)
    y = np.asarray(t_rel_collision_ms, dtype=float)
    ok = ~np.isnan(y)
    x, y = x[ok], y[ok]
    if len(x) < 2 or np.ptp(x) == 0:
        raise ValueError("need responses at two or more r/v values")
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    theta = math.degrees(2 * math.atan(-1 / slope)) if slope < 0 else float("nan")
    return ThresholdFit(float(slope), float(intercept), theta, r2, int(len(x)))


def effect(control: np.ndarray, perturbed: np.ndarray) -> dict[str, float]:
    """Mean difference (perturbed − control), relative change, and standard errors."""
    a = np.asarray(control, dtype=float)
    b = np.asarray(perturbed, dtype=float)
    ma, mb = float(np.nanmean(a)), float(np.nanmean(b))

    def sem(x):
        x = x[~np.isnan(x)]
        return float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else float("nan")

    return {
        "control_mean": ma,
        "perturbed_mean": mb,
        "diff": mb - ma,
        "rel_change": (mb - ma) / ma if ma != 0 else float("nan"),
        "control_sem": sem(a),
        "perturbed_sem": sem(b),
    }
