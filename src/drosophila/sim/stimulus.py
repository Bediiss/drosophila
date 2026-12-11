"""Looming stimulus: angular size of an object approaching at constant speed.

An object of half-size r approaching at speed v subtends theta(t) = 2·atan((r/v) / (t_c − t)),
with t_c the collision time. r/v (ms) fully determines the expansion (von Reyn et al. 2014).
Angles are in degrees, time in ms, angular velocity in deg/ms (as in von Reyn et al. 2017's
model code, ModelDB 230400).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Loom:
    """A looming disk that expands from start_deg to stop_deg, then holds.

    onset_ms: time at which the disk appears at start_deg (simulation clock, ms).
    """

    rv_ms: float
    start_deg: float = 10.0
    stop_deg: float = 90.0
    onset_ms: float = 200.0
    expanding: bool = True  # False = receding: plays the expansion backwards (stop -> start)

    def __post_init__(self):
        if self.rv_ms <= 0 or not 0 < self.start_deg < self.stop_deg < 180:
            raise ValueError("need rv_ms > 0 and 0 < start_deg < stop_deg < 180")

    @property
    def expansion_ms(self) -> float:
        """Duration from start_deg to stop_deg."""
        return self.rv_ms * (
            1 / math.tan(math.radians(self.start_deg) / 2)
            - 1 / math.tan(math.radians(self.stop_deg) / 2)
        )

    @property
    def collision_ms(self) -> float:
        """Time at which theta would reach 180° (simulation clock)."""
        return self.onset_ms + self.rv_ms / math.tan(math.radians(self.start_deg) / 2)

    def theta(self, t_ms: np.ndarray) -> np.ndarray:
        """Angular size (deg) at times t_ms. 0 before onset; held at the end value after."""
        t = np.asarray(t_ms, dtype=np.float64)
        end = self.onset_ms + self.expansion_ms
        if self.expanding:
            tc = self.collision_ms
            tt = np.clip(t, self.onset_ms, end)
            th = np.degrees(2 * np.arctan(self.rv_ms / (tc - tt)))
            th = np.where(t < self.onset_ms, 0.0, th)
            return np.where(t > end, self.stop_deg, th)
        # receding: mirror the expansion in time, from stop_deg down to start_deg
        mirrored = self.onset_ms + end - t
        th = Loom(self.rv_ms, self.start_deg, self.stop_deg, self.onset_ms).theta(mirrored)
        th = np.where(t < self.onset_ms, 0.0, th)
        return np.where(t > end, self.start_deg, th)

    def theta_dot(self, t_ms: np.ndarray) -> np.ndarray:
        """Angular velocity (deg/ms), analytic; 0 outside the expansion."""
        t = np.asarray(t_ms, dtype=np.float64)
        end = self.onset_ms + self.expansion_ms
        if not self.expanding:
            fwd = Loom(self.rv_ms, self.start_deg, self.stop_deg, self.onset_ms)
            inside = (t >= self.onset_ms) & (t <= end)
            return np.where(inside, -fwd.theta_dot(self.onset_ms + end - t), 0.0)
        inside = (t >= self.onset_ms) & (t <= end)
        x = self.collision_ms - t  # time to collision
        rate = np.degrees(2 * self.rv_ms / (x**2 + self.rv_ms**2))
        return np.where(inside, rate, 0.0)


def delay(x: np.ndarray, delay_ms: float, dt_ms: float) -> np.ndarray:
    """Shift a sampled signal later by round(delay/dt) samples, padding with x[0]."""
    k = round(delay_ms / dt_ms)
    if k <= 0:
        return np.asarray(x).copy()
    x = np.asarray(x)
    return np.concatenate([np.full(k, x[0]), x[:-k]])
