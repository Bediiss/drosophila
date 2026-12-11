"""Synthetic LC4 / LPLC2 encoder and the von Reyn et al. 2017 GF reference model.

Source: von Reyn CR, Nern A, Williamson WR, Breads P, Wu M, Namiki S, Card GM (2017).
Feature integration drives probabilistic behavior in the Drosophila escape response.
Neuron 94:1190–1204. Model and parameters as published on ModelDB (accession 230400,
GF_loom_model.m, 06/2017). Reimplemented here from the published equations and parameter
values; no code was copied (the ModelDB entry states no licence).

Units: angle in deg, angular velocity in deg/ms, delays in ms, Vm in mV relative to rest.

von Reyn 2017 calls the size pathway "non-LC4". Ache et al. 2019 (Curr Biol 29:1073)
attribute the GF size component to LPLC2, so our encoder drives LPLC2 with it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from drosophila.sim.stimulus import Loom, delay

# ---- von Reyn 2017 components (ModelDB 230400) ------------------------------------------
DELAY_SIZE_EXC = 11.9  # non-LC4 (size) excitation
DELAY_SIZE_INH = 37.5  # non-LC4 (size) inhibition
DELAY_LC4_EXC = 10.8  # LC4 (velocity) excitation
DELAY_LC4_INH = 24.8  # LC4-associated (size) inhibition
INH_SCALE = 2.27  # "level of inhibition needed to overcome excitation at 90 deg"


def size_exc(theta):
    """Log-Gaussian of angular size: gain 1.7 mV, centre 42°, width 0.52 (log units)."""
    th = np.asarray(theta, dtype=np.float64)
    with np.errstate(divide="ignore"):
        z = (np.log(th) - np.log(42.0)) ** 2 / (2 * 0.52**2)
    return np.where(th > 0, 1.7 * np.exp(-z), 0.0)


def size_inh(theta):
    """Sigmoid of angular size: −0.53 + 0.59 / (1 + exp((θ − 66) / 11))."""
    th = np.asarray(theta, dtype=np.float64)
    return -0.53 + 0.59 / (1 + np.exp(-(th - 66.0) / -11.0))


def velocity_exc(theta_dot):
    """Sigmoid of angular velocity (deg/ms): −0.68 + 2.6 / (1 + exp(−2.8 (θ̇ − 0.48)))."""
    x = np.asarray(theta_dot, dtype=np.float64)
    return -0.68 + 2.6 / (1 + np.exp(-2.8 * (x - 0.48)))


def lc4_inh(theta):
    """Gaussian of angular size: −0.52 · exp(−(θ − 26)² / (2 · 7.8²))."""
    th = np.asarray(theta, dtype=np.float64)
    return -0.52 * np.exp(-((th - 26.0) ** 2) / (2 * 7.8**2))


def vonreyn2017_gf_vm(loom: Loom, t_ms: np.ndarray, dt_ms: float) -> dict[str, np.ndarray]:
    """GF membrane potential (mV re rest) of the von Reyn 2017 linear model, and its parts."""
    th, thd = loom.theta(t_ms), loom.theta_dot(t_ms)
    non_lc4 = size_exc(delay(th, DELAY_SIZE_EXC, dt_ms)) + INH_SCALE * size_inh(
        delay(th, DELAY_SIZE_INH, dt_ms)
    )
    lc4 = velocity_exc(delay(thd, DELAY_LC4_EXC, dt_ms)) + lc4_inh(delay(th, DELAY_LC4_INH, dt_ms))
    return {"vm": non_lc4 + lc4, "non_lc4": non_lc4, "lc4": lc4}


# ---- our synthetic encoder --------------------------------------------------------------


@dataclass(frozen=True)
class LoomEncoder:
    """Maps a loom to Poisson input rates (Hz) for the LC4 and LPLC2 populations.

    Shapes are von Reyn 2017's excitatory components, baseline-subtracted, rectified and
    normalised to a peak of 1; the gains (Hz) are free parameters fitted in M2. The size
    pathway is gated to expansion (LPLC2 does not respond to receding or static objects,
    Klapoetke et al. 2017). Delays are von Reyn's minus the model's synaptic delay, so that
    the total delay to the GF matches theirs.
    """

    gain_lc4_hz: float
    gain_lplc2_hz: float
    synaptic_delay_ms: float = 1.8

    def rates(self, loom: Loom, t_ms: np.ndarray, dt_ms: float) -> dict[str, np.ndarray]:
        th, thd = loom.theta(t_ms), loom.theta_dot(t_ms)
        v_shape = np.clip(velocity_exc(thd) - velocity_exc(0.0), 0.0, None)
        v_shape /= velocity_exc(np.inf) - velocity_exc(0.0)
        s_shape = size_exc(th) / 1.7 * (thd > 0)
        d_v = max(DELAY_LC4_EXC - self.synaptic_delay_ms, 0.0)
        d_s = max(DELAY_SIZE_EXC - self.synaptic_delay_ms, 0.0)
        return {
            "LC4": self.gain_lc4_hz * delay(v_shape, d_v, dt_ms),
            "LPLC2": self.gain_lplc2_hz * delay(s_shape, d_s, dt_ms),
        }
