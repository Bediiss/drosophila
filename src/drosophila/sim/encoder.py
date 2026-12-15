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

import hashlib
import math
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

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

    inverse_filter (M2 revision, 2026-12-12): von Reyn's components are GF *voltage*; used
    directly as rates, the GF membrane smooths them, which erases the brief size signal of fast
    looms. With inverse_filter=True the shapes are first passed through the inverse of the GF's
    synaptic filter (tau_m, tau_syn), so that after the GF's membrane they reproduce the shape:
    r = y + (tau_m + tau_syn) y' + tau_m tau_syn y''. y is smoothed with a fixed Gaussian
    (smooth_ms) before differentiating, and negative rates are clipped to 0.

    The clipping leaves an artifact: when the loom stops, the shape drops abruptly, the
    analytic inverse gives a negative dip then a positive rebound, and only the rebound
    survives, as a spurious LC burst after the loom stops. inverse_filter="nnls" (2026-12-14)
    replaces it with a regularised non-negative deconvolution (`nnls_psp_deconvolve`): the
    smooth non-negative rate whose filtered output best matches the shape. True and
    "analytic" keep the old method, so earlier runs (data/runs/m2c) still reproduce.
    """

    gain_lc4_hz: float
    gain_lplc2_hz: float
    synaptic_delay_ms: float = 1.8
    inverse_filter: bool | str = False  # False, True / "analytic", or "nnls"
    tau_m_ms: float = 20.0
    tau_syn_ms: float = 5.0
    smooth_ms: float = 1.0  # analytic method only
    nnls_bin_ms: float = 1.0  # nnls method only
    nnls_smoothness: float = 0.1  # nnls method only: weight of the second-difference penalty

    @property
    def method(self) -> str:
        """'none', 'analytic' or 'nnls'."""
        if self.inverse_filter in (False, None, "none"):
            return "none"
        if self.inverse_filter in (True, "analytic"):
            return "analytic"
        if self.inverse_filter == "nnls":
            return "nnls"
        raise ValueError(f"unknown inverse_filter {self.inverse_filter!r}")

    def rates(self, loom: Loom, t_ms: np.ndarray, dt_ms: float) -> dict[str, np.ndarray]:
        th, thd = loom.theta(t_ms), loom.theta_dot(t_ms)
        v_shape = np.clip(velocity_exc(thd) - velocity_exc(0.0), 0.0, None)
        v_shape /= velocity_exc(np.inf) - velocity_exc(0.0)
        s_shape = size_exc(th) / 1.7 * (thd > 0)
        if self.method == "analytic":
            v_shape = inverse_psp_filter(
                v_shape, dt_ms, self.tau_m_ms, self.tau_syn_ms, self.smooth_ms
            )
            s_shape = inverse_psp_filter(
                s_shape, dt_ms, self.tau_m_ms, self.tau_syn_ms, self.smooth_ms
            )
        elif self.method == "nnls":
            kw = dict(
                tau_m_ms=self.tau_m_ms,
                tau_syn_ms=self.tau_syn_ms,
                bin_ms=self.nnls_bin_ms,
                smoothness=self.nnls_smoothness,
            )
            v_shape = nnls_psp_deconvolve(v_shape, dt_ms, **kw)
            s_shape = nnls_psp_deconvolve(s_shape, dt_ms, **kw)
        d_v = max(DELAY_LC4_EXC - self.synaptic_delay_ms, 0.0)
        d_s = max(DELAY_SIZE_EXC - self.synaptic_delay_ms, 0.0)
        return {
            "LC4": self.gain_lc4_hz * delay(v_shape, d_v, dt_ms),
            "LPLC2": self.gain_lplc2_hz * delay(s_shape, d_s, dt_ms),
        }


def inverse_psp_filter(
    y: np.ndarray, dt_ms: float, tau_m_ms: float, tau_syn_ms: float, smooth_ms: float = 1.0
) -> np.ndarray:
    """Input rate shape r that drives a two-time-constant membrane to the voltage shape y.

    For tau_syn g' = -g + tau_syn J and tau_m u' = -u + g, the input J giving u = y is
    proportional to y + (tau_m + tau_syn) y' + tau_m tau_syn y''. y is smoothed with a
    Gaussian of SD smooth_ms first (onset steps would otherwise become one-step spikes), and
    the result is clipped at 0 (rates cannot be negative).
    """
    y = np.asarray(y, dtype=np.float64)
    if smooth_ms > 0:
        half = int(np.ceil(4 * smooth_ms / dt_ms))
        k = np.exp(-0.5 * (np.arange(-half, half + 1) * dt_ms / smooth_ms) ** 2)
        y = np.convolve(np.pad(y, half, mode="edge"), k / k.sum(), mode="valid")
    d1 = np.gradient(y, dt_ms)
    d2 = np.gradient(d1, dt_ms)
    r = y + (tau_m_ms + tau_syn_ms) * d1 + tau_m_ms * tau_syn_ms * d2
    return np.clip(r, 0.0, None)


def psp_kernel(n_bins: int, bin_ms: float, tau_m_ms: float, tau_syn_ms: float) -> np.ndarray:
    """Voltage response per bin to a unit-area input in one bin, for tau_syn g' = -g + J and
    tau_m u' = -u + g. Area 1, so a constant input r gives u = r (same scale as the analytic
    inverse)."""
    t = (np.arange(n_bins) + 0.5) * bin_ms
    return (np.exp(-t / tau_m_ms) - np.exp(-t / tau_syn_ms)) / (tau_m_ms - tau_syn_ms) * bin_ms


_NNLS_CACHE: dict[str, np.ndarray] = {}


def nnls_psp_deconvolve(
    y: np.ndarray,
    dt_ms: float,
    *,
    tau_m_ms: float = 20.0,
    tau_syn_ms: float = 5.0,
    bin_ms: float = 1.0,
    smoothness: float = 0.1,
    tail_ms: float = 150.0,
) -> np.ndarray:
    """Smooth non-negative input rate r whose PSP-filtered output best matches y.

    Solves min ||K r - y||^2 + smoothness * ||D2 r||^2 subject to r >= 0, where K convolves
    with `psp_kernel` and D2 is the second difference, on bins of bin_ms (default 1 ms) over
    the support of y plus tail_ms. The penalty keeps r a smooth trace rather than a comb of
    1 ms spikes, which would synchronise the Poisson-driven LC cells into volleys. No clipping
    is needed, so there is no rebound when y drops (the old analytic method's artifact). r is
    returned on the original dt grid by linear interpolation. Results are cached by input.
    """
    y = np.asarray(y, dtype=np.float64)
    key = hashlib.sha1(
        y.tobytes() + np.array([dt_ms, tau_m_ms, tau_syn_ms, bin_ms, smoothness, tail_ms]).tobytes()
    ).hexdigest()
    if key in _NNLS_CACHE:
        return _NNLS_CACHE[key].copy()
    k = max(int(round(bin_ms / dt_ms)), 1)
    n = len(y) // k
    yb = y[: n * k].reshape(n, k).mean(axis=1)
    out = np.zeros_like(y)
    nz = np.nonzero(yb > 1e-9)[0]
    if nz.size:
        a = max(nz[0] - 5, 0)
        b = min(nz[-1] + int(round(tail_ms / bin_ms)), n)
        m = b - a
        h = psp_kernel(m, bin_ms, tau_m_ms, tau_syn_ms)
        rows = np.arange(m)[:, None] - np.arange(m)[None, :]
        kmat = np.where(rows >= 0, h[np.clip(rows, 0, None)], 0.0)
        d2 = np.zeros((max(m - 2, 0), m))
        i = np.arange(m - 2)
        d2[i, i], d2[i, i + 1], d2[i, i + 2] = 1.0, -2.0, 1.0
        a_mat = np.vstack([kmat, np.sqrt(smoothness) * d2])
        rhs = np.concatenate([yb[a:b], np.zeros(d2.shape[0])])
        r, _ = nnls(a_mat, rhs, maxiter=50 * m)
        rb = np.zeros(n)
        rb[a:b] = r
        out = np.interp(np.arange(len(y)) * dt_ms, (np.arange(n) + 0.5) * bin_ms, rb)
        out[out < 0] = 0.0
    _NNLS_CACHE[key] = out
    return out.copy()


class CausalLoomEncoder:
    """Causal, step-by-step LC4/LPLC2 rates from live (theta, dtheta/dt): M4 closed loop.

    Same von Reyn 2017 shapes, gains and delays as `LoomEncoder`, but every output depends only
    on the past, so it can be driven by a live, fly-dependent loom. Instead of the frozen
    encoder's offline NNLS deconvolution (non-causal; it ends LC4 drive about 18 ms before the
    90 deg stop), each shape y is smoothed by a one-sided exponential (smooth_ms) and passed
    through the inverse of the membrane leak only, r = y + tau_m dy/dt (backward difference),
    clipped at 0. Dropping the second-order tau_syn term avoids the post-stop rebound of the
    analytic inverse. No refit: use the frozen gains.

    Visual cap: theta is capped at `cap_deg` (90 deg, like the open-loop loom) before the
    shapes are computed, and dtheta/dt comes from the capped theta, so it can't diverge as the
    object closes in. The physical object is unaffected (ADR 0011).
    """

    def __init__(
        self,
        gain_lc4_hz: float,
        gain_lplc2_hz: float,
        dt_ms: float,
        *,
        synaptic_delay_ms: float = 1.8,
        tau_m_ms: float = 20.0,
        smooth_ms: float = 1.0,
        cap_deg: float = 90.0,
    ):
        self.g4, self.g2, self.dt = gain_lc4_hz, gain_lplc2_hz, dt_ms
        self.tau_m, self.cap = tau_m_ms, cap_deg
        self.a = math.exp(-dt_ms / smooth_ms) if smooth_ms > 0 else 0.0
        self.k_v = max(round((DELAY_LC4_EXC - synaptic_delay_ms) / dt_ms), 0)
        self.k_s = max(round((DELAY_SIZE_EXC - synaptic_delay_ms) / dt_ms), 0)
        self.reset()

    def reset(self) -> None:
        self.th_prev = None
        self.ys = {"v": 0.0, "s": 0.0}
        self.ys_prev = {"v": 0.0, "s": 0.0}
        self.q_v = deque([0.0] * self.k_v)
        self.q_s = deque([0.0] * self.k_s)

    def step(self, theta_deg: float) -> tuple[float, float]:
        """Advance one dt with the current (uncapped) angular size; returns (LC4, LPLC2) Hz."""
        th = min(float(theta_deg), self.cap)
        # deg/ms; 0 on the step the object appears (theta jumps from 0 to its start size),
        # as the open-loop loom's analytic dtheta/dt ignores the appearance
        visible_before = self.th_prev is not None and self.th_prev > 0
        thd = (th - self.th_prev) / self.dt if visible_before else 0.0
        self.th_prev = th
        y_v = max(float(velocity_exc(thd) - velocity_exc(0.0)), 0.0) if thd > 0 else 0.0
        y_v /= float(velocity_exc(np.inf) - velocity_exc(0.0))
        y_s = float(size_exc(th)) / 1.7 * (thd > 0)
        out = {}
        for key, y in (("v", y_v), ("s", y_s)):
            prev = self.ys[key]
            sm = self.a * prev + (1 - self.a) * y
            r = sm + self.tau_m * (sm - prev) / self.dt
            self.ys[key] = sm
            out[key] = max(r, 0.0)
        # delays: output the value from exactly k steps ago (0 before that)
        rv, rs = out["v"], out["s"]
        if self.k_v:
            self.q_v.append(rv)
            rv = self.q_v.popleft()
        if self.k_s:
            self.q_s.append(rs)
            rs = self.q_s.popleft()
        return self.g4 * rv, self.g2 * rs

    def rates_from_theta(self, theta_deg: np.ndarray) -> dict[str, np.ndarray]:
        """Run `step` over a whole sampled theta(t) (for checks against the offline encoder)."""
        self.reset()
        out = np.array([self.step(t) for t in theta_deg])
        return {"LC4": out[:, 0], "LPLC2": out[:, 1]}
