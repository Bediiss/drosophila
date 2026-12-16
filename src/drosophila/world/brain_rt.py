"""Real-time brain for the sandbox: the frozen v1.0.0 escape circuit, stepped with numba.

Read-only over `load_baseline()`: the same 1,099 neurons, weights, GF threshold, GF noise
(Ornstein-Uhlenbeck), electrical kicks, delays and refractory rule as `sim.lif.LIFNetwork`,
and the same causal loom encoder as `sim.encoder.CausalLoomEncoder` (ADR 0012). The update
order mirrors `LIFNetwork.advance` step by step (one trial). Random numbers come from numba's
generator, not torch's, so noisy runs match `LIFNetwork` statistically, not spike for spike;
with deterministic drive they match exactly (tests/world/test_brain_rt.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numba as nb
import numpy as np

from drosophila.experiments.loom import GF_TYPE

OUT_TYPES = {
    "GF": (GF_TYPE,),
    "TTMn": ("TTMn",),
    "PSI": ("PSI",),
    "DLMn": ("DLMn a, b", "DLMn c-f"),
}


# ---- encoder (CausalLoomEncoder, step by step) ---------------------------------------------
@nb.njit(cache=True)
def _vel_exc(x):
    return -0.68 + 2.6 / (1.0 + math.exp(-2.8 * (x - 0.48)))


@nb.njit(cache=True)
def _size_exc(th):
    if th <= 0.0:
        return 0.0
    z = (math.log(th) - math.log(42.0)) ** 2 / (2 * 0.52**2)
    return 1.7 * math.exp(-z)


@nb.njit(cache=True, nogil=True)
def encoder_step(es, qv, qs, theta, p):
    """One 0.1 ms encoder step. es = [th_prev, visible_before, ys_v, ys_s, i_v, i_s];
    qv/qs: delay rings (length k_v / k_s); p = [g4, g2, dt, tau_m, a, cap, ve0, vden].
    Returns (LC4 Hz, LPLC2 Hz) for this step."""
    g4, g2, dt, tau_m, a, cap, ve0, vden = p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]
    th = theta if theta < cap else cap
    thd = (th - es[0]) / dt if es[1] > 0.5 else 0.0
    es[0] = th
    es[1] = 1.0 if th > 0.0 else 0.0
    yv = 0.0
    if thd > 0.0:
        yv = _vel_exc(thd) - ve0
        if yv < 0.0:
            yv = 0.0
    yv /= vden
    ys = _size_exc(th) / 1.7 if thd > 0.0 else 0.0
    sv = a * es[2] + (1 - a) * yv
    rv = sv + tau_m * (sv - es[2]) / dt
    es[2] = sv
    ss = a * es[3] + (1 - a) * ys
    rs = ss + tau_m * (ss - es[3]) / dt
    es[3] = ss
    rv = rv if rv > 0.0 else 0.0
    rs = rs if rs > 0.0 else 0.0
    kv, ks = qv.shape[0], qs.shape[0]
    if kv > 0:
        i = int(es[4])
        out_v = qv[i]
        qv[i] = rv
        es[4] = (i + 1) % kv
    else:
        out_v = rv
    if ks > 0:
        i = int(es[5])
        out_s = qs[i]
        qs[i] = rs
        es[5] = (i + 1) % ks
    else:
        out_s = rs
    return g4 * out_v, g2 * out_s


# ---- LIF step ------------------------------------------------------------------------------
@nb.njit(cache=True, nogil=True)
def _pick_hits(lo, hi, p, pw, targets, v, writable, mark):
    """Poisson inputs of one population (targets[lo:hi], same rate): the number of hits is
    Binomial(n, p) and the hit cells a uniform random subset of that size, which is the same
    distribution as an independent Bernoulli(p) per cell, without a draw per cell."""
    n = hi - lo
    k = np.random.binomial(n, p)
    if k == 0:
        return
    if k > n // 2:  # dense: per-cell draws are as cheap
        for j in range(lo, hi):
            if np.random.random() < p:
                i = targets[j]
                v[i] += pw * writable[i]
        return
    got = 0
    while got < k:
        j = lo + np.random.randint(0, n)
        if mark[j] == 0:
            mark[j] = 1
            got += 1
            i = targets[j]
            v[i] += pw * writable[i]
    for j in range(lo, hi):
        mark[j] = 0


@nb.njit(cache=True, nogil=True)
def lif_steps(
    n_steps,
    step0,
    v,
    g,
    last_spike,
    ring,
    ref_steps,
    th,
    blocked,
    crow,
    col,
    val,
    ek_crow,
    ek_col,
    ek_val,
    targets,
    n4,
    rates4,
    rates2,
    rand_mode,
    rand_fixed,
    bg_idx,
    bg_mu,
    bg_a,
    bg_s,
    bg_i,
    lifp,
    rec_idx,
    rec_v,
    out_neuron,
    out_step,
):
    """Advance one trial n_steps from absolute step `step0` (in place), mirroring
    LIFNetwork.advance: (1) exact update of non-refractory neurons (+ GF background current),
    (2) threshold, (3) delayed input delivery (dropped while refractory), (4) Poisson kicks,
    (5) electrical kicks, reset and outgoing input. Steps 1-3 are one pass per neuron (same
    arithmetic, same order). rates4/rates2: LC4 / LPLC2 rates (Hz) per step.
    rand_mode 1: Poisson hits drawn per population (binomial + random subset); 0: per cell,
    `rand_fixed < p` (deterministic tests, exactly LIFNetwork's rule).
    lifp = [v0, v_rst, a_m, a_s, c, pw, dt]. Records v of rec_idx after every step."""
    n = v.shape[0]
    d = ring.shape[0]
    v0, v_rst, a_m, a_s, c, pw, dt = lifp[0], lifp[1], lifp[2], lifp[3], lifp[4], lifp[5], lifp[6]
    nt = targets.shape[0]
    nbg = bg_idx.shape[0]
    bgpos = np.full(n, -1, np.int64)
    for j in range(nbg):
        bgpos[bg_idx[j]] = j
    writable = np.empty(n, np.float64)
    spk = np.empty(n, np.int64)
    kick = np.zeros(n, np.float64)
    mark = np.zeros(nt, np.int8)
    nout = 0
    for k in range(n_steps):
        step = step0 + k
        slot = step % d
        ns = 0
        for i in range(n):
            free = (step - last_spike[i]) >= ref_steps[i]
            if free:
                v[i] = v0 + (v[i] - v0) * a_m + g[i] * c
            j = bgpos[i]
            if j >= 0:
                if free:
                    v[i] += bg_i[j] * (1 - a_m)
                bg_i[j] = (
                    bg_mu[j]
                    + (bg_i[j] - bg_mu[j]) * bg_a[j]
                    + bg_s[j] * np.random.standard_normal()
                )
            if free:
                gi = g[i] * a_s
                # flush tiny conductances: subnormal floats (after long quiet periods) make
                # x86 arithmetic ~100x slower; 1e-30 mV-scale input has no effect at all
                g[i] = gi if (gi > 1e-30 or gi < -1e-30) else 0.0
            s = free and (v[i] > th[i]) and not blocked[i]
            if s:
                spk[ns] = i
                ns += 1
            w = 1.0 if (free and not s) else 0.0
            writable[i] = w
            g[i] += ring[slot, i] * w
            ring[slot, i] = 0.0
        # 4. Poisson kicks to v
        p4 = rates4[k] * dt / 1000.0
        p2 = rates2[k] * dt / 1000.0
        if rand_mode == 1:
            if p4 > 0.0:
                _pick_hits(0, n4, p4, pw, targets, v, writable, mark)
            if p2 > 0.0:
                _pick_hits(n4, nt, p2, pw, targets, v, writable, mark)
        else:
            for j in range(nt):
                p = p4 if j < n4 else p2
                if p > 0.0 and rand_fixed < p:
                    i = targets[j]
                    v[i] += pw * writable[i]
        # 5. electrical kicks, reset, schedule outgoing input (same slot = step + d)
        if ns > 0:
            if ek_crow.shape[0] > 1:
                for a in range(ns):
                    i = spk[a]
                    for q in range(ek_crow[i], ek_crow[i + 1]):
                        kick[ek_col[q]] += ek_val[q]
                for a in range(ns):
                    i = spk[a]
                    for q in range(ek_crow[i], ek_crow[i + 1]):
                        tgt = ek_col[q]
                        if kick[tgt] != 0.0:
                            v[tgt] += kick[tgt] * writable[tgt]
                            kick[tgt] = 0.0
            for a in range(ns):
                i = spk[a]
                v[i] = v_rst
                g[i] = 0.0
                last_spike[i] = step
                if nout < out_neuron.shape[0]:
                    out_neuron[nout] = i
                    out_step[nout] = step
                nout += 1
                for q in range(crow[i], crow[i + 1]):
                    ring[slot, col[q]] += val[q]
        for j in range(rec_idx.shape[0]):
            rec_v[k, j] = v[rec_idx[j]]
    return nout


@nb.njit(cache=True)
def _seed(s):
    np.random.seed(s)


@nb.njit(cache=True)
def _bg_init(bg_mu, bg_sig, bg_i):
    for j in range(bg_i.shape[0]):
        bg_i[j] = bg_mu[j] + bg_sig[j] * np.random.standard_normal()


@nb.njit(cache=True, nogil=True)
def tick(
    n_sub,
    theta_sub,
    es,
    qv,
    qs,
    encp,
    step0,
    v,
    g,
    last_spike,
    ring,
    ref_steps,
    th,
    blocked,
    crow,
    col,
    val,
    ek_crow,
    ek_col,
    ek_val,
    targets,
    n4,
    bg_idx,
    bg_mu,
    bg_a,
    bg_s,
    bg_i,
    lifp,
    rec_idx,
    rec_v,
    out_neuron,
    out_step,
    rates_out,
):
    """Encoder + network for n_sub steps (theta per step). rates_out[k] = (LC4, LPLC2)."""
    r4 = np.empty(n_sub)
    r2 = np.empty(n_sub)
    for k in range(n_sub):
        a, b = encoder_step(es, qv, qs, theta_sub[k], encp)
        r4[k] = a
        r2[k] = b
        rates_out[k, 0] = a
        rates_out[k, 1] = b
    return lif_steps(
        n_sub,
        step0,
        v,
        g,
        last_spike,
        ring,
        ref_steps,
        th,
        blocked,
        crow,
        col,
        val,
        ek_crow,
        ek_col,
        ek_val,
        targets,
        n4,
        r4,
        r2,
        1,
        0.0,
        bg_idx,
        bg_mu,
        bg_a,
        bg_s,
        bg_i,
        lifp,
        rec_idx,
        rec_v,
        out_neuron,
        out_step,
    )


def encoder_params(enc) -> np.ndarray:
    """encoder_step parameters from a sim.encoder.CausalLoomEncoder (frozen gains, delays)."""
    ve0 = -0.68 + 2.6 / (1.0 + math.exp(-2.8 * (0.0 - 0.48)))
    return np.array([enc.g4, enc.g2, enc.dt, enc.tau_m, enc.a, enc.cap, ve0, 1.92 - ve0])


@dataclass
class TickResult:
    spikes: np.ndarray  # (k, 2): neuron, absolute step
    v_gf: np.ndarray  # (n_sub, 2) mV re rest, [R, L] in circuit order
    rates: np.ndarray  # (n_sub, 2): LC4, LPLC2 Hz


class RealtimeBrain:
    """The frozen escape circuit as one live trial. Feed theta (deg, uncapped) per 0.1 ms."""

    def __init__(
        self, baseline, seed: int = 0, *, gf_noise: bool = True, silence_types: tuple[str, ...] = ()
    ):
        from drosophila.body.closed_loop import causal_encoder

        b = baseline
        net, p = b.circuit.built.net, b.circuit.params
        self.n, self.dt = net.n, p.dt
        a_m, a_s, c = p.decay()
        self.lifp = np.array([p.v_0, p.v_rst, a_m, a_s, c, p.poisson_weight, p.dt])
        self.v_0 = p.v_0
        self.crow = net.crow.numpy().astype(np.int64)
        self.col = net.col.numpy().astype(np.int64)
        val = net.val.numpy().astype(np.float64).copy()
        if net.ek is not None:
            self.ek_crow = net.ek[0].numpy().astype(np.int64)
            self.ek_col = net.ek[1].numpy().astype(np.int64)
            ek_val = net.ek[2].numpy().astype(np.float64).copy()
        else:
            self.ek_crow = np.zeros(1, np.int64)
            self.ek_col = np.zeros(0, np.int64)
            ek_val = np.zeros(0)
        self._val0, self._ek0 = val, ek_val  # the frozen weights; never modified
        self._circuit = b.circuit
        self.silenced: tuple[str, ...] = ()
        self.set_silenced(silence_types)
        self.lc4, self.lplc2 = b.circuit.idx("LC4"), b.circuit.idx("LPLC2")
        self.targets = np.array(self.lc4 + self.lplc2, np.int64)
        self.n4 = len(self.lc4)
        self.ref_steps = np.full(self.n, p.ref_steps, np.int64)
        self.ref_steps[self.targets] = 0
        self.th = np.full(self.n, p.v_th)
        for i, thr in b.v_th_mv.items():
            self.th[int(i)] = float(thr)
        self.blocked = np.zeros(self.n, np.bool_)
        self.gf = np.array(b.circuit.idx(GF_TYPE), np.int64)
        bg = b.background if gf_noise else None
        if bg is not None:
            self.bg_idx = np.array(bg.targets, np.int64)
            self.bg_mu = np.asarray(bg.mu_per_target(), np.float64)
            sig = np.full(len(self.bg_idx), bg.sigma_current())
            self.bg_a = np.full(len(self.bg_idx), math.exp(-p.dt / bg.tau_ms))
            self.bg_s = sig * np.sqrt(1 - self.bg_a**2)
            self._bg_sig = sig
        else:
            self.bg_idx = np.zeros(0, np.int64)
            self.bg_mu = self.bg_a = self.bg_s = self._bg_sig = np.zeros(0)
        enc = causal_encoder(b)
        self.encp = encoder_params(enc)
        self.k_v, self.k_s = enc.k_v, enc.k_s
        self.cells = self._cells(b)
        self.reset(seed)

    # ---- live perturbations, snapshots ---------------------------------------------------------
    SILENCEABLE = {"GF": (GF_TYPE,), "LC4": ("LC4",), "LPLC2": ("LPLC2",)}

    def set_silenced(self, names) -> None:
        """Silence cell types live ("GF", "LC4", "LPLC2", or circuit type names): their
        outgoing chemical and electrical weights are zero (they may still spike, as in M3's
        silencing experiments). Works on copies; the frozen weights are untouched."""
        names = tuple(sorted(set(names)))
        val, ek = self._val0.copy(), self._ek0.copy()
        types = [tt for nm in names for tt in self.SILENCEABLE.get(nm, (nm,))]
        for i in self._circuit.idx(*types) if types else []:
            val[self.crow[i] : self.crow[i + 1]] = 0.0
            ek[self.ek_crow[i] : self.ek_crow[i + 1]] = 0.0
        self.val, self.ek_val = val, ek
        self.silenced = names

    def snapshot(self) -> dict:
        """The whole dynamic state (for resume-from-rewind). Pair with reseed()."""
        return {
            "v": self.v.copy(),
            "g": self.g.copy(),
            "last_spike": self.last_spike.copy(),
            "ring": self.ring.copy(),
            "bg_i": self.bg_i.copy(),
            "es": self.es.copy(),
            "qv": self.qv.copy(),
            "qs": self.qs.copy(),
            "step": self.step,
            "silenced": self.silenced,
        }

    def restore(self, s: dict) -> None:
        for k in ("v", "g", "last_spike", "ring", "bg_i", "es", "qv", "qs"):
            getattr(self, k)[...] = s[k]
        self.step = s["step"]
        if s["silenced"] != self.silenced:
            self.set_silenced(s["silenced"])

    @staticmethod
    def reseed(seed: int) -> None:
        """Restart numba's random stream (noise, Poisson inputs) from a known seed."""
        _seed(int(seed) & 0x7FFFFFFF)

    def _cells(self, b) -> dict[str, list[int]]:
        return {name: b.circuit.idx(*types) for name, types in OUT_TYPES.items()}

    def reset(self, seed: int) -> None:
        _seed(int(seed))
        n = self.n
        self.v = np.full(n, self.v_0)
        self.g = np.zeros(n)
        self.last_spike = np.full(n, -(10**9), np.int64)
        self.ring = np.zeros((int(round(1.8 / self.dt)), n))
        self.bg_i = np.zeros(len(self.bg_idx))
        _bg_init(self.bg_mu, self._bg_sig, self.bg_i)
        self.es = np.zeros(6)
        self.qv = np.zeros(self.k_v)
        self.qs = np.zeros(self.k_s)
        self.step = 0
        self._out_n = np.zeros(4096, np.int64)
        self._out_s = np.zeros(4096, np.int64)

    def tick(self, theta_sub: np.ndarray) -> TickResult:
        """Advance len(theta_sub) steps of 0.1 ms; theta = the threat's angular size (deg)."""
        theta_sub = np.ascontiguousarray(theta_sub, np.float64)
        n_sub = len(theta_sub)
        rec = np.empty((n_sub, len(self.gf)))
        rates = np.empty((n_sub, 2))
        k = tick(
            n_sub,
            theta_sub,
            self.es,
            self.qv,
            self.qs,
            self.encp,
            self.step,
            self.v,
            self.g,
            self.last_spike,
            self.ring,
            self.ref_steps,
            self.th,
            self.blocked,
            self.crow,
            self.col,
            self.val,
            self.ek_crow,
            self.ek_col,
            self.ek_val,
            self.targets,
            self.n4,
            self.bg_idx,
            self.bg_mu,
            self.bg_a,
            self.bg_s,
            self.bg_i,
            self.lifp,
            self.gf,
            rec,
            self._out_n,
            self._out_s,
            rates,
        )
        self.step += n_sub
        k = min(k, len(self._out_n))
        sp = np.stack([self._out_n[:k], self._out_s[:k]], axis=1).copy()
        return TickResult(sp, rec - self.v_0, rates)
