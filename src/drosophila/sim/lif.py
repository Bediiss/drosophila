"""Leaky integrate-and-fire network, equivalent to Shiu et al. 2024 (see ADR 0003).

Units: time in ms, voltage in mV, rates in Hz.

Per step (same order as Brian2 in the reference model):
  1. exact update of v and g for non-refractory neurons (+ optional gap-junction term)
  2. spike if v > v_th and not refractory
  3. deliver synaptic input scheduled for this step (spikes from `delay_steps` ago): g += w
  4. Poisson input: v += poisson_weight for each event
  5. reset spiking neurons: v = v_rst, g = 0

Optional background current (ADR 0006): an Ornstein-Uhlenbeck current I_bg enters the
membrane equation, tau_m v' = -(v - v_0) + g + I_bg, for the chosen neurons. It evolves every
step, including while a neuron is refractory (only v is clamped then).

Input arriving at a refractory neuron (including one that spikes this step) is dropped, not
stored: in Brian2, variables marked "(unless refractory)" get a conditional write on
not_refractory, which also blocks synaptic and Poisson updates (ADR 0003).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class LIFParams:
    """Defaults are Shiu et al. 2024 `default_params` (model.py at commit 91bdd1e)."""

    v_0: float = -52.0  # mV resting potential
    v_rst: float = -52.0  # mV reset potential
    v_th: float = -45.0  # mV threshold
    tau_m: float = 20.0  # ms membrane time constant
    tau_syn: float = 5.0  # ms synaptic time constant
    t_ref: float = 2.2  # ms refractory period
    t_delay: float = 1.8  # ms synaptic delay
    w_syn: float = 0.275  # mV per synapse
    f_poisson: float = 250.0  # Poisson kick = w_syn * f_poisson (68.75 mV)
    dt: float = 0.1  # ms

    @property
    def delay_steps(self) -> int:
        return round(self.t_delay / self.dt)

    @property
    def ref_steps(self) -> int:
        return round(self.t_ref / self.dt)

    @property
    def poisson_weight(self) -> float:
        return self.w_syn * self.f_poisson

    def with_w_syn(self, w_syn: float) -> LIFParams:
        """Copy with a different synaptic weight per synapse, keeping the Poisson kick
        (w_syn × f_poisson) unchanged, so only synaptic transmission is rescaled."""
        from dataclasses import replace

        return replace(self, w_syn=w_syn, f_poisson=self.poisson_weight / w_syn)

    def decay(self) -> tuple[float, float, float]:
        """(a_m, a_s, c) for the exact one-step update."""
        a_m = math.exp(-self.dt / self.tau_m)
        a_s = math.exp(-self.dt / self.tau_syn)
        c = self.tau_syn / (self.tau_syn - self.tau_m) * (a_s - a_m)
        return a_m, a_s, c


@dataclass(frozen=True)
class Background:
    """Ornstein-Uhlenbeck background current for neurons whose real input is mostly outside
    the simulated circuit (ADR 0006, assumption G11).

    tau_m v' = -(v - v_0) + g + I_bg, with tau_I I_bg' = -(I_bg - mu) + noise. For a free
    membrane this gives a mean depolarisation mu_v_mv and a voltage SD sigma_v_mv:
    Var(v) = sigma_I^2 tau_I / (tau_I + tau_m), so sigma_I = sigma_V sqrt((tau_I + tau_m) / tau_I).
    mu_scale optionally scales mu per target (e.g. by missing-input fraction).
    """

    targets: tuple[int, ...]
    mu_v_mv: float
    sigma_v_mv: float
    tau_ms: float = 5.0
    tau_m_ms: float = 20.0
    mu_scale: tuple[float, ...] | None = None

    def sigma_current(self) -> float:
        return self.sigma_v_mv * math.sqrt((self.tau_ms + self.tau_m_ms) / self.tau_ms)

    def mu_per_target(self) -> np.ndarray:
        mu = np.full(len(self.targets), self.mu_v_mv, dtype=np.float64)
        if self.mu_scale is not None:
            if len(self.mu_scale) != len(self.targets):
                raise ValueError("mu_scale must have one value per target")
            mu = mu * np.asarray(self.mu_scale, dtype=np.float64)
        return mu


@dataclass
class SimResult:
    """Spikes as parallel arrays (one entry per spike)."""

    trial: np.ndarray
    neuron: np.ndarray
    step: np.ndarray
    n_trials: int
    n_neurons: int
    dt: float
    n_steps: int
    bg_trace: np.ndarray | None = None  # (n_steps, n_trials, n_recorded_bg) I_bg in mV, if asked

    @property
    def t_ms(self) -> np.ndarray:
        return self.step * self.dt

    def rates_hz(self) -> np.ndarray:
        """Mean firing rate per neuron over trials, in Hz."""
        counts = np.bincount(self.neuron, minlength=self.n_neurons)
        return counts / (self.n_trials * self.n_steps * self.dt / 1000.0)

    def counts_per_trial(self, neuron: int) -> np.ndarray:
        sel = self.neuron == neuron
        return np.bincount(self.trial[sel], minlength=self.n_trials)


@dataclass
class SimState:
    """Mutable simulation state between `LIFNetwork.advance` calls (resumable stepping)."""

    n_trials: int
    gen: torch.Generator
    v: torch.Tensor
    g: torch.Tensor
    last_spike: torch.Tensor
    ring: torch.Tensor
    step: int
    ref_steps: torch.Tensor
    targets: torch.Tensor
    val: torch.Tensor
    ek_val: torch.Tensor | None
    blocked: torch.Tensor
    th: torch.Tensor
    bg: dict | None
    drop_refractory_input: bool
    rec_idx: torch.Tensor | None
    bg_rec_cols: torch.Tensor | None


class LIFNetwork:
    """A fixed network: weights, refractory periods, optional gap junctions.

    weights: (n, n) sparse CSR tensor, row = presynaptic, col = postsynaptic, values in mV
        (already signed and scaled, e.g. sign × synapse count × w_syn).
    gap: optional (n, n) sparse tensor of dimensionless coupling k_ij (symmetric).
    electrical_kick: optional (n, n) sparse CSR tensor, row = presynaptic, values in mV. When
        the presynaptic neuron spikes, the partner's v jumps by that amount in the same step
        (no synaptic delay), standing in for current through a gap junction during a spike,
        which an LIF reset cannot carry. Directed (rectifying), off by default (M2).
    """

    def __init__(
        self,
        weights: torch.Tensor,
        params: LIFParams | None = None,
        *,
        gap: torch.Tensor | None = None,
        electrical_kick: torch.Tensor | None = None,
        dtype: torch.dtype = torch.float64,
    ):
        if weights.layout != torch.sparse_csr:
            raise ValueError("weights must be a sparse CSR tensor (row = presynaptic)")
        n = weights.shape[0]
        if weights.shape != (n, n):
            raise ValueError(f"weights must be square, got {tuple(weights.shape)}")
        self.n = n
        self.params = params or LIFParams()
        self.dtype = dtype
        self.crow = weights.crow_indices().to(torch.int64)
        self.col = weights.col_indices().to(torch.int64)
        self.val = weights.values().to(dtype)
        self.gap = None
        if gap is not None:
            if gap.shape != (n, n):
                raise ValueError("gap must have the same shape as weights")
            g = gap.to_sparse_coo().coalesce().to(dtype)
            self.gap = g
            self.gap_rowsum = torch.sparse.sum(g, dim=1).to_dense()
        self.ek = None
        if electrical_kick is not None:
            if electrical_kick.layout != torch.sparse_csr or electrical_kick.shape != (n, n):
                raise ValueError("electrical_kick must be an (n, n) sparse CSR tensor")
            self.ek = (
                electrical_kick.crow_indices().to(torch.int64),
                electrical_kick.col_indices().to(torch.int64),
                electrical_kick.values().to(dtype),
            )

    def run(
        self,
        n_steps: int,
        *,
        n_trials: int = 1,
        seed: int = 0,
        poisson_targets: list[int] | np.ndarray | None = None,
        poisson_rate_hz: float | np.ndarray = 0.0,
        silenced: list[int] | np.ndarray | None = None,
        no_spike: list[int] | np.ndarray | None = None,
        drop_refractory_input: bool = True,
        v_init: torch.Tensor | None = None,
        g_init: torch.Tensor | None = None,
        record_v: list[int] | None = None,
        background: Background | Sequence[Background] | None = None,
        record_bg: bool = False,
        v_th_mv: dict[int, float] | None = None,
    ) -> tuple[SimResult, torch.Tensor | None]:
        """Simulate `n_steps` steps for `n_trials` independent trials.

        Poisson targets get refractory period 0 and are kicked by `params.poisson_weight`
        with probability rate × dt per step (as Brian2 `PoissonInput(N=1)`).
        poisson_rate_hz: one rate for all targets, or an array (n_steps, n_targets) of
        time-varying rates (Hz), e.g. from the loom encoder.
        Silenced neurons still spike but send no synaptic output (as Shiu's `silence`),
        chemical or electrical.
        no_spike: neurons whose spiking is blocked (threshold never reached). Used to read a
        neuron's subthreshold response, as in a recording with spikes blocked.
        drop_refractory_input: True (default) reproduces Brian2: input to a refractory neuron
            is lost. False stores synaptic input in g instead (sensitivity analysis; M2).
        record_v: neuron indices whose membrane potential is recorded at every step (after
        reset), returned as (n_steps, n_trials, len(record_v)).
        background: optional OU background current for some neurons (ADR 0006); one
            Background or several with disjoint targets (e.g. interneurons and the GF, ADR 0007).
        v_th_mv: optional per-neuron spike thresholds (mV), {index: threshold}; all others keep
            params.v_th (ADR 0007).
        record_bg: also record I_bg for the record_v neurons that get background
            (SimResult.bg_trace), e.g. to check that it keeps evolving while refractory.
        """
        state = self.start(
            n_trials=n_trials,
            seed=seed,
            poisson_targets=poisson_targets,
            silenced=silenced,
            no_spike=no_spike,
            drop_refractory_input=drop_refractory_input,
            v_init=v_init,
            g_init=g_init,
            record_v=record_v,
            background=background,
            record_bg=record_bg,
            v_th_mv=v_th_mv,
        )
        return self.advance(state, n_steps, poisson_rate_hz)

    def start(
        self,
        *,
        n_trials: int = 1,
        seed: int = 0,
        poisson_targets: list[int] | np.ndarray | None = None,
        silenced: list[int] | np.ndarray | None = None,
        no_spike: list[int] | np.ndarray | None = None,
        drop_refractory_input: bool = True,
        v_init: torch.Tensor | None = None,
        g_init: torch.Tensor | None = None,
        record_v: list[int] | None = None,
        background: Background | Sequence[Background] | None = None,
        record_bg: bool = False,
        v_th_mv: dict[int, float] | None = None,
    ) -> SimState:
        """Initial state for `advance` (resumable stepping, M4 closed loop). Arguments as in
        `run`. `run` is exactly `start` followed by one `advance`; advancing the same state in
        several chunks gives bit-identical results (same random draws, same step clock)."""
        p = self.params
        n, b, dt = self.n, n_trials, p.dt
        gen = torch.Generator().manual_seed(seed)

        v = torch.full((b, n), p.v_0, dtype=self.dtype) if v_init is None else v_init.clone()
        g = torch.zeros((b, n), dtype=self.dtype) if g_init is None else g_init.clone()
        v, g = v.reshape(b, n).to(self.dtype), g.reshape(b, n).to(self.dtype)

        ref_steps = torch.full((n,), p.ref_steps, dtype=torch.int64)
        targets = torch.as_tensor(
            np.asarray(poisson_targets if poisson_targets is not None else [], dtype=np.int64)
        )
        ref_steps[targets] = 0
        last_spike = torch.full((b, n), -(10**9), dtype=torch.int64)

        val = self.val
        if silenced is not None and len(silenced):
            val = val.clone()
            sil = torch.as_tensor(np.asarray(silenced, dtype=np.int64))
            for i in sil.tolist():
                val[self.crow[i] : self.crow[i + 1]] = 0.0
        ek_val = None if self.ek is None else self.ek[2]
        if self.ek is not None and silenced is not None and len(silenced):
            # A silenced neuron sends nothing: no electrical spike transmission either.
            ek_val = ek_val.clone()
            for i in np.asarray(silenced, dtype=np.int64).tolist():
                ek_val[self.ek[0][i] : self.ek[0][i + 1]] = 0.0

        d = p.delay_steps
        if d < 1:
            raise ValueError("delay must be at least one step")
        ring = torch.zeros((d, b * n), dtype=self.dtype)
        blocked = torch.zeros(n, dtype=torch.bool)
        if no_spike is not None and len(no_spike):
            blocked[torch.as_tensor(np.asarray(no_spike, dtype=np.int64))] = True

        th = torch.full((n,), p.v_th, dtype=self.dtype)
        if v_th_mv:
            for i, thr in v_th_mv.items():  # not `val`: that name holds the weights
                th[int(i)] = float(thr)

        bg = None
        bgs = (
            []
            if background is None
            else ([background] if isinstance(background, Background) else list(background))
        )
        bgs = [x for x in bgs if len(x.targets)]
        if bgs:
            tg, mus, sig, ai = [], [], [], []
            for x in bgs:
                if x.tau_m_ms != p.tau_m:
                    raise ValueError("background.tau_m_ms must equal params.tau_m")
                tg += list(x.targets)
                mus.append(x.mu_per_target())
                sig += [x.sigma_current()] * len(x.targets)
                ai += [math.exp(-dt / x.tau_ms)] * len(x.targets)
            if len(set(tg)) != len(tg):
                raise ValueError("background targets must not overlap")
            bg_idx = torch.as_tensor(np.asarray(tg, dtype=np.int64))
            mu = torch.as_tensor(np.concatenate(mus), dtype=self.dtype)
            sig_t = torch.as_tensor(sig, dtype=self.dtype)
            a_i = torch.as_tensor(ai, dtype=self.dtype)
            s_i = sig_t * torch.sqrt(1 - a_i**2)
            # start each current in its stationary distribution
            i_bg = mu + sig_t * torch.randn((b, len(bg_idx)), generator=gen, dtype=self.dtype)
            bg = {"idx": bg_idx, "mu": mu, "a_i": a_i, "s_i": s_i, "i": i_bg}
        bg_rec_cols = None
        if record_bg and bg is not None and record_v is not None:
            pos = {int(c): k for k, c in enumerate(bg["idx"].tolist())}
            bg_rec_cols = torch.as_tensor([pos[int(c)] for c in record_v if int(c) in pos])
        rec_idx = None if record_v is None else torch.as_tensor(record_v, dtype=torch.int64)
        return SimState(
            n_trials=b,
            gen=gen,
            v=v,
            g=g,
            last_spike=last_spike,
            ring=ring,
            step=0,
            ref_steps=ref_steps,
            targets=targets,
            val=val,
            ek_val=ek_val,
            blocked=blocked,
            th=th,
            bg=bg,
            drop_refractory_input=drop_refractory_input,
            rec_idx=rec_idx,
            bg_rec_cols=bg_rec_cols,
        )

    def advance(
        self, state: SimState, n_steps: int, poisson_rate_hz: float | np.ndarray = 0.0
    ) -> tuple[SimResult, torch.Tensor | None]:
        """Advance `state` by `n_steps` steps (in place). poisson_rate_hz: one rate, or an array
        (n_steps, n_targets) for these steps. Spike steps in the result are absolute (counted
        from the start), and SimResult.n_steps is this chunk's length."""
        p = self.params
        n, b, dt = self.n, state.n_trials, p.dt
        a_m, a_s, c = p.decay()
        gen, targets, d = state.gen, state.targets, p.delay_steps
        v, g, last_spike, ring = state.v, state.g, state.last_spike, state.ring
        ref_steps, val, ek_val = state.ref_steps, state.val, state.ek_val
        blocked, th, bg = state.blocked, state.th, state.bg
        rates = np.asarray(poisson_rate_hz, dtype=np.float64)
        if rates.ndim == 0:
            p_steps = None
            p_event = float(rates) * dt / 1000.0
            check = np.array([p_event])
        else:
            if rates.shape != (n_steps, len(targets)):
                raise ValueError(
                    f"poisson_rate_hz array must have shape (n_steps, n_targets) = "
                    f"{(n_steps, len(targets))}, got {rates.shape}"
                )
            p_steps = torch.as_tensor(rates * dt / 1000.0, dtype=self.dtype)
            p_event = 1.0
            check = rates * dt / 1000.0
        if check.min(initial=0.0) < 0.0 or check.max(initial=0.0) > 1.0:
            raise ValueError("rate × dt must be in [0, 1]")
        rec = None
        if state.rec_idx is not None:
            rec = torch.empty((n_steps, b, len(state.rec_idx)), dtype=self.dtype)
        bg_rec = None
        if state.bg_rec_cols is not None:
            bg_rec = torch.empty((n_steps, b, len(state.bg_rec_cols)), dtype=self.dtype)

        out_trial, out_neuron, out_step = [], [], []
        for k in range(n_steps):
            step = state.step + k
            # 1. exact update of non-refractory neurons
            free = (step - last_spike) >= ref_steps
            v_new = p.v_0 + (v - p.v_0) * a_m + g * c
            if bg is not None:
                # background current: held constant over the step, enters like g, then evolves
                # (also for refractory neurons, whose v is clamped below)
                v_new[:, bg["idx"]] += bg["i"] * (1 - a_m)
                bg["i"] = (
                    bg["mu"]
                    + (bg["i"] - bg["mu"]) * bg["a_i"]
                    + bg["s_i"] * torch.randn(bg["i"].shape, generator=gen, dtype=self.dtype)
                )
                if bg_rec is not None:
                    bg_rec[k] = bg["i"][:, state.bg_rec_cols]
            if self.gap is not None:
                coupling = torch.sparse.mm(self.gap, v.T).T - v * self.gap_rowsum
                v_new = v_new + dt * coupling / p.tau_m
            g_new = g * a_s
            v = torch.where(free, v_new, v)
            g = torch.where(free, g_new, g)

            # 2. threshold. Neurons that spike become refractory now (Brian2 sets
            #    not_refractory = False in the thresholder).
            spiking = (v > th) & free & ~blocked
            writable = (free & ~spiking).to(self.dtype)
            g_writable = writable if state.drop_refractory_input else 1.0

            # 3. deliver input scheduled for this step, then clear the slot. Input to a
            #    refractory neuron is dropped: Brian2 makes every write to an
            #    "(unless refractory)" variable conditional on not_refractory.
            slot = step % d
            g += ring[slot].view(b, n) * g_writable
            ring[slot].zero_()

            # 4. Poisson kicks to v (also dropped while the target is refractory)
            if len(targets) and p_event > 0:
                p_now = p_event if p_steps is None else p_steps[k]
                hits = torch.rand((b, len(targets)), generator=gen, dtype=self.dtype) < p_now
                v[:, targets] += hits.to(self.dtype) * p.poisson_weight * writable[:, targets]

            # 5. reset, record, and schedule outgoing input for step + d (same slot)
            idx = spiking.nonzero(as_tuple=False)
            if len(idx) and self.ek is not None:
                # electrical spike transmission: partner's v jumps now (dropped if refractory)
                kick = torch.zeros(b * n, dtype=self.dtype)
                self._propagate(kick, idx[:, 0], idx[:, 1], ek_val, csr=self.ek)
                v += kick.view(b, n) * writable
            if len(idx):
                tr, ne = idx[:, 0], idx[:, 1]
                v[tr, ne] = p.v_rst
                g[tr, ne] = 0.0
                last_spike[tr, ne] = step
                out_trial.append(tr)
                out_neuron.append(ne)
                out_step.append(torch.full_like(ne, step))
                self._propagate(ring[slot], tr, ne, val)
            if rec is not None:
                rec[k] = v[:, state.rec_idx]
        state.v, state.g, state.step = v, g, state.step + n_steps

        def cat(xs):
            return torch.cat(xs).numpy() if xs else np.empty(0, np.int64)

        result = SimResult(
            trial=cat(out_trial),
            neuron=cat(out_neuron),
            step=cat(out_step),
            n_trials=b,
            n_neurons=n,
            dt=dt,
            n_steps=n_steps,
            bg_trace=None if bg_rec is None else bg_rec.numpy(),
        )
        return result, rec

    def _propagate(
        self, buf: torch.Tensor, tr: torch.Tensor, ne: torch.Tensor, val, csr=None
    ) -> None:
        """Add the outgoing weights of spiking (trial, neuron) pairs into buf (b*n,)."""
        crow, col = (self.crow, self.col) if csr is None else (csr[0], csr[1])
        starts = crow[ne]
        counts = crow[ne + 1] - starts
        total = int(counts.sum())
        if total == 0:
            return
        offsets = torch.arange(total) - torch.repeat_interleave(
            torch.cumsum(counts, 0) - counts, counts
        )
        pos = torch.repeat_interleave(starts, counts) + offsets
        dest = torch.repeat_interleave(tr, counts) * self.n + col[pos]
        buf.index_add_(0, dest, val[pos])
