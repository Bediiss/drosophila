# ADR 0003: The PyTorch LIF simulator copies Shiu et al. 2024 exactly

Date: 2026-12-10. Status: accepted (M1 plan approved by the owner on 2026-12-10).

## Context

M1 must first reproduce a published connectome model, then run our own simulator on the M0
subgraph. If our simulator implements the same model as Shiu et al. 2024 (their `model.py`,
pinned at commit `91bdd1e7dcf193f3e7ca5a8933497fcef63b7960`), the two can be compared on the
same network. Any difference then shows up as a bug in our code, not as a modelling choice.

## What Shiu's model does (read from their `model.py` and Brian2 2.9.0 on 2026-12-10)

| Item | Value / behaviour |
|---|---|
| Equations | `dv/dt = (v_0 − v + g) / t_mbr`, `dg/dt = −g / tau`, both **frozen while refractory** (`unless refractory`) |
| Integration | `method='linear'`: exact solution of the linear system over each step |
| Constants | v_0 = v_rst = −52 mV, v_th = −45 mV, t_mbr = 20 ms, tau = 5 ms, t_rfc = 2.2 ms, t_dly = 1.8 ms, w_syn = 0.275 mV |
| Timestep | Brian2 `defaultclock.dt` = 0.1 ms (printed by Brian2) |
| Spike | `v > v_th` and not refractory |
| Reset | `v = v_rst`, `g = 0` |
| Synapse | on a presynaptic spike, after 1.8 ms: `g += w`, with w = signed synapse count × w_syn. **Dropped if the target is refractory** (see below). |
| Poisson stimulation | `PoissonInput(N=1, rate=r_poi)` adds w_syn × f_poi = 0.275 × 250 = **68.75 mV directly to v**. Stimulated neurons have **refractory period 0**. |
| Silencing | outgoing synapse weights set to 0. The silenced neuron still spikes. |
| Order within a step | state update → threshold → synaptic delivery → Poisson input → reset (Brian2 `scheduling_summary()`) |
| **Writes during refractoriness** | Brian2 gives every `(unless refractory)` variable a *conditional write* on `not_refractory` (`NeuronGroup`, `var.set_conditional_write`), and the thresholder sets `not_refractory = False` for neurons spiking this step. So **any write to v or g of a refractory neuron is discarded**: synaptic `g += w`, Poisson kicks, and input arriving in the spike step itself. Only the reset bypasses it. |
| Trials | 30 trials of 1,000 ms each |

## Decisions

1. **Same model, same step order.** Exact update per step:
   `g ← g·a_s`, `v ← v_0 + (v − v_0)·a_m + g·c`, with `a_m = e^(−dt/τ_m)`,
   `a_s = e^(−dt/τ_s)` and `c = τ_s/(τ_s − τ_m)·(a_s − a_m)` (using g before its own decay).
   Refractory neurons skip the update.
2. **Input to refractory neurons is dropped, not stored** (as Brian2 does). This was found
   during M1 validation: the first PyTorch run stored such input and was 17–28% too active.
   A deterministic test with a kick on every step localized it. Brian2 2.9.0 and our
   simulator now produce identical spike trains on that test (4,107 spikes).
3. **Refractory timing in whole steps:** a neuron that spiked at step n may spike again from
   step n + round(t_rfc/dt). This follows Brian2's step-based comparison. The effect of any
   off-by-one difference is far below trial-to-trial noise.
4. **Delay as a ring buffer** of round(t_dly/dt) = 18 steps.
5. **Event-driven propagation:** only the rows of the weight matrix (CSR, by presynaptic
   neuron) that belong to neurons spiking this step are read. This costs O(synapses of the
   neurons that spiked), not O(all synapses), per step.
6. **Trials run as a batch dimension** (state `[trials, neurons]`) in one process.
7. **float64, CPU.** CUDA only after a benchmark justifies it (CLAUDE.md §7).
8. **Determinism:** all randomness (Poisson input) comes from one seeded `torch.Generator`.
   The same seed and inputs give identical spikes.
9. **Electrical synapses (owner condition, M1):** optional, **off by default**, uncalibrated
   until M2. They add `Σ_j k_ij (v_j − v_i) / τ_m` to dv/dt (dimensionless coupling k),
   applied as an explicit Euler step after the exact update, with the coupling treated as
   symmetric. Rectification (Phelan et al. 2008) is not modelled. Edges come only from
   `source: literature` rows, which carry citations.
10. **Matching Brian2 is statistical, not spike for spike.** The random number generators
   differ. Acceptance (M1 plan): MN9 mean rate within ±10% of Brian2, and Pearson r > 0.95 on
   per-neuron rates of neurons active in either simulation.

## Consequences

- Our simulator inherits Shiu's simplifications: one neuron type, no adaptation,
  instantaneous Poisson "kicks" that fire the stimulated neuron, and input lost during
  refractoriness. The last one is a Brian2 implementation detail, not a stated modelling
  choice in the paper. We keep it so we can reproduce their results, and record it in
  `docs/assumptions.md`. Revisit it for the escape model in M2.
- Brian2 runs here with the `numpy` code-generation target. Cython needs the Microsoft C++
  Build Tools, which are not installed. This changes speed only, not results.
