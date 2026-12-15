"""Sandbox brain check: numba RealtimeBrain vs the frozen torch LIFNetwork (read-only).

1. Exact parity with deterministic drive: LC4/LPLC2 Poisson inputs switched between 0 and
   p = 1 per step (no randomness), GF noise off, the real circuit (weights, GF threshold,
   electrical kicks, delays). Spike trains and GF voltage must match.
2. Encoder parity: numba encoder_step vs CausalLoomEncoder.step on looms and pop-in sequences.
3. Statistics with noise: P(GF) at r/v 14 and 40 (causal encoder, GF noise) vs the 300-trial
   causal-encoder reference (data/runs/m4/causal_e1/summary.json).
4. Speed: real-time factor of RealtimeBrain.tick (1 ms ticks) on a loom.

Usage: uv run --group world python scripts/world_brain_check.py [--trials 300]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from drosophila.connectome.cache import REPO_ROOT


def parity_lif(b, n_steps=3000, seed=3):
    from drosophila.world.brain_rt import RealtimeBrain, lif_steps

    net = b.circuit.built.net
    rb = RealtimeBrain(b, seed=0, gf_noise=False)
    rng = np.random.default_rng(seed)
    targets = rb.targets
    # piecewise on/off drive (p = 1 when on): different on-fractions over time and per population
    on4 = (rng.random(n_steps) < np.linspace(0.0, 0.6, n_steps)).astype(float) * 1e4
    on2 = (rng.random(n_steps) < np.linspace(0.4, 0.0, n_steps)).astype(float) * 1e4
    rates = np.concatenate(
        [np.repeat(on4[:, None], rb.n4, 1), np.repeat(on2[:, None], len(targets) - rb.n4, 1)],
        axis=1,
    )
    res, rec = net.run(
        n_steps,
        seed=0,
        poisson_targets=list(targets),
        poisson_rate_hz=rates,
        record_v=list(rb.gf),
        v_th_mv=b.v_th_mv,
    )
    torch_sp = np.stack([res.neuron, res.step], axis=1)
    torch_sp = torch_sp[np.lexsort((torch_sp[:, 0], torch_sp[:, 1]))]
    rec_v = np.empty((n_steps, len(rb.gf)))
    out_n, out_s = np.zeros(200000, np.int64), np.zeros(200000, np.int64)
    k = lif_steps(
        n_steps,
        0,
        rb.v,
        rb.g,
        rb.last_spike,
        rb.ring,
        rb.ref_steps,
        rb.th,
        rb.blocked,
        rb.crow,
        rb.col,
        rb.val,
        rb.ek_crow,
        rb.ek_col,
        rb.ek_val,
        targets,
        rb.n4,
        on4,
        on2,
        0,
        0.5,
        rb.bg_idx,
        rb.bg_mu,
        rb.bg_a,
        rb.bg_s,
        rb.bg_i,
        rb.lifp,
        rb.gf,
        rec_v,
        out_n,
        out_s,
    )
    nb_sp = np.stack([out_n[:k], out_s[:k]], axis=1)
    nb_sp = nb_sp[np.lexsort((nb_sp[:, 0], nb_sp[:, 1]))]
    same = torch_sp.shape == nb_sp.shape and np.array_equal(torch_sp, nb_sp)
    dv = float(np.abs(rec.numpy()[:, 0, :] - rec_v).max())
    gf_spikes = int(np.isin(nb_sp[:, 0], rb.gf).sum())
    return {
        "spikes_torch": len(torch_sp),
        "spikes_numba": len(nb_sp),
        "identical": bool(same),
        "gf_spikes": gf_spikes,
        "max_abs_dv_gf_mv": dv,
    }


def parity_encoder(b):
    from drosophila.body.closed_loop import causal_encoder
    from drosophila.sim.stimulus import Loom
    from drosophila.world.brain_rt import RealtimeBrain, encoder_step

    rb = RealtimeBrain(b, seed=0)
    worst = 0.0
    seqs = []
    for rv in (8.0, 40.0):
        lm = Loom(rv_ms=rv, onset_ms=50.0)
        seqs.append(lm.theta(np.arange(0, 50 + lm.expansion_ms + 100, 0.1)))
    pop = np.zeros(3000)  # occluded / visible / occluded / visible again (pop-in)
    pop[500:1200] = np.linspace(20, 40, 700)
    pop[1500:2500] = np.linspace(35, 70, 1000)
    seqs.append(pop)
    for th in seqs:
        enc = causal_encoder(b)
        ref = np.array([enc.step(x) for x in th])
        es, qv, qs = np.zeros(6), np.zeros(rb.k_v), np.zeros(rb.k_s)
        got = np.array([encoder_step(es, qv, qs, x, rb.encp) for x in th])
        worst = max(worst, float(np.abs(ref - got).max()))
    # pop-in: the first visible step after occlusion has dtheta/dt = 0, so no LC4 burst
    enc = causal_encoder(b)
    r = np.array([enc.step(x) for x in pop])
    lag = rb.k_v
    burst = float(r[1500 + lag, 0])
    return {
        "max_abs_rate_diff_hz": worst,
        "lc4_at_popin_step_hz": burst,
        "lc4_peak_hz": float(r[:, 0].max()),
    }


def p_gf(b, rv, trials):
    from drosophila.sim.stimulus import Loom
    from drosophila.world.brain_rt import RealtimeBrain

    lm = Loom(rv_ms=rv, start_deg=10, stop_deg=90, onset_ms=400.0)
    th = lm.theta(np.arange(0, 400 + lm.expansion_ms + 300, 0.1))
    rb = RealtimeBrain(b, seed=1)
    hits = 0
    for k in range(trials):
        rb.reset(1000 + k)
        res = rb.tick(th)
        sp = res.spikes
        hits += bool(
            np.isin(sp[:, 0], rb.gf).any() and (sp[np.isin(sp[:, 0], rb.gf), 1] >= 4000).any()
        )
    return hits / trials


def speed(b, seconds=5.0):
    from drosophila.sim.stimulus import Loom
    from drosophila.world.brain_rt import RealtimeBrain

    rb = RealtimeBrain(b, seed=2)
    lm = Loom(rv_ms=40.0, onset_ms=200.0)
    th = lm.theta(np.arange(0, seconds * 1000, 0.1))
    rb.tick(th[:10])  # compile
    rb.reset(2)
    t0 = time.perf_counter()
    for k in range(0, len(th), 10):  # 1 ms ticks, as the world server
        rb.tick(th[k : k + 10])
    wall = time.perf_counter() - t0
    return {"sim_s": seconds, "wall_s": wall, "realtime_factor": seconds / wall}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=300)
    a = ap.parse_args()
    from drosophila.experiments.baseline import load_baseline

    b = load_baseline()
    out = {"lif_parity": parity_lif(b), "encoder_parity": parity_encoder(b), "speed": speed(b)}
    ref = json.loads((REPO_ROOT / "data/runs/m4/causal_e1/summary.json").read_text())
    from drosophila.experiments.metrics import binomial_ci95

    stats = {}
    for rv in (14, 40):
        p = p_gf(b, float(rv), a.trials)
        r = ref[str(rv)]
        stats[rv] = {
            "p_gf_numba": p,
            "ci95_numba": binomial_ci95(p, a.trials),
            "p_gf_torch_causal_300": r["p_gf_causal"],
            "ci95_torch": r["ci"],
        }
    out["p_gf"] = stats
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
