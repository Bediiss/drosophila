import math

import numpy as np
import pytest
import torch

from drosophila.sim.lif import Background, LIFNetwork, LIFParams

P = LIFParams()


def csr(n, edges):
    """edges: list of (pre, post, weight_mV)."""
    if not edges:
        return torch.sparse_coo_tensor(
            torch.empty((2, 0), dtype=torch.int64), torch.empty(0, dtype=torch.float64), (n, n)
        ).to_sparse_csr()
    pre, post, w = zip(*edges, strict=True)
    idx = torch.tensor([pre, post], dtype=torch.int64)
    vals = torch.tensor(w, dtype=torch.float64)
    return torch.sparse_coo_tensor(idx, vals, (n, n)).to_sparse_csr()


def test_params_match_shiu_defaults():
    assert (P.v_0, P.v_rst, P.v_th) == (-52.0, -52.0, -45.0)
    assert (P.tau_m, P.tau_syn, P.t_ref, P.t_delay, P.w_syn) == (20.0, 5.0, 2.2, 1.8, 0.275)
    assert P.delay_steps == 18 and P.ref_steps == 22
    assert P.poisson_weight == pytest.approx(68.75)


def test_single_psp_matches_analytic_solution_and_delay():
    """Neuron 0 spikes at step 0; neuron 1 receives w after exactly 18 steps, then follows
    u(t) = w * tau_s/(tau_s - tau_m) * (exp(-t/tau_s) - exp(-t/tau_m))."""
    w = 2.0
    net = LIFNetwork(csr(2, [(0, 1, w)]))
    v0 = torch.tensor([[-40.0, P.v_0]], dtype=torch.float64)
    res, rec = net.run(120, v_init=v0, record_v=[1])
    assert list(res.step[res.neuron == 0]) == [0]
    u = rec[:, 0, 0].numpy() - P.v_0
    assert np.all(u[: P.delay_steps + 1] == 0.0)  # nothing before (and at) the delivery step
    k = np.arange(1, 120 - P.delay_steps)
    t = k * P.dt
    amp = w * P.tau_syn / (P.tau_syn - P.tau_m)
    expected = amp * (np.exp(-t / P.tau_syn) - np.exp(-t / P.tau_m))
    np.testing.assert_allclose(u[P.delay_steps + k], expected, rtol=1e-12, atol=1e-12)
    assert u.max() > 0 and not (res.neuron == 1).any()  # subthreshold


def test_inhibitory_input_hyperpolarizes():
    # Peak of a w = -3 mV PSP: w * tau_s/(tau_s - tau_m) * max(e^-t/5 - e^-t/20) = -0.47 mV.
    net = LIFNetwork(csr(2, [(0, 1, -3.0)]))
    _, rec = net.run(120, v_init=torch.tensor([[-40.0, P.v_0]], dtype=torch.float64), record_v=[1])
    assert rec[:, 0, 0].min() == pytest.approx(P.v_0 - 0.4725, abs=2e-3)
    assert rec[:, 0, 0].max() <= P.v_0


def _driven_pair(silenced=None, seed=0, n_steps=400):
    # Neuron 0: Poisson every step (rate*dt = 1). Neuron 1: strongly driven by 0.
    net = LIFNetwork(csr(2, [(0, 1, 100.0)]))
    return net.run(
        n_steps,
        seed=seed,
        poisson_targets=[0],
        poisson_rate_hz=10_000.0,
        silenced=silenced,
        record_v=[1],
    )


def test_reset_and_refractory_period():
    res, rec = _driven_pair()
    s1 = res.step[res.neuron == 1]
    assert len(s1) > 5
    # Input keeps arriving (and accumulating in g) during refractoriness, but the spike reset
    # cleared g, so the neuron needs one more step after the refractory period ends.
    isi = set(np.diff(s1))
    assert len(isi) == 1 and min(isi) >= P.ref_steps
    v1 = rec[:, 0, 0].numpy()
    for s in s1[:-1]:
        assert np.all(v1[s : s + P.ref_steps] == P.v_rst)  # frozen at reset while refractory


def test_poisson_target_kick_and_no_refractory():
    res, _ = _driven_pair()
    s0 = res.step[res.neuron == 0]
    # Kick every step, refractory 0: spike, reset, kicked again, spike next step...
    assert set(np.diff(s0)) == {2}


def test_silencing_removes_output_but_neuron_still_spikes():
    res, rec = _driven_pair(silenced=[0])
    assert (res.neuron == 0).any()
    assert not (res.neuron == 1).any()
    assert rec[:, 0, 0].max() == P.v_0


def test_poisson_rate_matches_request():
    net = LIFNetwork(csr(1, []))
    res, _ = net.run(10_000, n_trials=50, seed=1, poisson_targets=[0], poisson_rate_hz=100.0)
    assert res.rates_hz()[0] == pytest.approx(100.0, rel=0.06)


def test_same_seed_same_spikes_and_trials_differ():
    net = LIFNetwork(csr(3, [(0, 1, 5.0), (1, 2, 5.0)]))
    kw = dict(n_trials=4, poisson_targets=[0], poisson_rate_hz=300.0)
    a, _ = net.run(2_000, seed=7, **kw)
    b, _ = net.run(2_000, seed=7, **kw)
    c, _ = net.run(2_000, seed=8, **kw)
    for x, y in [(a.trial, b.trial), (a.neuron, b.neuron), (a.step, b.step)]:
        np.testing.assert_array_equal(x, y)
    assert not np.array_equal(a.step, c.step)
    per_trial = [set(a.step[(a.trial == t) & (a.neuron == 0)]) for t in range(4)]
    assert len({frozenset(s) for s in per_trial}) == 4  # trials are independent draws


def test_gap_junction_couples_voltages_and_is_off_by_default():
    v_init = torch.tensor([[-52.0, -46.0]], dtype=torch.float64)
    n_steps = 200
    plain = LIFNetwork(csr(2, []))
    _, rec0 = plain.run(n_steps, v_init=v_init, record_v=[0, 1])
    zero_gap = LIFNetwork(csr(2, []), gap=csr(2, []).to_sparse_coo())
    _, rec_zero = zero_gap.run(n_steps, v_init=v_init, record_v=[0, 1])
    torch.testing.assert_close(rec0, rec_zero)  # an empty gap matrix changes nothing

    k = 0.5
    coupled = LIFNetwork(csr(2, []), gap=csr(2, [(0, 1, k), (1, 0, k)]).to_sparse_coo())
    _, rec1 = coupled.run(n_steps, v_init=v_init, record_v=[0, 1])
    diff0 = (rec0[:, 0, 1] - rec0[:, 0, 0]).numpy()
    diff1 = (rec1[:, 0, 1] - rec1[:, 0, 0]).numpy()
    t = (np.arange(n_steps) + 1) * P.dt
    # Without coupling the difference decays with tau_m; with it, with tau_m / (1 + 2k).
    np.testing.assert_allclose(diff0, 6.0 * np.exp(-t / P.tau_m), rtol=1e-9)
    np.testing.assert_allclose(diff1, 6.0 * np.exp(-(1 + 2 * k) * t / P.tau_m), rtol=1e-2)
    assert abs(diff1[-1]) < abs(diff0[-1])


def test_rejects_bad_inputs():
    with pytest.raises(ValueError):
        LIFNetwork(csr(2, []).to_sparse_coo())
    net = LIFNetwork(csr(1, []))
    with pytest.raises(ValueError):
        net.run(10, poisson_targets=[0], poisson_rate_hz=20_000.0)


def test_decay_constants():
    a_m, a_s, c = P.decay()
    assert a_m == pytest.approx(math.exp(-0.1 / 20))
    assert a_s == pytest.approx(math.exp(-0.1 / 5))
    assert c > 0


def test_input_to_refractory_neuron_is_dropped():
    """Mirrors Brian2's conditional write on "(unless refractory)" variables: neurons 0 and 3
    spike at step 0; 0 drives 1 hard (1 spikes at step 36); 3 drives 2 (2 spikes at step 36);
    2's 3 mV input reaches 1 at step 54, while 1 is refractory, and must be lost."""
    w = csr(4, [(0, 1, 100.0), (3, 2, 100.0), (2, 1, 3.0)])
    v0 = torch.tensor([[-40.0, P.v_0, P.v_0, -40.0]], dtype=torch.float64)
    net = LIFNetwork(w)
    res, _ = net.run(80, v_init=v0)
    spikes = sorted(zip(res.step.tolist(), res.neuron.tolist(), strict=True))
    assert spikes == [(0, 0), (0, 3), (36, 1), (36, 2)]  # same as Brian2 2.9.0

    # g of neuron 1 is not recorded directly; check via v: after the refractory period
    # (step 58) v must stay at rest, because the 3 mV input was dropped.
    _, rec = net.run(120, v_init=v0, record_v=[1])
    assert torch.all(rec[58:, 0, 0] == P.v_rst)

    # Control: without the 0 -> 1 drive, neuron 1 is not refractory and does get the input.
    w2 = csr(4, [(0, 1, 1.0), (3, 2, 100.0), (2, 1, 3.0)])
    _, rec2 = LIFNetwork(w2).run(120, v_init=v0, record_v=[1])
    assert rec2[60:, 0, 0].max() > P.v_0 + 0.1


def test_electrical_kick_fires_partner_next_step_and_is_directed():
    kick = csr(3, [(0, 1, 10.0)])  # 0 -> 1 only
    net = LIFNetwork(csr(3, []), electrical_kick=kick)
    v0 = torch.tensor([[-40.0, P.v_0, P.v_0]], dtype=torch.float64)
    res, _ = net.run(50, v_init=v0)
    assert sorted(zip(res.step.tolist(), res.neuron.tolist(), strict=True)) == [(0, 0), (1, 1)]
    # reverse direction: neuron 1 spiking does not kick neuron 0
    net_rev = LIFNetwork(csr(3, []), electrical_kick=csr(3, [(1, 0, 10.0)]))
    res2, _ = net_rev.run(50, v_init=v0)
    assert list(res2.neuron) == [0]


def test_electrical_kick_dropped_while_partner_refractory():
    # neuron 1 spikes at step 0 (refractory until 22); neuron 0 spikes at step 5 via its g,
    # its kick to neuron 1 arrives during refractoriness and is lost.
    net = LIFNetwork(csr(2, []), electrical_kick=csr(2, [(0, 1, 30.0)]))
    v0 = torch.tensor([[-46.0, -40.0]], dtype=torch.float64)
    g0 = torch.tensor([[40.0, 0.0]], dtype=torch.float64)
    res, _ = net.run(60, v_init=v0, g_init=g0)
    s0 = res.step[res.neuron == 0]
    s1 = res.step[res.neuron == 1]
    assert len(s0) == 1 and 0 < s0[0] < P.ref_steps  # spikes while 1 is refractory
    assert list(s1) == [0]  # the kick did not make 1 fire again


def test_keeping_refractory_input_is_optional():
    """With drop_refractory_input=False, input arriving during refractoriness is stored in g."""
    w = csr(4, [(0, 1, 100.0), (3, 2, 100.0), (2, 1, 3.0)])
    v0 = torch.tensor([[-40.0, P.v_0, P.v_0, -40.0]], dtype=torch.float64)
    net = LIFNetwork(w)
    _, dropped = net.run(120, v_init=v0, record_v=[1])
    _, kept = net.run(120, v_init=v0, record_v=[1], drop_refractory_input=False)
    assert torch.all(dropped[58:, 0, 0] == P.v_rst)
    assert (
        kept[60:, 0, 0].max() > P.v_0 + 0.05
    )  # the stored 3 mV now depolarizes after refractoriness


def test_silencing_also_blocks_electrical_transmission():
    net = LIFNetwork(csr(2, []), electrical_kick=csr(2, [(0, 1, 10.0)]))
    v0 = torch.tensor([[-40.0, P.v_0]], dtype=torch.float64)
    res, _ = net.run(50, v_init=v0, silenced=[0])
    assert list(res.neuron) == [0]  # neuron 0 spikes, but its kick is gone


def test_with_w_syn_keeps_poisson_kick():
    q = P.with_w_syn(0.55)
    assert q.w_syn == 0.55
    assert q.poisson_weight == pytest.approx(P.poisson_weight)
    assert q.tau_m == P.tau_m and P.w_syn == 0.275  # original untouched


def test_background_gives_requested_voltage_mean_and_sd():
    """Free membranes (spikes blocked) driven by the OU current settle at mean mu_V and SD
    sigma_V above rest (ADR 0006)."""
    net = LIFNetwork(csr(3, []), P)
    bg = Background(targets=(0, 1), mu_v_mv=3.0, sigma_v_mv=1.5)
    _, rec = net.run(
        20000, n_trials=20, seed=3, no_spike=[0, 1, 2], record_v=[0, 1, 2], background=bg
    )
    dv = rec.numpy()[2000:] - P.v_0  # after 200 ms
    assert dv[..., :2].mean() == pytest.approx(3.0, rel=0.05)
    assert dv[..., :2].std() == pytest.approx(1.5, rel=0.05)
    assert np.all(dv[..., 2] == 0.0)  # neuron without background stays at rest


def test_background_mu_scale_per_target():
    net = LIFNetwork(csr(2, []), P)
    bg = Background(targets=(0, 1), mu_v_mv=4.0, sigma_v_mv=0.5, mu_scale=(1.0, 0.5))
    _, rec = net.run(10000, n_trials=10, seed=1, no_spike=[0, 1], record_v=[0, 1], background=bg)
    m = (rec.numpy()[2000:] - P.v_0).mean(axis=(0, 1))
    assert m[0] == pytest.approx(4.0, rel=0.05) and m[1] == pytest.approx(2.0, rel=0.05)


def test_background_is_seeded_and_off_without_targets():
    net = LIFNetwork(csr(2, [(0, 1, 2.0)]), P)
    bg = Background(targets=(0,), mu_v_mv=6.0, sigma_v_mv=2.0)
    r1, _ = net.run(5000, n_trials=3, seed=7, background=bg)
    r2, _ = net.run(5000, n_trials=3, seed=7, background=bg)
    assert len(r1.step) > 0
    assert np.array_equal(r1.step, r2.step) and np.array_equal(r1.neuron, r2.neuron)
    off, rec_off = net.run(500, seed=7, record_v=[0, 1])
    empty, rec_empty = net.run(
        500, seed=7, record_v=[0, 1], background=Background((), mu_v_mv=6.0, sigma_v_mv=2.0)
    )
    assert torch.equal(rec_off, rec_empty)


def test_background_keeps_evolving_while_refractory():
    """v is clamped during the refractory period, but I_bg is not frozen (no artificial
    post-refractory rebound)."""
    p = LIFParams(t_ref=20.0)
    net = LIFNetwork(csr(1, []), p)
    bg = Background(targets=(0,), mu_v_mv=10.0, sigma_v_mv=2.0)
    res, rec = net.run(20000, n_trials=1, seed=2, record_v=[0], background=bg, record_bg=True)
    spikes = res.step[res.neuron == 0]
    assert len(spikes) > 5
    trace = res.bg_trace[:, 0, 0]
    s = int(spikes[1])
    during = trace[s + 1 : s + p.ref_steps]
    assert during.std() > 0.05  # changes during the refractory period
    assert np.all(rec.numpy()[s + 1 : s + p.ref_steps, 0, 0] == p.v_rst)  # v clamped


def test_background_rejects_mismatched_tau_m():
    net = LIFNetwork(csr(1, []), P)
    with pytest.raises(ValueError, match="tau_m"):
        net.run(10, background=Background((0,), 1.0, 1.0, tau_m_ms=10.0))


def test_per_neuron_threshold_applies_only_to_that_neuron():
    """ADR 0007: neuron 0 gets threshold rest + 4 mV, neuron 1 keeps the default (rest + 7)."""
    net = LIFNetwork(csr(2, []), P)
    v0 = torch.tensor([[P.v_0 + 5.0, P.v_0 + 5.0]], dtype=torch.float64)
    res, _ = net.run(3, v_init=v0, v_th_mv={0: P.v_0 + 4.0})
    assert list(res.neuron) == [0]  # 5 mV above rest crosses 4 but not 7


def test_several_backgrounds_apply_to_their_own_targets():
    net = LIFNetwork(csr(3, []), P)
    bgs = [Background((0,), 3.0, 0.5), Background((1,), 0.0, 1.0)]
    _, rec = net.run(
        20000, n_trials=20, seed=4, no_spike=[0, 1, 2], record_v=[0, 1, 2], background=bgs
    )
    dv = rec.numpy()[2000:] - P.v_0
    assert dv[..., 0].mean() == pytest.approx(3.0, rel=0.05)
    assert dv[..., 0].std() == pytest.approx(0.5, rel=0.05)
    assert abs(dv[..., 1].mean()) < 0.05 and dv[..., 1].std() == pytest.approx(1.0, rel=0.05)
    assert np.all(dv[..., 2] == 0.0)


def test_overlapping_backgrounds_rejected():
    net = LIFNetwork(csr(2, []), P)
    with pytest.raises(ValueError, match="overlap"):
        net.run(10, background=[Background((0,), 1.0, 1.0), Background((0, 1), 1.0, 1.0)])


def test_single_background_in_a_list_matches_plain_background():
    net = LIFNetwork(csr(2, [(0, 1, 2.0)]), P)
    bg = Background((0,), 6.0, 2.0)
    r1, _ = net.run(3000, n_trials=2, seed=9, background=bg)
    r2, _ = net.run(3000, n_trials=2, seed=9, background=[bg])
    assert np.array_equal(r1.step, r2.step) and np.array_equal(r1.neuron, r2.neuron)


def test_per_neuron_threshold_with_synaptic_output():
    """Regression: a neuron with its own threshold still transmits to its targets
    (a 60 mV weight gives a PSP of about 9 mV, above the 7 mV gap)."""
    net = LIFNetwork(csr(2, [(0, 1, 60.0)]), P)
    v0 = torch.tensor([[P.v_0 + 5.0, P.v_0]], dtype=torch.float64)
    res, _ = net.run(200, v_init=v0, v_th_mv={0: P.v_0 + 4.0})
    assert 0 in res.neuron and 1 in res.neuron  # 0 fires at its lower threshold, drives 1


def _chunked(net, n_steps, chunks, rates, **kw):
    """Run via start/advance in the given chunk sizes; concatenate spikes and recordings."""
    state = net.start(**kw)
    spikes, recs, done = [], [], 0
    for size in chunks:
        r = rates[done : done + size] if np.ndim(rates) else rates
        res, rec = net.advance(state, size, r)
        spikes.append(np.stack([res.trial, res.neuron, res.step], axis=1))
        if rec is not None:
            recs.append(rec)
        done += size
    assert done == n_steps
    return np.concatenate(spikes), (torch.cat(recs) if recs else None)


def test_chunked_advance_matches_run_bit_for_bit():
    """M4 step 3: resumable stepping is exactly run(), however the steps are chunked."""
    rng = np.random.default_rng(0)
    n = 30
    edges = [
        (int(a), int(b), float(w))
        for a, b, w in zip(
            rng.integers(0, n, 120), rng.integers(0, n, 120), rng.normal(2.0, 4.0, 120), strict=True
        )
    ]
    net = LIFNetwork(csr(n, edges), P)
    n_steps = 3000
    targets = [0, 1, 2, 3]
    rates = np.abs(np.sin(np.linspace(0, 6, n_steps)))[:, None] * np.array([200, 300, 400, 500])
    kw = dict(
        n_trials=4,
        seed=11,
        poisson_targets=targets,
        silenced=[5],
        no_spike=[6],
        record_v=[7, 8, 9],
        v_th_mv={8: P.v_0 + 4.0},
        background=[Background((10, 11, 12), 3.0, 2.0), Background((8,), 0.0, 0.9)],
    )
    res, rec = net.run(n_steps, poisson_rate_hz=rates, **kw)
    whole = np.stack([res.trial, res.neuron, res.step], axis=1)
    assert len(whole) > 100
    for chunks in ([n_steps], [1, 7, 333, n_steps - 341], [10] * 300):
        sp, rc = _chunked(net, n_steps, chunks, rates, **kw)
        assert np.array_equal(sp, whole)
        assert torch.equal(rc, rec)
