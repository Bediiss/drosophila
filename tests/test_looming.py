import math

import numpy as np
import pytest
import torch
from scipy.signal import find_peaks

from drosophila.sim import encoder as enc
from drosophila.sim.lif import LIFNetwork
from drosophila.sim.network import csr_from_edges
from drosophila.sim.stimulus import Loom, delay

DT = 0.1


def test_loom_geometry():
    loom = Loom(rv_ms=40, start_deg=10, stop_deg=90, onset_ms=100)
    t = np.arange(0, 1000, DT)
    th = loom.theta(t)
    assert th[t < 100].max() == 0.0
    assert th[np.searchsorted(t, 100)] == pytest.approx(10.0, abs=1e-6)
    end = 100 + loom.expansion_ms
    assert th[t > end + 1].min() == pytest.approx(90.0)
    seg = th[(t >= 100) & (t <= end)]
    assert np.all(np.diff(seg) > 0)
    # theta = 2 atan(rv / time-to-collision)
    tc = loom.collision_ms
    k = np.searchsorted(t, 300.0)
    assert th[k] == pytest.approx(math.degrees(2 * math.atan(40 / (tc - t[k]))))
    # expansion time from 10 to 90 deg: rv * (cot 5° - cot 45°)
    assert loom.expansion_ms == pytest.approx(40 * (1 / math.tan(math.radians(5)) - 1), rel=1e-12)


def test_theta_dot_matches_numerical_derivative():
    loom = Loom(rv_ms=20, onset_ms=50)
    t = np.arange(0, 600, 0.01)
    th, thd = loom.theta(t), loom.theta_dot(t)
    inside = (t > 50.1) & (t < 50 + loom.expansion_ms - 0.1)
    num = np.gradient(th, t)
    np.testing.assert_allclose(thd[inside], num[inside], rtol=1e-3)
    assert thd[t < 50].max() == 0 and thd[t > 50 + loom.expansion_ms + 1].max() == 0


def test_receding_loom_shrinks():
    loom = Loom(rv_ms=40, onset_ms=0, expanding=False)
    t = np.arange(0, 600, DT)
    th = loom.theta(t)
    inside = t < loom.expansion_ms - 1
    assert th[1] == pytest.approx(90.0, abs=0.5)
    assert np.all(np.diff(th[inside]) <= 1e-12)
    assert loom.theta_dot(t)[inside].max() <= 0


def test_delay_shifts_samples():
    x = np.arange(10.0)
    np.testing.assert_array_equal(delay(x, 0.3, 0.1), [0, 0, 0, 0, 1, 2, 3, 4, 5, 6])
    np.testing.assert_array_equal(delay(x, 0.0, 0.1), x)


def test_vonreyn_components_at_known_points():
    assert enc.size_exc(42.0) == pytest.approx(1.7)
    assert enc.size_exc(0.0) == 0.0
    assert enc.velocity_exc(0.48) == pytest.approx(-0.68 + 1.3)
    assert enc.lc4_inh(26.0) == pytest.approx(-0.52)
    assert enc.size_inh(66.0) == pytest.approx(-0.53 + 0.295)


def test_vonreyn_vm_rests_near_zero_and_depolarizes_during_loom():
    loom = Loom(rv_ms=40, onset_ms=200)
    t = np.arange(0, 1500, DT)
    out = enc.vonreyn2017_gf_vm(loom, t, DT)
    assert abs(out["vm"][t < 150].mean()) < 0.05  # resting baseline
    assert out["vm"].max() > 1.0  # depolarizes by over 1 mV during the loom
    assert out["vm"][-1] < 0  # inhibition wins after the loom stops at 90 deg


def test_encoder_rates_shape_delay_and_gating():
    e = enc.LoomEncoder(gain_lc4_hz=100, gain_lplc2_hz=80)
    t = np.arange(0, 1500, DT)
    r = e.rates(Loom(rv_ms=40, onset_ms=200), t, DT)
    for name, gain in [("LC4", 100), ("LPLC2", 80)]:
        assert r[name].min() >= 0 and r[name].max() <= gain + 1e-9
        assert r[name][t < 200 + 5].max() == 0  # nothing before onset + delay
    # LPLC2 drive needs expansion: none for a receding loom, none after the loom stops
    rr = e.rates(Loom(rv_ms=40, onset_ms=200, expanding=False), t, DT)
    assert rr["LPLC2"].max() == 0
    assert r["LPLC2"][t > 1400].max() == 0


def _single_target_net():
    return LIFNetwork(csr_from_edges(2, [0], [1], [100.0]))


def test_time_varying_poisson_rates():
    n_steps = 10_000
    rates = np.zeros((n_steps, 1))
    rates[n_steps // 2 :, 0] = 200.0
    res, _ = _single_target_net().run(
        n_steps, n_trials=20, seed=3, poisson_targets=[0], poisson_rate_hz=rates
    )
    s0 = res.step[res.neuron == 0]
    assert s0.min() >= n_steps // 2
    rate = len(s0) / (20 * 0.5)  # spikes per second over the active half
    assert rate == pytest.approx(200, rel=0.08)
    with pytest.raises(ValueError, match="shape"):
        _single_target_net().run(10, poisson_targets=[0], poisson_rate_hz=np.zeros((5, 1)))


def test_no_spike_blocks_threshold_but_keeps_input():
    net = _single_target_net()
    v0 = torch.tensor([[-40.0, -52.0]], dtype=torch.float64)
    res, rec = net.run(200, v_init=v0, no_spike=[1], record_v=[1])
    assert not (res.neuron == 1).any()
    assert rec[:, 0, 0].max() > -45.0  # depolarised past threshold without spiking


def _membrane(r, dt, tm, ts):
    """Euler integration of tau_s g' = -g + tau_s J and tau_m u' = -u + g."""
    g = u = 0.0
    out = np.empty_like(r)
    for i, ri in enumerate(r):
        g += dt * (-g + ri) / ts
        u += dt * (-u + g) / tm
        out[i] = u
    return out


def test_inverse_psp_filter_recovers_voltage_shape():
    """Voltage made by a positive input rate -> inverse filter -> same voltage again."""
    dt, tm, ts = 0.01, 20.0, 5.0
    t = np.arange(0, 400, dt)
    r0 = np.exp(-0.5 * ((t - 150) / 5.0) ** 2) + 0.5 * np.exp(-0.5 * ((t - 220) / 10.0) ** 2)
    y = _membrane(r0, dt, tm, ts)
    r1 = enc.inverse_psp_filter(y, dt, tm, ts, smooth_ms=0.0)
    np.testing.assert_allclose(r1, r0, atol=0.02)
    np.testing.assert_allclose(_membrane(r1, dt, tm, ts), y, atol=2e-3 * y.max())  # discretisation


def test_inverse_filter_adds_drive_mainly_to_fast_looms():
    """The point of the inverse filter: the fast loom's brief size signal gets extra drive,
    while the slow loom's long one barely changes."""
    t = np.arange(0, 1800, DT)
    plain = enc.LoomEncoder(1.0, 1.0)
    inv = enc.LoomEncoder(1.0, 1.0, inverse_filter=True)

    def boost(rv):
        loom = Loom(rv_ms=rv, onset_ms=200)
        return inv.rates(loom, t, DT)["LPLC2"].sum() / plain.rates(loom, t, DT)["LPLC2"].sum()

    assert boost(8) > 1.5
    assert boost(140) < 1.1
    assert inv.rates(Loom(rv_ms=8, onset_ms=200), t, DT)["LPLC2"].min() >= 0


def _loom_shapes(rv, dt=DT):
    """von Reyn size and velocity shapes for a loom, as the encoder builds them."""
    loom = Loom(rv_ms=rv, onset_ms=200)
    t = np.arange(0, loom.onset_ms + loom.expansion_ms + 300, dt)
    th, thd = loom.theta(t), loom.theta_dot(t)
    size = enc.size_exc(th) / 1.7 * (thd > 0)
    vel = np.clip(enc.velocity_exc(thd) - enc.velocity_exc(0.0), 0.0, None)
    vel /= enc.velocity_exc(np.inf) - enc.velocity_exc(0.0)
    stop = int(round((loom.onset_ms + loom.expansion_ms) / dt))
    return size, vel, stop


@pytest.mark.parametrize("rv", [10, 40])
def test_nnls_deconvolution_has_no_post_stop_rebound(rv):
    """The analytic inverse + clipping leaves a rebound after the loom stops (the membrane
    voltage rises again); the regularised NNLS rate does not."""
    tm, ts = 20.0, 5.0
    for y in _loom_shapes(rv)[:2]:
        stop = _loom_shapes(rv)[2]
        r = enc.nnls_psp_deconvolve(y, DT)
        assert r.min() >= 0
        u = _membrane(r, DT, tm, ts)
        assert u[stop + 20 :].max() <= u[stop] + 1e-6  # only decays after the stop
        u_old = _membrane(enc.inverse_psp_filter(y, DT, tm, ts), DT, tm, ts)
        assert u_old[stop + 20 :].max() > u_old[stop] + 0.1  # the artifact being fixed


def test_nnls_deconvolution_matches_reachable_shapes():
    """A voltage made by a smooth positive rate is matched by the NNLS rate's output."""
    dt, tm, ts = DT, 20.0, 5.0
    t = np.arange(0, 600, dt)
    r0 = np.exp(-0.5 * ((t - 200) / 15.0) ** 2) + 0.5 * np.exp(-0.5 * ((t - 320) / 25.0) ** 2)
    y = _membrane(r0, dt, tm, ts)
    r1 = enc.nnls_psp_deconvolve(y, dt)
    np.testing.assert_allclose(_membrane(r1, dt, tm, ts), y, atol=0.02 * y.max())


@pytest.mark.parametrize("rv", [10, 40, 140])
def test_nnls_rate_trace_itself_is_smooth(rv):
    """The recovered rate is a smooth trace, not a comb of 1 ms spikes: total variation close
    to a single bump's (2 x peak), no narrow (comb-like) peaks, and far less curvature than the
    unregularised solution."""

    def curvature(x):  # largest second difference relative to the peak, 1 ms bins
        return np.abs(np.diff(x, 2)).max() / x.max()

    for y in _loom_shapes(rv)[:2]:
        rb = enc.nnls_psp_deconvolve(y, DT)[::10]  # 1 ms bins
        assert np.abs(np.diff(rb)).sum() / rb.max() < 3.0
        # a comb would show as 1 ms spikes: every clear peak (> 5% prominence) must be wide
        _, props = find_peaks(rb, prominence=0.05 * rb.max(), width=0)
        assert props["widths"].min() >= 3.0  # ms at half prominence
        r0 = enc.nnls_psp_deconvolve(y, DT, smoothness=0.0)[::10]
        assert curvature(rb) < 0.5 * curvature(r0)


def test_encoder_method_names():
    assert enc.LoomEncoder(1, 1).method == "none"
    assert enc.LoomEncoder(1, 1, inverse_filter=True).method == "analytic"
    assert enc.LoomEncoder(1, 1, inverse_filter="nnls").method == "nnls"
    with pytest.raises(ValueError):
        _ = enc.LoomEncoder(1, 1, inverse_filter="bogus").method


def test_causal_encoder_delays_and_appearance():
    e = enc.CausalLoomEncoder(15.0, 10.0, DT)
    th = np.zeros(3000)
    th[1000:] = np.linspace(10, 60, 2000)
    r = e.rates_from_theta(th)
    # size drive is gated on dtheta > 0, and dtheta is 0 on the appearance step (sample 1000),
    # so it starts at sample 1001, then the delay (von Reyn size delay - 1.8 ms) applies
    assert int(np.argmax(r["LPLC2"] > 0)) == 1001 + e.k_s
    assert r["LC4"][1000 + e.k_v] == 0.0  # the appearance step itself drives nothing
    lm = Loom(rv_ms=40, onset_ms=200)  # a real loom: no onset spike either
    real = e.rates_from_theta(lm.theta(np.arange(0, 1200, DT)))
    assert real["LC4"].max() < 30


def test_causal_encoder_is_causal():
    e = enc.CausalLoomEncoder(15.0, 10.0, DT)
    lm = Loom(rv_ms=40, onset_ms=200)
    th = lm.theta(np.arange(0, 1200, DT))
    full = e.rates_from_theta(th)
    other = th.copy()
    other[6000:] = 20.0  # change the future only
    part = e.rates_from_theta(other)
    for k in ("LC4", "LPLC2"):
        assert np.array_equal(full[k][:6000], part[k][:6000])


def test_causal_encoder_visual_cap():
    """Past 90 deg the geometric angle keeps growing, but the encoder sees a stopped loom."""
    e = enc.CausalLoomEncoder(15.0, 10.0, DT)
    th = np.concatenate([np.zeros(10), np.linspace(10, 89, 3000), np.linspace(90, 179, 3000)])
    r = e.rates_from_theta(th)
    tail = slice(3010 + e.k_s + 500, None)  # well after the cap is reached and delays passed
    assert r["LC4"][tail].max() == 0.0 and r["LPLC2"][tail].max() == 0.0
