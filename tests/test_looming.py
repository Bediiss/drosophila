import math

import numpy as np
import pytest
import torch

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
