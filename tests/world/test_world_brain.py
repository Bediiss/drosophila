"""Sandbox brain (numba) against the frozen v1.0.0 code: encoder exactly, LIF exactly with
deterministic drive (needs the local data), and the subnormal guard."""

import numpy as np
import pytest

nb = pytest.importorskip("numba")

from drosophila.sim.encoder import CausalLoomEncoder  # noqa: E402
from drosophila.sim.stimulus import Loom  # noqa: E402
from drosophila.world.brain_rt import encoder_params, encoder_step  # noqa: E402


def _run_numba_encoder(enc, theta):
    es, qv, qs = np.zeros(6), np.zeros(enc.k_v), np.zeros(enc.k_s)
    p = encoder_params(enc)
    return np.array([encoder_step(es, qv, qs, x, p) for x in theta])


@pytest.mark.parametrize("rv", [8.0, 40.0])
def test_encoder_matches_causal_loom_encoder_exactly(rv):
    lm = Loom(rv_ms=rv, onset_ms=50.0)
    th = lm.theta(np.arange(0, 50 + lm.expansion_ms + 100, 0.1))
    ref_enc = CausalLoomEncoder(15.0, 10.0, 0.1)
    ref = np.array([ref_enc.step(x) for x in th])
    got = _run_numba_encoder(CausalLoomEncoder(15.0, 10.0, 0.1), th)
    assert np.array_equal(ref, got)


def test_occlusion_pop_in_does_not_drive_lc4():
    """Threat hidden (theta 0), then suddenly visible at 35 deg: the first visible step has
    dtheta/dt = 0, so the jump itself sends no LC4 burst; only real expansion does."""
    enc = CausalLoomEncoder(15.0, 10.0, 0.1)
    th = np.zeros(3000)
    th[1500:] = 35.0  # pops into view, not expanding
    out = _run_numba_encoder(enc, th)
    assert out[:, 0].max() == 0.0 and out[:, 1].max() == 0.0
    th[1500:] = np.linspace(35.0, 60.0, 1500)  # pops in, then expands
    out = _run_numba_encoder(CausalLoomEncoder(15.0, 10.0, 0.1), th)
    assert out[1500 + enc.k_v, 0] == 0.0  # the pop-in step itself: nothing
    assert out[:, 0].max() > 0.0  # the expansion afterwards: LC4 drive


def _baseline():
    from drosophila.connectome.cache import REPO_ROOT

    if not (REPO_ROOT / "data/processed/escape_subgraph/nodes.parquet").exists():
        pytest.skip("needs the local escape subgraph (data/)")
    from drosophila.experiments.baseline import load_baseline

    return load_baseline()


def test_lif_matches_torch_lifnetwork_exactly_with_deterministic_drive():
    from drosophila.world.brain_rt import RealtimeBrain, lif_steps

    b = _baseline()
    rb = RealtimeBrain(b, seed=0, gf_noise=False)
    n_steps = 1500
    rng = np.random.default_rng(3)
    on4 = (rng.random(n_steps) < 0.4).astype(float) * 1e4  # p = 1 when on: no randomness
    on2 = (rng.random(n_steps) < 0.2).astype(float) * 1e4
    rates = np.concatenate(
        [np.repeat(on4[:, None], rb.n4, 1), np.repeat(on2[:, None], len(rb.targets) - rb.n4, 1)],
        axis=1,
    )
    res, rec = b.circuit.built.net.run(
        n_steps,
        seed=0,
        poisson_targets=list(rb.targets),
        poisson_rate_hz=rates,
        record_v=list(rb.gf),
        v_th_mv=b.v_th_mv,
    )
    ref = np.stack([res.neuron, res.step], axis=1)
    rec_v = np.empty((n_steps, len(rb.gf)))
    on, os_ = np.zeros(200000, np.int64), np.zeros(200000, np.int64)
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
        rb.targets,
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
        on,
        os_,
    )
    got = np.stack([on[:k], os_[:k]], axis=1)
    order = lambda a: a[np.lexsort((a[:, 0], a[:, 1]))]  # noqa: E731
    assert len(ref) > 1000
    assert np.array_equal(order(ref), order(got))
    assert np.array_equal(rec.numpy()[:, 0, :], rec_v)


def test_no_subnormal_conductances_after_a_long_quiet_period():
    from drosophila.world.brain_rt import RealtimeBrain

    rb = RealtimeBrain(_baseline(), seed=0)
    rb.tick(np.full(200, 40.0))  # some activity
    rb.tick(np.zeros(60000))  # then 6 s of nothing
    g = rb.g
    assert np.all((g == 0) | (np.abs(g) > 1e-30))
