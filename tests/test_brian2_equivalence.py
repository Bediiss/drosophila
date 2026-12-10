"""Spike-for-spike equivalence with Brian2 on deterministic networks (ADR 0003).

Needs the optional reference group (uv sync --group reference); skipped otherwise, e.g. in CI.
The Brian2 model below is Shiu et al. 2024's (model.py at 91bdd1e), written out inline.
"""

import numpy as np
import pytest
import torch

brian2 = pytest.importorskip("brian2")

from drosophila.sim.lif import LIFNetwork, LIFParams  # noqa: E402
from drosophila.sim.network import csr_from_edges  # noqa: E402

EQS = """
dv/dt = (v_0 - v + g) / t_mbr : volt (unless refractory)
dg/dt = -g / tau               : volt (unless refractory)
rfc                            : second
"""


def _brian2_spikes(n, pre, post, w_mv, steps, v0, g0, kicked):
    b = brian2
    b.prefs.codegen.target = "numpy"
    ns = {"v_0": -52 * b.mV, "v_rst": -52 * b.mV, "v_th": -45 * b.mV, "t_mbr": 20 * b.ms,
          "tau": 5 * b.ms}  # fmt: skip
    neu = b.NeuronGroup(n, EQS, method="linear", threshold="v > v_th",
                        reset="v = v_rst; g = 0 * mV", refractory="rfc", namespace=ns)  # fmt: skip
    neu.v = v0 * b.mV
    neu.g = g0 * b.mV
    neu.rfc = 2.2 * b.ms
    syn = b.Synapses(neu, neu, "w : volt", on_pre="g += w", delay=1.8 * b.ms)
    syn.connect(i=pre, j=post)
    syn.w = w_mv * b.mV
    pois = []
    for i in kicked:  # rate * dt = 1: a kick every step, so the run is deterministic
        pois.append(b.PoissonInput(neu[i], "v", N=1, rate=10_000 * b.Hz, weight=68.75 * b.mV))
        neu[i].rfc = 0 * b.ms
    mon = b.SpikeMonitor(neu)
    b.Network(neu, syn, mon, *pois).run(steps * 0.1 * b.ms)
    t = np.round(np.asarray(mon.t / b.ms) / 0.1).astype(int)
    return sorted(zip(t.tolist(), np.asarray(mon.i).tolist(), strict=True))


@pytest.mark.parametrize("kicked", [[], list(range(10))])
def test_identical_spikes_to_brian2(kicked):
    rng = np.random.default_rng(0)
    n, e, steps = 300, 3000, 600
    pre, post = rng.integers(0, n, e), rng.integers(0, n, e)
    w = rng.integers(1, 12, e) * rng.choice([1, 1, 1, -1], e) * 0.275
    if kicked:  # strong drive from kicked neurons so input often arrives during refractoriness
        xp = np.repeat(kicked, 15)
        pre = np.concatenate([pre, xp])
        post = np.concatenate([post, rng.integers(10, 60, len(xp))])
        w = np.concatenate([w, rng.integers(20, 60, len(xp)) * 0.275])
    v0 = rng.uniform(-52, -40, n)
    g0 = rng.uniform(0, 8, n)

    expected = _brian2_spikes(n, pre, post, w, steps, v0, g0, kicked)
    net = LIFNetwork(csr_from_edges(n, pre, post, w), LIFParams())
    res, _ = net.run(
        steps, v_init=torch.tensor(v0[None]), g_init=torch.tensor(g0[None]),
        poisson_targets=kicked, poisson_rate_hz=10_000.0 if kicked else 0.0,
    )  # fmt: skip
    got = sorted(zip(res.step.tolist(), res.neuron.tolist(), strict=True))
    assert len(got) > 100
    assert got == expected
