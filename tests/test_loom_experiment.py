import numpy as np
import pandas as pd
import pytest

from drosophila.experiments.loom import (
    Circuit,
    background_targets,
    first_spike_ms,
    gf_readout,
    run_loom,
)
from drosophila.sim.encoder import LoomEncoder
from drosophila.sim.stimulus import Loom


@pytest.fixture
def toy_circuit(tmp_path):
    # 4 LC4 + 4 LPLC2 -> GF (strong), GF -> TTMn (one GF spike is enough)
    lc4, lplc2, gf, ttmn = [1, 2, 3, 4], [5, 6, 7, 8], 100, 200
    nodes = pd.DataFrame(
        {
            "bodyId": [*lc4, *lplc2, gf, ttmn],
            "type": ["LC4"] * 4 + ["LPLC2"] * 4 + ["DNp01", "TTMn"],
        }
    )
    pre = [*lc4, *lplc2, gf]
    edges = pd.DataFrame(
        {
            "bodyId_pre": pre,
            "bodyId_post": [gf] * 8 + [ttmn],
            "kind": "chemical",
            "weight": pd.array([20] * 8 + [300], dtype="Int64"),  # GF -> TTMn passes a spike
            "sign": pd.array([1] * 9, dtype="Int64"),
            "source": "connectome",
            "citation": None,
        }
    )
    nodes.to_parquet(tmp_path / "nodes.parquet")
    edges.to_parquet(tmp_path / "edges.parquet")
    return Circuit.load(tmp_path)


def _run(circuit, **kw):
    loom = Loom(rv_ms=20, onset_ms=50)
    return run_loom(
        circuit, loom, LoomEncoder(150.0, 150.0), duration_ms=400, n_trials=8, seed=0, **kw
    )


def test_loom_drives_gf_and_downstream(toy_circuit):
    run = _run(toy_circuit)
    gf = toy_circuit.idx("DNp01")
    t_first = first_spike_ms(run, gf)
    assert np.all(~np.isnan(t_first))
    assert np.all(t_first > 50)  # nothing before the loom appears
    assert (run.result.neuron == toy_circuit.idx("TTMn")[0]).any()


def test_silencing_inputs_removes_gf_response(toy_circuit):
    run = _run(toy_circuit, silence_types=("LC4", "LPLC2"))
    assert np.all(np.isnan(first_spike_ms(run, toy_circuit.idx("DNp01"))))


def test_blocking_gf_spikes_records_subthreshold_vm(toy_circuit):
    run = _run(toy_circuit, block_gf_spikes=True, record_gf_vm=True)
    assert np.all(np.isnan(first_spike_ms(run, toy_circuit.idx("DNp01"))))
    assert run.gf_vm.shape == (4000, 8, 1)
    assert run.gf_vm.max() > 7.0  # depolarised past where it would have spiked
    assert not (run.result.neuron == toy_circuit.idx("TTMn")[0]).any()


def test_unknown_type_raises(toy_circuit):
    with pytest.raises(ValueError, match="not in circuit"):
        toy_circuit.idx("LC99")


def test_with_glutamate_sign_changes_only_glutamate_chemical_edges():
    from drosophila.experiments.loom import with_glutamate_sign

    edges = pd.DataFrame(
        {
            "kind": ["chemical", "chemical", "electrical"],
            "nt": ["glutamate", "gaba", None],
            "sign": pd.array([-1, -1, None], dtype="Int64"),
        }
    )
    out = with_glutamate_sign(edges, 1)
    assert list(out["sign"].astype("float").fillna(0)) == [1, -1, 0]
    assert edges["sign"].iloc[0] == -1  # input untouched


def test_spikes_per_trial(toy_circuit):
    from drosophila.experiments.loom import spikes_per_trial

    run = _run(toy_circuit)
    counts = spikes_per_trial(run, toy_circuit.idx("DNp01"))
    assert counts.shape == (8,) and counts.min() >= 1


def test_background_targets_are_central_interneurons_only():
    """ADR 0006: never the GF, LC4/LPLC2, sensory or motor/efferent cells."""
    nodes = pd.DataFrame(
        {
            "bodyId": [1, 2, 3, 4, 5, 6, 7, 8, 9],
            "type": ["LC4", "LPLC2", "DNp01", "TTMn", "PSI", "CB3513", "DNp70", "JO-A", None],
            "superclass": [
                "visual_projection",
                "visual_projection",
                "descending_neuron",
                "vnc_motor",
                "vnc_efferent",
                "cb_intrinsic",
                "descending_neuron",
                "cb_sensory",
                None,
            ],
        }
    )
    edges = pd.DataFrame(
        {
            "bodyId_pre": [6],
            "bodyId_post": [3],
            "kind": ["chemical"],
            "weight": pd.array([5], dtype="Int64"),
            "sign": pd.array([1], dtype="Int64"),
            "source": ["connectome"],
            "citation": [None],
        }
    )
    circ = Circuit.from_tables(nodes, edges)
    got = sorted(int(circ.built.ids[i]) for i in background_targets(circ, nodes))
    assert got == [6, 7, 9]  # CB3513, DNp70 (not the GF), the untyped orphan


def test_gf_readout_sets_gf_threshold_and_noise_only(toy_circuit):
    th, bg = gf_readout(toy_circuit, 4.0, 0.9)
    gf = toy_circuit.idx("DNp01")
    assert set(th) == set(gf) and all(v == toy_circuit.params.v_0 + 4.0 for v in th.values())
    assert bg.targets == tuple(gf) and bg.mu_v_mv == 0.0 and bg.sigma_v_mv == 0.9
    assert gf_readout(toy_circuit, 4.0, 0.0)[1] is None
