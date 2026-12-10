import pandas as pd
import pytest

from drosophila.connectome.nt import column_agreement, synapses_by_label


def test_column_agreement_pairs_and_fractions():
    neurons = pd.DataFrame(
        {
            "predictedNt": ["acetylcholine", "gaba", "gaba", None],
            "celltypePredictedNt": ["acetylcholine", "gaba", "glutamate", None],
            "consensusNt": ["acetylcholine", "unclear", "glutamate", "gaba"],
        }
    )
    out = column_agreement(neurons).set_index(["column_a", "column_b"])["agree"]
    assert len(out) == 3
    assert out[("predictedNt", "celltypePredictedNt")] == pytest.approx(3 / 4)  # None == None
    assert out[("predictedNt", "consensusNt")] == pytest.approx(1 / 4)
    assert out[("celltypePredictedNt", "consensusNt")] == pytest.approx(2 / 4)


def test_synapses_by_label_weights_and_missing():
    conn = pd.DataFrame({"bodyId_pre": [1, 1, 2, 3], "weight": [10, 5, 4, 1]})
    neurons = pd.DataFrame({"bodyId": [1, 2], "consensusNt": ["acetylcholine", "gaba"]})
    out = synapses_by_label(conn, neurons, "bodyId_pre", "consensusNt").set_index("consensusNt")
    assert out.loc["acetylcholine", "synapses"] == 15
    assert out.loc["gaba", "synapses"] == 4
    assert out.loc["missing", "synapses"] == 1  # bodyId 3 has no annotation
    assert out["frac"].sum() == pytest.approx(1.0)
    assert out.index[0] == "acetylcholine"  # sorted by synapses
