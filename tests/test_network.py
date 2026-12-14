import numpy as np
import pandas as pd
import pytest
import torch

from drosophila.sim.lif import LIFParams
from drosophila.sim.network import InDegreeNorm, csr_from_edges, from_shiu_files, from_subgraph

P = LIFParams()


def test_csr_from_edges_sums_duplicates_and_checks_range():
    w = csr_from_edges(3, [0, 0, 1], [1, 1, 2], [1.0, 2.0, -4.0]).to_dense()
    assert w[0, 1] == 3.0 and w[1, 2] == -4.0 and w.sum() == -1.0
    with pytest.raises(ValueError):
        csr_from_edges(2, [0], [2], [1.0])


def test_from_shiu_files_uses_their_indexing_and_signed_weights(tmp_path):
    comp = pd.DataFrame({"Completed": [True, True, True]}, index=[111, 222, 333])
    comp.to_csv(tmp_path / "comp.csv")
    con = pd.DataFrame(
        {
            "Presynaptic_ID": [111, 222],
            "Postsynaptic_ID": [222, 333],
            "Presynaptic_Index": [0, 1],
            "Postsynaptic_Index": [1, 2],
            "Connectivity": [4, 3],
            "Excitatory": [1, -1],
            "Excitatory x Connectivity": [4, -3],
        }
    )
    con.to_parquet(tmp_path / "con.parquet")
    built = from_shiu_files(tmp_path / "comp.csv", tmp_path / "con.parquet")
    dense = torch.sparse_csr_tensor(built.net.crow, built.net.col, built.net.val, (3, 3)).to_dense()
    assert dense[0, 1] == pytest.approx(4 * P.w_syn)
    assert dense[1, 2] == pytest.approx(-3 * P.w_syn)
    assert built.idx([333, 111]) == [2, 0]


def _subgraph():
    nodes = pd.DataFrame({"bodyId": [30, 10, 20]})
    edges = pd.DataFrame(
        {
            "bodyId_pre": [10, 20, 30, 10],
            "bodyId_post": [20, 30, 10, 30],
            "kind": ["chemical", "chemical", "chemical", "electrical"],
            "weight": pd.array([6, 8, 5, None], dtype="Int64"),
            "sign": pd.array([1, -1, 0, None], dtype="Int64"),
            "source": ["connectome", "connectome", "connectome", "literature"],
            "citation": [None, None, None, "Ref"],
        }
    )
    return nodes, edges


def _dense(built):
    n = built.net.n
    return torch.sparse_csr_tensor(built.net.crow, built.net.col, built.net.val, (n, n)).to_dense()


def test_from_subgraph_signs_and_scaling():
    built = from_subgraph(*_subgraph())
    assert list(built.ids) == [10, 20, 30]
    w = _dense(built)
    i = built.index
    assert w[i[10], i[20]] == pytest.approx(6 * P.w_syn)
    assert w[i[20], i[30]] == pytest.approx(-8 * P.w_syn)
    assert w[i[30], i[10]] == 0.0  # sign 0 carries no current
    assert built.net.gap is None  # electrical synapses off by default


def test_from_subgraph_gap_junctions_symmetric_when_enabled():
    built = from_subgraph(*_subgraph(), gap_coupling=0.3)
    g = built.net.gap.to_dense()
    i = built.index
    assert g[i[10], i[30]] == pytest.approx(0.3) and g[i[30], i[10]] == pytest.approx(0.3)
    assert np.count_nonzero(g.numpy()) == 2


def test_from_subgraph_rejects_uncited_electrical_edges():
    nodes, edges = _subgraph()
    edges.loc[3, "citation"] = None
    from_subgraph(nodes, edges)  # fine while gap junctions are off
    with pytest.raises(ValueError, match="citation"):
        from_subgraph(nodes, edges, gap_coupling=0.3)


def test_from_subgraph_electrical_kick_follows_edge_direction():
    built = from_subgraph(*_subgraph(), electrical_kick_mv=12.0)
    crow, col, val = built.net.ek
    k = torch.sparse_csr_tensor(crow, col, val, (3, 3)).to_dense()
    i = built.index
    assert k[i[10], i[30]] == pytest.approx(12.0)
    assert k[i[30], i[10]] == 0.0  # directed, not symmetric
    assert from_subgraph(*_subgraph()).net.ek is None  # off by default


def test_indegree_norm_scales_each_target_by_its_full_indegree():
    """weight = sign x count x w_syn x n_ref / (N_in_full[post] + n0) (ADR 0005)."""
    deg = pd.Series({10: 1000, 20: 4000, 30: 250})
    norm = InDegreeNorm(deg, n_ref=1000.0, n0=0.0)
    w = _dense(from_subgraph(*_subgraph(), norm=norm))
    i = from_subgraph(*_subgraph()).index
    assert w[i[10], i[20]] == pytest.approx(6 * P.w_syn * 1000 / 4000)
    assert w[i[20], i[30]] == pytest.approx(-8 * P.w_syn * 1000 / 250)
    assert w[i[30], i[10]] == 0.0


def test_indegree_norm_floor_limits_low_indegree_targets():
    deg = pd.Series({10: 1000, 20: 4000, 30: 10})
    no_floor = InDegreeNorm(deg, n_ref=1000.0, n0=0.0).factor([30]).iloc[0]
    floored = InDegreeNorm(deg, n_ref=1000.0, n0=500.0).factor([30]).iloc[0]
    assert no_floor == pytest.approx(100.0)
    assert floored == pytest.approx(1000 / 510)


def test_indegree_norm_requires_every_target():
    norm = InDegreeNorm(pd.Series({10: 1000, 20: 4000}), n_ref=1000.0)  # 30 missing
    with pytest.raises(ValueError, match="no in-degree"):
        from_subgraph(*_subgraph(), norm=norm)


def test_indegree_norm_off_by_default_leaves_weights_unchanged():
    a = _dense(from_subgraph(*_subgraph()))
    b = _dense(from_subgraph(*_subgraph(), norm=None))
    assert torch.equal(a, b)


def _typed_subgraph():
    nodes, edges = _subgraph()
    edges = edges.assign(type_pre=["A", "B", "C", "A"], type_post=["B", "C", "A", "C"])
    return nodes, edges


def test_fixed_chemical_weight_overrides_count_and_norm():
    """ADR 0008: a calibrated connection gets sign x weight_mV, ignoring count and norm."""
    deg = pd.Series({10: 1000, 20: 4000, 30: 250})
    built = from_subgraph(
        *_typed_subgraph(),
        norm=InDegreeNorm(deg, n_ref=1000.0),
        fixed_chemical_mv={("B", "C"): 50.0},
    )
    w = _dense(built)
    i = built.index
    assert w[i[20], i[30]] == pytest.approx(-50.0)  # sign kept, count and norm ignored
    assert w[i[10], i[20]] == pytest.approx(6 * P.w_syn * 1000 / 4000)  # others unchanged


def test_fixed_chemical_weight_requires_matching_edges():
    with pytest.raises(ValueError, match="no chemical"):
        from_subgraph(*_typed_subgraph(), fixed_chemical_mv={("A", "Z"): 5.0})
