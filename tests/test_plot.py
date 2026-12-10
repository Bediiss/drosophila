import pandas as pd

from drosophila.connectome.plot import node_layers, plot_type_graph, type_graph


def _toy():
    nodes = pd.DataFrame(
        {
            "bodyId": [1, 10, 11, 20, 22, 23],
            "type": ["GF", "V", "R", "M", "P", "D"],
            "is_seed": [True, False, False, False, False, False],
            "hop_upstream": pd.array([None, 1, 1, None, 1, None], dtype="Int64"),
            "hop_downstream": pd.array([None, None, 1, 1, 1, 2], dtype="Int64"),
            "in_literature_edge": [True, False, False, False, True, False],
        }
    )
    edges = pd.DataFrame(
        {
            "bodyId_pre": [10, 11, 1, 1, 22, 22, 1],
            "bodyId_post": [1, 1, 11, 20, 23, 1, 22],
            "type_pre": ["V", "R", "GF", "GF", "P", "P", "GF"],
            "type_post": ["GF", "GF", "R", "M", "D", "GF", "P"],
            "kind": ["chemical"] * 6 + ["electrical"],
            "weight": pd.array([20, 7, 6, 8, 30, 9, None], dtype="Int64"),
            "sign": pd.array([1, -1, -1, 1, 1, 1, None], dtype="Int64"),
        }
    )
    return nodes, edges


def test_node_layers_reciprocal_goes_upstream_but_literature_output_stays_downstream():
    nodes, _ = _toy()
    layer = dict(zip(nodes["bodyId"], node_layers(nodes), strict=True))
    assert layer == {1: 0, 10: -1, 11: -1, 20: 1, 22: 1, 23: 2}


def test_type_graph_keeps_adjacent_layer_edges_and_electrical():
    tn, te = type_graph(*_toy())
    pairs = set(zip(te["type_pre"], te["type_post"], te["kind"], strict=True))
    assert ("V", "GF", "chemical") in pairs
    assert ("P", "D", "chemical") in pairs  # hop 1 -> hop 2
    assert ("GF", "P", "electrical") in pairs
    assert ("P", "GF", "chemical") not in pairs  # backwards edge, not drawn
    assert set(tn["type"]) == {"GF", "V", "R", "M", "P", "D"}


def test_plot_writes_png(tmp_path):
    path = plot_type_graph(*_toy(), tmp_path / "g.png", title="t", caption="c")
    assert path.exists() and path.stat().st_size > 0
