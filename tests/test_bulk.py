import pandas as pd
import pyarrow as pa
import pyarrow.feather as feather

from drosophila.connectome.bulk import compare_edge_weights, read_bodies, read_edges


def _write(tmp_path, name, df):
    path = tmp_path / name
    feather.write_feather(pa.Table.from_pandas(df, preserve_index=False), path)
    return path


def test_read_edges_filters_and_renames(tmp_path):
    df = pd.DataFrame({"body_pre": [1, 2, 3, 1], "body_post": [9, 9, 8, 7], "weight": [5, 6, 7, 8]})
    path = _write(tmp_path, "w.feather", df)
    into_9 = read_edges(path, post=[9])
    assert list(into_9.columns) == ["bodyId_pre", "bodyId_post", "weight"]
    assert set(into_9["bodyId_pre"]) == {1, 2}
    out_of_1 = read_edges(path, pre=[1])
    assert set(out_of_1["bodyId_post"]) == {9, 7}
    both = read_edges(path, pre=[1], post=[9])
    assert len(both) == 1 and both["weight"].iloc[0] == 5
    assert len(read_edges(path)) == 4


def test_read_bodies(tmp_path):
    path = _write(tmp_path, "a.feather", pd.DataFrame({"bodyId": [1, 2, 3], "type": list("abc")}))
    assert list(read_bodies(path, [3, 1], "bodyId").sort_values("bodyId")["type"]) == ["a", "c"]


def test_compare_edge_weights():
    a = pd.DataFrame({"bodyId_pre": [1, 2, 3], "bodyId_post": [9, 9, 9], "weight": [5, 6, 7]})
    b = pd.DataFrame({"bodyId_pre": [1, 2, 4], "bodyId_post": [9, 9, 9], "weight": [5, 9, 1]})
    r = compare_edge_weights(a, b)
    assert r["shared"] == 2
    assert r["shared_equal_weight"] == 1
    assert r["only_a"] == 1 and r["only_b"] == 1
    assert r["synapses_a"] == 18 and r["synapses_b"] == 15
