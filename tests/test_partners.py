import pandas as pd
import pytest

from drosophila.connectome.partners import (
    UNTYPED,
    roi_weight,
    summarize_partner_types,
    threshold_table,
)

GF = {100: "GF_R", 200: "GF_L"}


@pytest.fixture
def toy():
    # Partners 1-3 are type A, 4 is type B, 5 has no type.
    # 1 -> GF_R appears twice to check that duplicate rows for one pair are summed.
    conn = pd.DataFrame(
        {
            "bodyId_pre": [1, 1, 2, 3, 4, 5, 9],
            "bodyId_post": [100, 100, 200, 200, 100, 200, 999],  # 999 is not a focal neuron
            "weight": [10, 5, 20, 1, 30, 2, 50],
        }
    )
    partners = pd.DataFrame(
        {
            "bodyId": [1, 2, 3, 4, 5, 9],
            "type": ["A", "A", "A", "B", None, "Z"],
            "somaSide": ["R", "L", "L", "R", None, "R"],
            "superclass": ["vpn", "vpn", "vpn", "dn", None, "x"],
        }
    )
    return conn, partners


def test_ranks_types_by_total_synapses(toy):
    out = summarize_partner_types(*toy, GF).set_index("type")
    assert out.loc["A", "syn_total"] == 36
    assert out.loc["B", "syn_total"] == 30
    assert out.loc[UNTYPED, "syn_total"] == 2
    assert out.loc["A", "rank"] == 1
    assert list(out["rank"]) == [1, 2, 3]
    assert "Z" not in out.index  # only connections onto focal neurons count


def test_rank_is_first_column(toy):
    assert summarize_partner_types(*toy, GF).columns[0] == "rank"


def test_splits_by_focal_neuron_and_partner_side(toy):
    out = summarize_partner_types(*toy, GF).set_index("type")
    assert out.loc["A", "syn_GF_R"] == 15
    assert out.loc["A", "syn_GF_L"] == 21
    assert out.loc["B", "syn_GF_L"] == 0
    assert out.loc["A", "n_neurons"] == 3
    assert out.loc["A", "n_side_L"] == 2
    assert out.loc["A", "n_side_R"] == 1
    assert out.loc[UNTYPED, "n_side_NA"] == 1


def test_fractions_sum_to_one(toy):
    out = summarize_partner_types(*toy, GF)
    assert out["frac"].sum() == pytest.approx(1.0)
    assert out.set_index("type").loc["A", "frac"] == pytest.approx(36 / 68)


def test_downstream_direction_swaps_roles():
    conn = pd.DataFrame({"bodyId_pre": [100, 100], "bodyId_post": [7, 8], "weight": [4, 6]})
    partners = pd.DataFrame({"bodyId": [7, 8], "type": ["M", "M"]})
    out = summarize_partner_types(conn, partners, GF, direction="downstream")
    assert out.loc[0, "type"] == "M"
    assert out.loc[0, "syn_GF_R"] == 10
    assert out.loc[0, "n_neurons"] == 2


def test_bad_direction_raises(toy):
    with pytest.raises(ValueError):
        summarize_partner_types(*toy, GF, direction="sideways")


def test_threshold_table():
    t = threshold_table(pd.Series([1, 2, 5, 10]), [1, 5, 11]).set_index("min_synapses")
    assert t.loc[1, "connections"] == 4
    assert t.loc[5, "connections"] == 2
    assert t.loc[5, "frac_synapses"] == pytest.approx(15 / 18)
    assert t.loc[11, "connections"] == 0
    assert t.loc[11, "frac_synapses"] == 0.0


def test_roi_weight_counts_post_in_listed_rois_only():
    info = {"LTct": {"post": 70}, "IntTct": {"pre": 2, "post": 5}, "SAD": {"post": 9}}
    assert roi_weight(info, ["LTct", "IntTct"]) == 75
    assert roi_weight(info, ["GNG"]) == 0


def test_roi_weight_ignores_marked_names_and_handles_missing():
    # neuPrint's hierarchy can mark primary ROIs as "LTct*"; those must not match "LTct".
    assert roi_weight({"LTct": {"post": 3}}, ["LTct*"]) == 0
    assert roi_weight(None, ["LTct"]) == 0
    assert roi_weight({}, ["LTct"]) == 0
