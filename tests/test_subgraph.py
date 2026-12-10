import pandas as pd
import pytest

from drosophila.connectome.subgraph import (
    FrameSource,
    LiteratureEdge,
    assign_nt,
    config_from_dict,
    expand,
    extract,
    literature_pairs,
    side_of,
)

# Toy circuit (ids are bodyIds):
#   V1, V2 (vis, ACh) -> GF_R(1) ; V3 (GABA) -> GF_R weak (2 syn, below threshold)
#   GF_R -> M_R (motor, 8 syn) ; GF_R -> P_R (2 syn, below threshold; electrical in "literature")
#   P_R (unclear NT, override ACh) -> D_R (motor, 30)
#   GF_R -> I (interneuron, 6) -> J (interneuron, 9)
#   V1 -> V2 (recurrent, 7) ; GF_L(2) mirrors nothing (isolated seed)
NEURONS = pd.DataFrame(
    {
        "bodyId": [1, 2, 10, 11, 12, 20, 21, 22, 23, 24, 25],
        "type": ["GF", "GF", "V", "V", "W", "M", "M", "P", "D", "I", "J"],
        "instance": ["GF_R", "GF_L", "V_R", "V_R", "W_R", "M_R", "M_L", "P_R", "D_R", "I", "J"],
        "somaSide": ["R", "L", "R", "R", "R", "R", "L", "R", "R", "M", "M"],
        "superclass": [
            "dn",
            "dn",
            "vpn",
            "vpn",
            "cb",
            "vnc_motor",
            "vnc_motor",
            "vnc_efferent",
            "vnc_motor",
            "vnc_intrinsic",
            "vnc_intrinsic",
        ],  # fmt: skip
        "consensusNt": [
            "acetylcholine",
            "acetylcholine",
            "acetylcholine",
            "acetylcholine",
            "gaba",
            "glutamate",
            "glutamate",
            "unclear",
            "glutamate",
            "gaba",
            "serotonin",
        ],  # fmt: skip
        "celltypePredictedNtConfidence": [0.5, 0.5, 0.9, 0.9, 0.8, 0.5, 0.5, 0.4, 0.9, 0.9, 0.6],
    }
)
EDGES = pd.DataFrame(
    [
        (10, 1, 20), (11, 1, 12), (12, 1, 2), (10, 11, 7),
        (1, 20, 8), (1, 22, 2), (22, 23, 30), (1, 24, 6), (24, 25, 9),
    ],
    columns=["bodyId_pre", "bodyId_post", "weight"],
)  # fmt: skip

CONFIG = {
    "dataset": "toy",
    "seed_types": ["GF"],
    "min_synapses": 5,
    "upstream_depth": 1,
    "downstream_depth": 2,
    "upstream_superclasses_beyond_hop1": [],
    "downstream_superclasses_beyond_hop1": ["vnc_motor", "vnc_efferent"],
    "signs": {
        "label_column": "consensusNt",
        "confidence_column": "celltypePredictedNtConfidence",
        "nt_sign": {
            "acetylcholine": {"sign": 1, "basis": "connectome"},
            "gaba": {"sign": -1, "basis": "connectome"},
            "glutamate": {"sign": -1, "basis": "assumed"},
            "serotonin": {"sign": 0, "basis": "assumed"},
            "unclear": {"sign": 0, "basis": "assumed"},
        },
        "default": {"sign": 0, "basis": "assumed"},
        "nt_overrides": [{"type": "P", "nt": "acetylcholine", "citation": "Ref P"}],
    },
    "literature_edges": [
        {
            "pre_type": "GF",
            "post_type": "P",
            "kind": "electrical",
            "pairing": "same_side",
            "citation": "Ref GF-P",
        },  # fmt: skip
    ],
    "output_dir": "unused",
}


@pytest.fixture
def source():
    return FrameSource(NEURONS, EDGES)


@pytest.fixture
def cfg():
    return config_from_dict(CONFIG)


def test_side_of():
    assert side_of("DNp01(GF)_R") == "R"
    assert side_of("TTMn_L") == "L"
    assert side_of("IN00A062") is None
    assert side_of(None) is None


def test_literature_pairs_same_side_and_all():
    spec = LiteratureEdge("GF", "M", "electrical", "same_side", "c")
    pairs = literature_pairs(NEURONS, [spec])
    assert set(zip(pairs["bodyId_pre"], pairs["bodyId_post"], strict=True)) == {(1, 20), (2, 21)}
    spec_all = LiteratureEdge("GF", "M", "electrical", "all", "c")
    assert len(literature_pairs(NEURONS, [spec_all])) == 4


def test_literature_pairs_unknown_type_raises():
    with pytest.raises(ValueError, match="no neurons"):
        literature_pairs(NEURONS, [LiteratureEdge("GF", "Nope", "electrical", "all", "c")])


def test_expand_respects_threshold_and_depth(source):
    up = expand(source, [1], direction="upstream", depth=1, min_synapses=5)
    assert up == {10: 1, 11: 1}  # 12 (W) only has 2 synapses
    down = expand(source, [1], direction="downstream", depth=2, min_synapses=5)
    assert down == {20: 1, 24: 1, 25: 2}  # P only reachable via a weak edge


def test_expand_superclass_filter_applies_beyond_hop1(source):
    down = expand(
        source, [1], direction="downstream", depth=2, min_synapses=5,
        superclasses_beyond_hop1=["vnc_motor"],
    )  # fmt: skip
    assert down == {20: 1, 24: 1}  # J (interneuron) dropped at hop 2; hop 1 unfiltered


def test_expand_follows_extra_edges(source):
    extra = pd.DataFrame({"bodyId_pre": [1], "bodyId_post": [22]})
    down = expand(source, [1], direction="downstream", depth=2, min_synapses=5, extra_edges=extra)
    assert down[22] == 1
    assert down[23] == 2  # D reached through the literature edge to P


def test_assign_nt_signs_and_override(cfg):
    out = assign_nt(NEURONS, cfg.signs).set_index("bodyId")
    assert out.loc[10, "sign"] == 1 and out.loc[10, "sign_basis"] == "connectome"
    assert out.loc[12, "sign"] == -1
    assert out.loc[20, "sign"] == -1 and out.loc[20, "sign_basis"] == "assumed"  # glutamate
    assert out.loc[25, "sign"] == 0  # serotonin
    assert out.loc[22, "nt"] == "acetylcholine"  # override of "unclear"
    assert out.loc[22, "nt_source"] == "literature"
    assert out.loc[22, "nt_citation"] == "Ref P"
    assert out.loc[22, "sign"] == 1


def test_assign_nt_missing_label_uses_default(cfg):
    n = NEURONS.head(1).assign(consensusNt=[None])
    out = assign_nt(n, cfg.signs)
    assert out.loc[0, "sign"] == 0 and out.loc[0, "sign_basis"] == "assumed"


def test_extract_nodes(source, cfg):
    nodes, _ = extract(source, cfg)
    ids = set(nodes["bodyId"])
    # seeds 1,2; upstream 10,11; downstream hop1 20,24; literature P (22); D (23) via P at hop 2
    assert ids == {1, 2, 10, 11, 20, 22, 23, 24}
    n = nodes.set_index("bodyId")
    assert n.loc[1, "is_seed"] and n.loc[2, "is_seed"]
    assert n.loc[22, "in_literature_edge"]
    assert n.loc[23, "hop_downstream"] == 2
    assert pd.isna(n.loc[10, "hop_downstream"])


def test_extract_edges_provenance_and_signs(source, cfg):
    _, edges = extract(source, cfg)
    key = edges.set_index(["bodyId_pre", "bodyId_post", "kind"])
    # Induced chemical edges among selected nodes, above threshold only.
    chem = edges[edges["kind"] == "chemical"]
    assert set(zip(chem["bodyId_pre"], chem["bodyId_post"], strict=True)) == {
        (10, 1), (11, 1), (10, 11), (1, 20), (22, 23), (1, 24)
    }  # fmt: skip
    assert (chem["source"] == "connectome").all()
    # Literature edge: electrical, no weight or sign, cited.
    lit = key.loc[(1, 22, "electrical")]
    assert lit["source"] == "literature"
    assert lit["citation"] == "Ref GF-P"
    assert pd.isna(lit["weight"]) and pd.isna(lit["sign"])
    # Chemical edge from the overridden neuron carries the override's citation.
    p_to_d = key.loc[(22, 23, "chemical")]
    assert p_to_d["sign"] == 1 and p_to_d["nt_source"] == "literature"
    assert p_to_d["citation"] == "Ref P"
    # Every non-connectome edge cites a reference (CLAUDE.md §3).
    assert edges.loc[edges["source"] != "connectome", "citation"].notna().all()


def test_config_validation():
    bad = {**CONFIG, "literature_edges": [{**CONFIG["literature_edges"][0], "pairing": "x"}]}
    with pytest.raises(ValueError, match="pairing"):
        config_from_dict(bad)
    with pytest.raises(ValueError):
        config_from_dict({**CONFIG, "min_synapses": 0})


def test_repo_config_loads():
    from drosophila.connectome.cache import REPO_ROOT
    from drosophila.connectome.subgraph import load_config

    cfg = load_config(REPO_ROOT / "configs" / "escape_subgraph.yaml")
    assert cfg.min_synapses == 5
    assert cfg.seed_types == ["DNp01"]
    assert cfg.signs.nt_sign["glutamate"] == (-1, "assumed")
    assert all(e.citation for e in cfg.literature_edges)
