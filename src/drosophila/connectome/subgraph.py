"""Extract a signed subgraph around seed cell types (e.g. the Giant Fiber, DNp01).

Steps:
  1. Expand from the seed neurons upstream and downstream, hop by hop, following chemical
     connections with at least `min_synapses` synapses plus the configured literature
     (electrical) edges. Hops beyond the first can be restricted to given superclasses.
  2. Keep every chemical connection among the selected neurons (the induced subgraph).
  3. Add the literature edges, then label every neuron and edge with NT, sign and provenance.

Data access goes through a small `ConnectomeSource` interface: `NeuprintSource` for live
queries and `FrameSource` for in-memory tables (tests, or bulk flat files later).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import pandas as pd
import yaml

NEURON_COLS = ["bodyId", "type", "instance", "somaSide", "superclass"]
EDGE_COLS = [
    "bodyId_pre", "bodyId_post", "type_pre", "type_post", "kind", "weight", "source",
    "nt", "nt_source", "nt_confidence", "sign", "sign_basis", "citation",
]  # fmt: skip
_SIDE = re.compile(r"_([LR])$")


# --------------------------------------------------------------------------- config


@dataclass(frozen=True)
class LiteratureEdge:
    pre_type: str
    post_type: str
    kind: str
    pairing: str
    citation: str


@dataclass(frozen=True)
class NtOverride:
    type: str
    nt: str
    citation: str


@dataclass(frozen=True)
class SignRule:
    label_column: str
    confidence_column: str
    nt_sign: dict[str, tuple[int, str]]  # nt -> (sign, basis)
    default: tuple[int, str]
    nt_overrides: list[NtOverride] = field(default_factory=list)


@dataclass(frozen=True)
class SubgraphConfig:
    dataset: str
    seed_types: list[str]
    min_synapses: int
    upstream_depth: int
    downstream_depth: int
    upstream_superclasses_beyond_hop1: list[str]
    downstream_superclasses_beyond_hop1: list[str]
    signs: SignRule
    literature_edges: list[LiteratureEdge]
    output_dir: str


def load_config(path: str | Path) -> SubgraphConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return config_from_dict(raw)


def config_from_dict(raw: dict) -> SubgraphConfig:
    s = raw["signs"]
    signs = SignRule(
        label_column=s["label_column"],
        confidence_column=s["confidence_column"],
        nt_sign={nt: (int(v["sign"]), v["basis"]) for nt, v in s["nt_sign"].items()},
        default=(int(s["default"]["sign"]), s["default"]["basis"]),
        nt_overrides=[NtOverride(**o) for o in s.get("nt_overrides") or []],
    )
    cfg = SubgraphConfig(
        dataset=raw["dataset"],
        seed_types=list(raw["seed_types"]),
        min_synapses=int(raw["min_synapses"]),
        upstream_depth=int(raw["upstream_depth"]),
        downstream_depth=int(raw["downstream_depth"]),
        upstream_superclasses_beyond_hop1=list(raw.get("upstream_superclasses_beyond_hop1") or []),
        downstream_superclasses_beyond_hop1=list(
            raw.get("downstream_superclasses_beyond_hop1") or []
        ),
        signs=signs,
        literature_edges=[LiteratureEdge(**e) for e in raw.get("literature_edges") or []],
        output_dir=raw["output_dir"],
    )
    for e in cfg.literature_edges:
        if e.pairing not in {"same_side", "all"}:
            raise ValueError(f"unknown pairing {e.pairing!r} for {e.pre_type}->{e.post_type}")
    if cfg.min_synapses < 1 or cfg.upstream_depth < 0 or cfg.downstream_depth < 0:
        raise ValueError("min_synapses must be >= 1 and depths >= 0")
    return cfg


# --------------------------------------------------------------------------- data access


class ConnectomeSource(Protocol):
    def neurons(self, body_ids: Sequence[int]) -> pd.DataFrame: ...
    def neurons_of_types(self, types: Sequence[str]) -> pd.DataFrame: ...
    def inputs(self, body_ids: Sequence[int], min_synapses: int) -> pd.DataFrame: ...
    def outputs(self, body_ids: Sequence[int], min_synapses: int) -> pd.DataFrame: ...
    def edges_among(self, body_ids: Sequence[int], min_synapses: int) -> pd.DataFrame: ...


class FrameSource:
    """In-memory source: `neurons` (one row per neuron) and `edges` (pre, post, weight)."""

    def __init__(self, neurons: pd.DataFrame, edges: pd.DataFrame):
        self._n = neurons.drop_duplicates("bodyId")
        self._e = edges.groupby(["bodyId_pre", "bodyId_post"], as_index=False)["weight"].sum()

    def neurons(self, body_ids):
        return self._n[self._n["bodyId"].isin(body_ids)].reset_index(drop=True)

    def neurons_of_types(self, types):
        return self._n[self._n["type"].isin(types)].reset_index(drop=True)

    def _strong(self, min_synapses):
        return self._e[self._e["weight"] >= min_synapses]

    def inputs(self, body_ids, min_synapses):
        e = self._strong(min_synapses)
        return e[e["bodyId_post"].isin(body_ids)].reset_index(drop=True)

    def outputs(self, body_ids, min_synapses):
        e = self._strong(min_synapses)
        return e[e["bodyId_pre"].isin(body_ids)].reset_index(drop=True)

    def edges_among(self, body_ids, min_synapses):
        e = self._strong(min_synapses)
        return e[e["bodyId_pre"].isin(body_ids) & e["bodyId_post"].isin(body_ids)].reset_index(
            drop=True
        )


class NeuprintSource:
    """Live neuPrint queries. Only Neurons are returned (unnamed fragments are skipped)."""

    def __init__(self, client, extra_neuron_cols: Iterable[str] = ()):
        self.client = client
        self.cols = list(dict.fromkeys([*NEURON_COLS, *extra_neuron_cols]))

    def _fetch_neurons(self, criteria) -> pd.DataFrame:
        from neuprint import fetch_neurons

        df = fetch_neurons(criteria, client=self.client)[0]
        return df[[c for c in self.cols if c in df]]

    def neurons(self, body_ids):
        from neuprint import NeuronCriteria as NC

        if not len(body_ids):
            return pd.DataFrame(columns=self.cols)
        return self._fetch_neurons(NC(bodyId=list(map(int, body_ids))))

    def neurons_of_types(self, types):
        from neuprint import NeuronCriteria as NC

        return self._fetch_neurons(NC(type=list(types)))

    def _conn(self, pre, post, min_synapses) -> pd.DataFrame:
        from neuprint import fetch_simple_connections

        df = fetch_simple_connections(pre, post, min_weight=min_synapses, client=self.client)
        return df[["bodyId_pre", "bodyId_post", "weight"]]

    def inputs(self, body_ids, min_synapses):
        from neuprint import NeuronCriteria as NC

        return self._conn(None, NC(bodyId=list(map(int, body_ids))), min_synapses)

    def outputs(self, body_ids, min_synapses):
        from neuprint import NeuronCriteria as NC

        return self._conn(NC(bodyId=list(map(int, body_ids))), None, min_synapses)

    def edges_among(self, body_ids, min_synapses):
        from neuprint import NeuronCriteria as NC

        ids = list(map(int, body_ids))
        return self._conn(NC(bodyId=ids), NC(bodyId=ids), min_synapses)


# --------------------------------------------------------------------------- extraction


def side_of(instance: str | None) -> str | None:
    """'TTMn_R' -> 'R', 'DNp01(GF)_L' -> 'L', otherwise None."""
    if not isinstance(instance, str):
        return None
    m = _SIDE.search(instance)
    return m.group(1) if m else None


def literature_pairs(neurons: pd.DataFrame, specs: Sequence[LiteratureEdge]) -> pd.DataFrame:
    """Expand type-level literature edges into neuron pairs.

    neurons must contain every neuron of the types named in `specs`.
    """
    rows = []
    for spec in specs:
        pre = neurons[neurons["type"] == spec.pre_type]
        post = neurons[neurons["type"] == spec.post_type]
        if pre.empty or post.empty:
            raise ValueError(
                f"no neurons found for literature edge {spec.pre_type}->{spec.post_type}"
            )
        for _, a in pre.iterrows():
            for _, b in post.iterrows():
                if spec.pairing == "same_side":
                    sa, sb = side_of(a["instance"]), side_of(b["instance"])
                    if sa is None or sa != sb:
                        continue
                rows.append(
                    {
                        "bodyId_pre": int(a["bodyId"]),
                        "bodyId_post": int(b["bodyId"]),
                        "kind": spec.kind,
                        "citation": spec.citation,
                    }
                )
    return pd.DataFrame(rows, columns=["bodyId_pre", "bodyId_post", "kind", "citation"])


def expand(
    source: ConnectomeSource,
    seeds: Iterable[int],
    *,
    direction: str,
    depth: int,
    min_synapses: int,
    superclasses_beyond_hop1: Sequence[str] = (),
    extra_edges: pd.DataFrame | None = None,
) -> dict[int, int]:
    """Breadth-first expansion. Returns {bodyId: hop} for neurons reached (seeds excluded).

    direction: "upstream" follows inputs, "downstream" follows outputs.
    extra_edges: additional (bodyId_pre, bodyId_post) pairs to follow, e.g. literature edges,
        regardless of min_synapses.
    """
    if direction not in {"upstream", "downstream"}:
        raise ValueError(f"direction must be 'upstream' or 'downstream', got {direction!r}")
    here, there = (
        ("bodyId_post", "bodyId_pre") if direction == "upstream" else ("bodyId_pre", "bodyId_post")
    )
    fetch = source.inputs if direction == "upstream" else source.outputs

    visited = {int(s) for s in seeds}
    reached: dict[int, int] = {}
    frontier = set(visited)
    for hop in range(1, depth + 1):
        if not frontier:
            break
        e = fetch(sorted(frontier), min_synapses)
        candidates = set(e[there].astype(int))
        if extra_edges is not None and len(extra_edges):
            x = extra_edges[extra_edges[here].isin(frontier)]
            candidates |= set(x[there].astype(int))
        candidates -= visited
        if hop > 1 and superclasses_beyond_hop1 and candidates:
            meta = source.neurons(sorted(candidates))
            keep = meta["superclass"].isin(superclasses_beyond_hop1)
            candidates = set(meta.loc[keep, "bodyId"].astype(int))
        for b in candidates:
            reached[b] = hop
        visited |= candidates
        frontier = candidates
    return reached


def assign_nt(neurons: pd.DataFrame, rule: SignRule) -> pd.DataFrame:
    """Add nt, nt_source, nt_confidence, nt_citation, sign and sign_basis to each neuron."""
    out = neurons.copy()
    label = out[rule.label_column] if rule.label_column in out else pd.Series(None, index=out.index)
    out["nt"] = label.where(label.notna(), None)
    out["nt_source"] = "connectome"
    out["nt_citation"] = None
    out["nt_confidence"] = out.get(rule.confidence_column)
    for o in rule.nt_overrides:
        m = out["type"] == o.type
        out.loc[m, "nt"] = o.nt
        out.loc[m, "nt_source"] = "literature"
        out.loc[m, "nt_citation"] = o.citation
    signed = out["nt"].map(lambda nt: rule.nt_sign.get(nt, rule.default) if nt else rule.default)
    out["sign"] = signed.map(lambda t: t[0]).astype("Int64")
    out["sign_basis"] = signed.map(lambda t: t[1])
    return out


def extract(source: ConnectomeSource, cfg: SubgraphConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (nodes, edges) for the configured subgraph."""
    seeds_df = source.neurons_of_types(cfg.seed_types)
    if seeds_df.empty:
        raise ValueError(f"no neurons found for seed types {cfg.seed_types}")
    seeds = set(seeds_df["bodyId"].astype(int))

    lit_types = sorted({t for e in cfg.literature_edges for t in (e.pre_type, e.post_type)})
    lit_neurons = source.neurons_of_types(lit_types) if lit_types else seeds_df.iloc[:0]
    lit = literature_pairs(lit_neurons, cfg.literature_edges)

    up = expand(
        source, seeds, direction="upstream", depth=cfg.upstream_depth,
        min_synapses=cfg.min_synapses,
        superclasses_beyond_hop1=cfg.upstream_superclasses_beyond_hop1, extra_edges=lit,
    )  # fmt: skip
    down = expand(
        source, seeds, direction="downstream", depth=cfg.downstream_depth,
        min_synapses=cfg.min_synapses,
        superclasses_beyond_hop1=cfg.downstream_superclasses_beyond_hop1, extra_edges=lit,
    )  # fmt: skip

    # Literature endpoints are always included, even when outside the expansion.
    lit_ids = set(lit["bodyId_pre"]) | set(lit["bodyId_post"]) if len(lit) else set()
    ids = sorted(seeds | set(up) | set(down) | {int(b) for b in lit_ids})

    nodes = source.neurons(ids).copy()
    nodes["is_seed"] = nodes["bodyId"].isin(seeds)
    nodes["hop_upstream"] = nodes["bodyId"].map(up).astype("Int64")
    nodes["hop_downstream"] = nodes["bodyId"].map(down).astype("Int64")
    nodes["in_literature_edge"] = nodes["bodyId"].isin(lit_ids)
    nodes = assign_nt(nodes, cfg.signs)

    chem = source.edges_among(ids, cfg.min_synapses).copy()
    chem["kind"] = "chemical"
    chem["source"] = "connectome"
    chem["citation"] = None
    lit_edges = lit.assign(weight=pd.NA, source="literature")
    edges = pd.concat([chem, lit_edges], ignore_index=True)

    pre = nodes.set_index("bodyId")
    edges["type_pre"] = edges["bodyId_pre"].map(pre["type"])
    edges["type_post"] = edges["bodyId_post"].map(pre["type"])
    is_chem = edges["kind"] == "chemical"
    for col in ("nt", "nt_source", "nt_confidence", "sign", "sign_basis"):
        edges[col] = edges["bodyId_pre"].map(pre[col]).where(is_chem, None)
    # Chemical edges inherit the presynaptic neuron's NT citation when it was overridden.
    nt_cit = edges["bodyId_pre"].map(pre["nt_citation"])
    edges["citation"] = edges["citation"].where(edges["citation"].notna(), nt_cit.where(is_chem))
    edges["weight"] = edges["weight"].astype("Int64")
    edges["sign"] = edges["sign"].astype("Int64")
    edges = edges[EDGE_COLS].sort_values(["kind", "bodyId_pre", "bodyId_post"])
    edges = edges.reset_index(drop=True)
    return nodes.sort_values("bodyId").reset_index(drop=True), edges
