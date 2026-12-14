"""Build LIF networks from connection tables.

- `from_shiu_files`: Shiu et al.'s FlyWire completeness CSV + connectivity parquet (reference).
- `from_subgraph`: our M0 subgraph (nodes.parquet + edges.parquet), using the approved signs.

Weight of a chemical connection = signed synapse count × w_syn (mV), as in Shiu et al.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from drosophila.sim.lif import LIFNetwork, LIFParams


@dataclass
class BuiltNetwork:
    net: LIFNetwork
    ids: np.ndarray  # external id (FlyWire id or MaleCNS bodyId) for each index
    index: dict[int, int]  # external id -> index

    def idx(self, ids) -> list[int]:
        return [self.index[int(i)] for i in ids]


def csr_from_edges(n: int, pre, post, values, dtype=torch.float64) -> torch.Tensor:
    """(n, n) CSR tensor, rows = presynaptic. Duplicate (pre, post) pairs are summed."""
    pre = torch.as_tensor(np.asarray(pre, dtype=np.int64))
    post = torch.as_tensor(np.asarray(post, dtype=np.int64))
    vals = torch.as_tensor(np.asarray(values, dtype=np.float64)).to(dtype)
    if len(pre) and (int(pre.max()) >= n or int(post.max()) >= n or int(pre.min()) < 0):
        raise ValueError("edge index out of range")
    coo = torch.sparse_coo_tensor(torch.stack([pre, post]), vals, (n, n)).coalesce()
    return coo.to_sparse_csr()


def from_shiu_files(
    path_comp: str | Path, path_con: str | Path, params: LIFParams | None = None
) -> BuiltNetwork:
    """Network from Shiu et al.'s files, indexed exactly as their model.py does.

    Index = row order of the completeness CSV; edges use their Presynaptic_Index /
    Postsynaptic_Index and the signed count 'Excitatory x Connectivity'.
    """
    params = params or LIFParams()
    comp = pd.read_csv(path_comp, index_col=0)
    con = pd.read_parquet(
        path_con, columns=["Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"]
    )
    n = len(comp)
    w = csr_from_edges(
        n,
        con["Presynaptic_Index"].to_numpy(),
        con["Postsynaptic_Index"].to_numpy(),
        con["Excitatory x Connectivity"].to_numpy() * params.w_syn,
    )
    ids = comp.index.to_numpy(dtype=np.int64)
    return BuiltNetwork(LIFNetwork(w, params), ids, {int(b): i for i, b in enumerate(ids)})


@dataclass(frozen=True)
class InDegreeNorm:
    """In-degree weight normalisation (ADR 0005, assumption G10).

    factor(post) = n_ref / (in_degree[post] + n0). `in_degree` is each neuron's FULL-CNS
    in-degree (all incoming synapses in the connectome, never the subgraph's), indexed by
    bodyId. n_ref sets which in-degree keeps the plain w_syn per synapse; n0 is a floor so
    that low in-degree cells don't get huge weights.
    """

    in_degree: pd.Series
    n_ref: float
    n0: float = 0.0

    def factor(self, body_ids) -> pd.Series:
        ids = pd.Series(np.asarray(body_ids, dtype=np.int64))
        deg = ids.map(self.in_degree)
        if deg.isna().any():
            missing = ids[deg.isna()].unique()[:5].tolist()
            raise ValueError(f"no in-degree for {deg.isna().sum()} targets, e.g. {missing}")
        return self.n_ref / (deg.astype(np.float64) + self.n0)


def from_subgraph(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    params: LIFParams | None = None,
    *,
    gap_coupling: float | None = None,
    electrical_kick_mv: float | None = None,
    norm: InDegreeNorm | None = None,
    fixed_chemical_mv: dict[tuple[str, str], float] | None = None,
) -> BuiltNetwork:
    """Network from the M0 subgraph tables (see connectome/subgraph.py).

    Chemical edges: weight = sign × synapse count × w_syn. Sign-0 edges carry no current.
    With `norm` (ADR 0005), each weight is also multiplied by the target's
    N_ref / (N_in_full + N0), where N_in_full is its full-CNS in-degree.
    fixed_chemical_mv: {(pre_type, post_type): weight_mV} sets every chemical connection
    between those types to sign × weight_mV, whatever its synapse count and the
    normalisation: a literature-calibrated synapse (ADR 0008, e.g. PSI -> DLMn).
    Electrical edges are used only if `gap_coupling` is given (off by default; uncalibrated
    until M2). They must have source == "literature" and a citation; each becomes a symmetric
    coupling of strength `gap_coupling`.
    `electrical_kick_mv`: if given, each electrical edge also transmits spikes, pre -> post
    (the literature edge's direction), as an instant voltage jump of that size (mV).
    """
    params = params or LIFParams()
    ids = np.sort(nodes["bodyId"].astype(np.int64).unique())
    index = {int(b): i for i, b in enumerate(ids)}
    n = len(ids)

    chem = edges[edges["kind"] == "chemical"]
    signed = chem["sign"].astype("Int64").fillna(0).to_numpy(dtype=np.float64)
    counts = chem["weight"].astype("Int64").to_numpy(dtype=np.float64)
    scale = 1.0 if norm is None else norm.factor(chem["bodyId_post"]).to_numpy()
    values = signed * counts * params.w_syn * scale
    for (pre_t, post_t), w_mv in (fixed_chemical_mv or {}).items():
        m = ((chem["type_pre"] == pre_t) & (chem["type_post"] == post_t)).to_numpy()
        if not m.any():
            raise ValueError(f"no chemical {pre_t} -> {post_t} edges to fix")
        values = np.where(m, signed * float(w_mv), values)
    w = csr_from_edges(
        n,
        chem["bodyId_pre"].map(index).to_numpy(),
        chem["bodyId_post"].map(index).to_numpy(),
        values,
    )

    gap, kick = None, None
    elec = edges[edges["kind"] == "electrical"]
    if gap_coupling is not None or electrical_kick_mv is not None:
        bad = elec[(elec["source"] != "literature") | elec["citation"].isna()]
        if len(bad):
            raise ValueError(f"{len(bad)} electrical edges lack source=literature + citation")
    if electrical_kick_mv is not None:
        kick = csr_from_edges(
            n,
            elec["bodyId_pre"].map(index).to_numpy(),
            elec["bodyId_post"].map(index).to_numpy(),
            np.full(len(elec), float(electrical_kick_mv)),
        )
    if gap_coupling is not None:
        a = elec["bodyId_pre"].map(index).to_numpy()
        b = elec["bodyId_post"].map(index).to_numpy()
        pre, post = np.concatenate([a, b]), np.concatenate([b, a])
        pairs = pd.DataFrame({"pre": pre, "post": post}).drop_duplicates()
        gap = csr_from_edges(
            n, pairs["pre"], pairs["post"], np.full(len(pairs), float(gap_coupling))
        ).to_sparse_coo()

    return BuiltNetwork(LIFNetwork(w, params, gap=gap, electrical_kick=kick), ids, index)
