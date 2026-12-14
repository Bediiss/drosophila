"""Looming experiments on the escape subgraph (M2).

A loom drives LC4 and LPLC2 through the synthetic encoder. The LIF network runs. We read GF
spikes, or the GF membrane potential with GF spiking blocked, plus the spikes of downstream
neurons.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from drosophila.sim.encoder import LoomEncoder
from drosophila.sim.lif import LIFParams, SimResult
from drosophila.sim.network import BuiltNetwork, InDegreeNorm, from_subgraph
from drosophila.sim.stimulus import Loom

GF_TYPE = "DNp01"


@dataclass
class Circuit:
    """The escape subgraph as a network, with cell-type lookups."""

    built: BuiltNetwork
    types: np.ndarray  # cell type per network index
    params: LIFParams

    @classmethod
    def load(
        cls,
        subgraph_dir: str | Path,
        params: LIFParams | None = None,
        *,
        gap_coupling=None,
        electrical_kick_mv=None,
    ):
        nodes = pd.read_parquet(Path(subgraph_dir) / "nodes.parquet")
        edges = pd.read_parquet(Path(subgraph_dir) / "edges.parquet")
        return cls.from_tables(
            nodes, edges, params, gap_coupling=gap_coupling, electrical_kick_mv=electrical_kick_mv
        )

    @classmethod
    def from_tables(
        cls,
        nodes: pd.DataFrame,
        edges: pd.DataFrame,
        params: LIFParams | None = None,
        *,
        gap_coupling=None,
        electrical_kick_mv=None,
        norm=None,
    ):
        params = params or LIFParams()
        built = from_subgraph(
            nodes,
            edges,
            params,
            gap_coupling=gap_coupling,
            electrical_kick_mv=electrical_kick_mv,
            norm=norm,
        )
        types = nodes.set_index("bodyId")["type"].reindex(built.ids).to_numpy()
        return cls(built, types, params)

    def idx(self, *type_names: str) -> list[int]:
        missing = set(type_names) - set(self.types)
        if missing:
            raise ValueError(f"types not in circuit: {sorted(missing)}")
        names = set(type_names)
        return [i for i, t in enumerate(self.types) if t in names]


INDEGREE_TABLE = "data/processed/indegree_male-cns-v1.0.parquet"  # scripts/indegree_table.py


def indegree_norm(n_ref: float, n0: float, path: str | Path | None = None) -> InDegreeNorm:
    """In-degree normalisation (ADR 0005) from the full-CNS in-degree table."""
    from drosophila.connectome.cache import REPO_ROOT

    table = pd.read_parquet(Path(path) if path else REPO_ROOT / INDEGREE_TABLE)
    return InDegreeNorm(table.set_index("bodyId")["in_full"], n_ref=n_ref, n0=n0)


@dataclass
class LoomRun:
    result: SimResult
    t_ms: np.ndarray
    gf_vm: np.ndarray | None  # (n_steps, n_trials, n_gf) mV relative to rest, if recorded
    gf_idx: list[int]


def run_loom(
    circuit: Circuit,
    loom: Loom,
    encoder: LoomEncoder,
    *,
    duration_ms: float,
    n_trials: int,
    seed: int,
    silence_types: tuple[str, ...] = (),
    block_gf_spikes: bool = False,
    record_gf_vm: bool = False,
    drop_refractory_input: bool = True,
) -> LoomRun:
    """Drive every LC4 and LPLC2 neuron with the encoder's rate for this loom.

    All neurons of a type get the same rate (a frontal loom seen by the whole population:
    a simplification, since LC4 and LPLC2 are retinotopic).
    """
    p = circuit.params
    n_steps = round(duration_ms / p.dt)
    t = np.arange(n_steps) * p.dt
    rates = encoder.rates(loom, t, p.dt)
    lc4, lplc2 = circuit.idx("LC4"), circuit.idx("LPLC2")
    targets = lc4 + lplc2
    per_target = np.concatenate(
        [np.repeat(rates["LC4"][:, None], len(lc4), 1),
         np.repeat(rates["LPLC2"][:, None], len(lplc2), 1)], axis=1,
    )  # fmt: skip
    gf = circuit.idx(GF_TYPE)
    silenced = circuit.idx(*silence_types) if silence_types else []
    # A silenced LC population sends nothing, whatever it is driven with.
    res, rec = circuit.built.net.run(
        n_steps,
        n_trials=n_trials,
        seed=seed,
        poisson_targets=targets,
        poisson_rate_hz=per_target,
        silenced=silenced,
        no_spike=gf if block_gf_spikes else None,
        record_v=gf if record_gf_vm else None,
        drop_refractory_input=drop_refractory_input,
    )
    vm = None if rec is None else rec.numpy() - p.v_0
    return LoomRun(res, t, vm, gf)


def with_glutamate_sign(edges: pd.DataFrame, sign: int) -> pd.DataFrame:
    """Copy of the edge table with every glutamatergic chemical edge set to `sign`
    (sensitivity analysis for assumption C3)."""
    out = edges.copy()
    m = (out["kind"] == "chemical") & (out["nt"] == "glutamate")
    out.loc[m, "sign"] = sign
    return out


def spikes_per_trial(run: LoomRun, neuron_idx: list[int]) -> np.ndarray:
    """Number of spikes of the given neurons in each trial."""
    res = run.result
    sel = np.isin(res.neuron, neuron_idx)
    return np.bincount(res.trial[sel], minlength=res.n_trials)


def first_spike_ms(run: LoomRun, neuron_idx: list[int]) -> np.ndarray:
    """First spike time (ms) of any of the given neurons, per trial; NaN if none."""
    res = run.result
    out = np.full(res.n_trials, np.nan)
    sel = np.isin(res.neuron, neuron_idx)
    for tr, st in zip(res.trial[sel], res.step[sel], strict=True):
        t = st * res.dt
        if np.isnan(out[tr]) or t < out[tr]:
            out[tr] = t
    return out
