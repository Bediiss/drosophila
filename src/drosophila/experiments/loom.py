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
        fixed_chemical_mv=None,
    ):
        params = params or LIFParams()
        built = from_subgraph(
            nodes,
            edges,
            params,
            gap_coupling=gap_coupling,
            electrical_kick_mv=electrical_kick_mv,
            norm=norm,
            fixed_chemical_mv=fixed_chemical_mv,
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


# Background input (ADR 0006) goes to central interneurons only.
BACKGROUND_SUPERCLASSES = (
    "cb_intrinsic",
    "vnc_intrinsic",
    "ascending_neuron",
    "descending_neuron",
    "visual_centrifugal",
)


def background_targets(circuit: Circuit, nodes: pd.DataFrame) -> list[int]:
    """Network indices that get the background current (ADR 0006): central interneurons
    (superclasses above, plus untyped orphan fragments), never the GF, LC4/LPLC2 (encoder-
    driven), sensory neurons, or motor/efferent outputs (TTMn, PSI, DLMn and other MNs)."""
    sc = nodes.set_index("bodyId")["superclass"].reindex(circuit.built.ids)
    typ = nodes.set_index("bodyId")["type"].reindex(circuit.built.ids)
    keep = (sc.isin(BACKGROUND_SUPERCLASSES) | (sc.isna() & typ.isna())) & (typ != GF_TYPE)
    return [int(i) for i in np.nonzero(keep.to_numpy())[0]]


def gf_readout(circuit: Circuit, dv_th_mv: float, sigma_mv: float):
    """GF spike readout (ADR 0007): a GF-specific threshold dv_th_mv above rest and a GF-only
    OU noise current (mean 0, free-membrane SD sigma_mv, tau 5 ms). Returns (v_th_mv dict,
    Background or None) for run_loom."""
    from drosophila.sim.lif import Background

    gf = circuit.idx(GF_TYPE)
    th = {i: circuit.params.v_0 + float(dv_th_mv) for i in gf}
    bg = Background(tuple(gf), 0.0, float(sigma_mv)) if sigma_mv > 0 else None
    return th, bg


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
    background=None,
    v_th_mv: dict[int, float] | None = None,
) -> LoomRun:
    """Drive every LC4 and LPLC2 neuron with the encoder's rate for this loom.

    All neurons of a type get the same rate (a frontal loom seen by the whole population:
    a simplification, since LC4 and LPLC2 are retinotopic).
    background: optional sim.lif.Background (or several) for central interneurons
        (ADR 0006) and/or the GF's own noise (ADR 0007).
    v_th_mv: optional per-neuron thresholds, e.g. from gf_readout (ADR 0007).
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
        background=background,
        v_th_mv=v_th_mv,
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
