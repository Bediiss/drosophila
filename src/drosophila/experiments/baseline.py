"""Build the frozen M2 baseline model from configs/m2_baseline.yaml (owner, 2026-12-15).

One place that turns the frozen config into a circuit, an encoder and the GF readout, so later
milestones (M3 runner, M4 body) use exactly the validated model.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from drosophila.connectome.cache import REPO_ROOT
from drosophila.experiments.loom import Circuit, gf_readout, indegree_norm
from drosophila.sim.encoder import LoomEncoder
from drosophila.sim.lif import Background, LIFParams

BASELINE_CONFIG = REPO_ROOT / "configs" / "m2_baseline.yaml"


@dataclass
class Baseline:
    config: dict
    circuit: Circuit
    encoder: LoomEncoder
    v_th_mv: dict[int, float]
    background: Background | None  # the GF's own noise (no interneuron background)

    def run_kwargs(self) -> dict:
        """Keyword arguments for experiments.loom.run_loom."""
        return {"background": self.background, "v_th_mv": self.v_th_mv}


def load_baseline(path: str | Path = BASELINE_CONFIG) -> Baseline:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if cfg.get("background"):
        raise ValueError("the frozen M2 baseline has no interneuron background")
    sub = REPO_ROOT / cfg["subgraph_dir"]
    nodes = pd.read_parquet(sub / "nodes.parquet")
    edges = pd.read_parquet(sub / "edges.parquet")
    params = LIFParams().with_w_syn(float(cfg["neuron"]["w_syn_mv"]))
    fixed = {(f["pre"], f["post"]): float(f["mv"]) for f in cfg.get("fixed_chemical_mv", [])}
    circ = Circuit.from_tables(
        nodes,
        edges,
        params,
        electrical_kick_mv=float(cfg["electrical_kick_mv"]),
        norm=indegree_norm(cfg["norm"]["n_ref"], cfg["norm"]["n0"]),
        fixed_chemical_mv=fixed or None,
    )
    e = cfg["encoder"]
    enc = LoomEncoder(
        float(e["gain_lc4_hz"]), float(e["gain_lplc2_hz"]), inverse_filter=e["inverse_filter"]
    )
    th, bg = gf_readout(circ, cfg["gf_readout"]["dv_th_mv"], cfg["gf_readout"]["sigma_mv"])
    return Baseline(cfg, circ, enc, th, bg)
