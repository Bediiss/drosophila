"""M0 task 6: extract a signed subgraph from neuPrint, save it to Parquet and plot it.

Outputs, in the config's output_dir (under data/, never committed):
  nodes.parquet   one row per neuron: identity, hop, NT, sign and provenance
  edges.parquet   one row per connection: chemical (connectome) or electrical (literature),
                  with weight, sign, `source` and citation
  meta.json       config, dataset, server version, query time, git commit, counts
  subgraph.png    type-level plot

Usage: uv run python scripts/extract_subgraph.py [configs/escape_subgraph.yaml]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from drosophila.connectome.cache import REPO_ROOT
from drosophila.connectome.neuprint_client import SERVER, get_client
from drosophila.connectome.plot import plot_type_graph
from drosophila.connectome.subgraph import NeuprintSource, extract, load_config

DEFAULT_CONFIG = REPO_ROOT / "configs" / "escape_subgraph.yaml"


def git_state() -> dict:
    def run(*args):
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout

    return {"commit": run("rev-parse", "HEAD").strip(), "dirty": bool(run("status", "--porcelain"))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", nargs="?", default=str(DEFAULT_CONFIG))
    parser.add_argument(
        "--plot-only", action="store_true", help="re-plot the saved tables without querying"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    out = REPO_ROOT / cfg.output_dir
    if args.plot_only:
        nodes = pd.read_parquet(out / "nodes.parquet")
        edges = pd.read_parquet(out / "edges.parquet")
        print(f"wrote {plot(cfg, nodes, edges, out).relative_to(REPO_ROOT)}")
        return 0

    client = get_client(cfg.dataset)
    source = NeuprintSource(
        client, extra_neuron_cols=[cfg.signs.label_column, cfg.signs.confidence_column]
    )
    queried = datetime.now(UTC).isoformat(timespec="seconds")
    nodes, edges = extract(source, cfg)

    out.mkdir(parents=True, exist_ok=True)
    nodes.to_parquet(out / "nodes.parquet")
    edges.to_parquet(out / "edges.parquet")

    chem = edges[edges["kind"] == "chemical"]
    counts = {
        "neurons": len(nodes),
        "cell_types": int(nodes["type"].nunique()),
        "upstream_hop1": int((nodes["hop_upstream"] == 1).sum()),
        "downstream_by_hop": {
            int(h): int(c) for h, c in nodes["hop_downstream"].value_counts().sort_index().items()
        },
        "chemical_edges": len(chem),
        "chemical_synapses": int(chem["weight"].sum()),
        "literature_edges": int((edges["source"] == "literature").sum()),
        "chemical_edges_by_sign": {int(k): int(v) for k, v in chem["sign"].value_counts().items()},
        "chemical_edges_by_sign_basis": chem["sign_basis"].value_counts().to_dict(),
    }
    meta = {
        "config_path": str(args.config),
        "config": asdict(cfg),
        "server": SERVER,
        "server_version": client.fetch_version(),
        "queried_utc": queried,
        "git": git_state(),
        "counts": counts,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

    png = plot(cfg, nodes, edges, out)

    print(json.dumps(counts, indent=2))
    print(f"\nwrote {out.relative_to(REPO_ROOT)}: nodes.parquet, edges.parquet, meta.json, "
          f"{png.name}")  # fmt: skip
    return 0


def plot(cfg, nodes: pd.DataFrame, edges: pd.DataFrame, out: Path) -> Path:
    caption = (
        f"{cfg.dataset}. Chemical connections with ≥{cfg.min_synapses} synapses, summed per cell "
        "type; line width ∝ √synapses; sign from the presynaptic neuron's consensusNt "
        "(glutamate = −1 is an assumption). Dashed: electrical synapses added from literature "
        "(not in the EM connectome). Node label: type (neurons). Showing the top types per "
        "column; reciprocal partners are shown as inputs. Full tables: nodes/edges.parquet."
    )
    return plot_type_graph(
        nodes, edges, out / "subgraph.png",
        title=f"Escape subgraph around {', '.join(cfg.seed_types)}: strongest cell types per hop",
        caption=caption,
    )  # fmt: skip


if __name__ == "__main__":
    sys.exit(main())
