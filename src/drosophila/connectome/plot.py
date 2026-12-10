"""Type-level plot of an extracted subgraph (headless; matplotlib Agg backend)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

EXCITATORY = "#257de0"  # diverging pair: blue (+) / red (-), gray for 0
INHIBITORY = "#ec4647"
ZERO = "#9c9c9c"
ELECTRICAL = "#191919"
TEXT = "#191919"
TEXT_2 = "#666666"
LAYER_TITLES = {-1: "Inputs (hop 1)", 0: "Seed", 1: "Outputs (hop 1)", 2: "Outputs (hop 2)"}


def node_layers(nodes: pd.DataFrame) -> pd.Series:
    """Column per neuron: -1 upstream, 0 seed, 1/2 downstream hop.

    Reciprocal partners go upstream, since that is how they first reach the seed, except
    neurons on a literature (electrical) edge that are also downstream (e.g. PSI): their
    role in the circuit is as an output.
    """
    layer = pd.Series(np.nan, index=nodes.index)
    down = nodes["hop_downstream"].notna()
    layer[down] = nodes.loc[down, "hop_downstream"].astype(float)
    output_role = nodes["in_literature_edge"] & down
    layer[(nodes["hop_upstream"] == 1) & ~output_role] = -1
    layer[nodes["is_seed"]] = 0
    return layer


def type_graph(nodes: pd.DataFrame, edges: pd.DataFrame, top_per_layer: int = 12):
    """Aggregate to (layer, type) nodes and edges between adjacent layers.

    Returns (tnodes, tedges). tnodes: layer, type, n_neurons, syn (synapses on the edges
    shown). tedges: pre/post (layer, type) keys, kind, sign, weight.
    """
    n = nodes.assign(layer=node_layers(nodes)).dropna(subset=["layer"])
    n["layer"] = n["layer"].astype(int)
    n["type"] = n["type"].fillna("(untyped)")
    key = n.set_index("bodyId")[["layer", "type"]]

    e = edges.drop(columns=["type_pre", "type_post"], errors="ignore")
    e = e.join(key.add_suffix("_pre"), on="bodyId_pre").join(
        key.add_suffix("_post"), on="bodyId_post"
    )
    e = e.dropna(subset=["layer_pre", "layer_post"])
    adjacent = (e["layer_post"] - e["layer_pre"] == 1) | (e["kind"] != "chemical")
    e = e[adjacent & (e["layer_pre"] != e["layer_post"])]
    e = e.assign(weight=e["weight"].astype("Float64").fillna(0))
    te = (
        e.groupby(["layer_pre", "type_pre", "layer_post", "type_post", "kind"], dropna=False)
        .agg(weight=("weight", "sum"), sign=("sign", "first"))
        .reset_index()
    )

    # Rank types within each layer by synapses on the edges drawn; literature types always kept.
    lit_types = set(n.loc[n["in_literature_edge"], "type"])
    syn_out = te.groupby(["layer_pre", "type_pre"])["weight"].sum()
    syn_in = te.groupby(["layer_post", "type_post"])["weight"].sum()
    tn = n.groupby(["layer", "type"]).agg(n_neurons=("bodyId", "nunique")).reset_index()
    tn["syn"] = [
        syn_out.get((lay, t), 0) + syn_in.get((lay, t), 0)
        for lay, t in zip(tn["layer"], tn["type"], strict=True)
    ]
    tn["keep"] = tn["type"].isin(lit_types) | (tn["layer"] == 0)
    tn = tn.sort_values(["layer", "syn"], ascending=[True, False])
    tn["rank"] = tn.groupby("layer").cumcount()
    tn = tn[tn["keep"] | (tn["rank"] < top_per_layer)].drop(columns=["keep", "rank"])

    kept = set(zip(tn["layer"], tn["type"], strict=True))
    te = te[
        [
            (a, b) in kept and (c, d) in kept
            for a, b, c, d in zip(
                te["layer_pre"], te["type_pre"], te["layer_post"], te["type_post"], strict=True
            )
        ]  # fmt: skip
    ]
    return tn.reset_index(drop=True), te.reset_index(drop=True)


def plot_type_graph(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    path: str | Path,
    *,
    title: str,
    caption: str,
    top_per_layer: int = 12,
) -> Path:
    tn, te = type_graph(nodes, edges, top_per_layer)
    layers = sorted(tn["layer"].unique())
    pos = {}
    for lay in layers:
        col = tn[tn["layer"] == lay]
        ys = np.linspace(1, 0, len(col) + 2)[1:-1] if len(col) > 1 else [0.5]
        for (_, r), y in zip(col.iterrows(), ys, strict=True):
            pos[(lay, r["type"])] = (lay, y)

    fig, ax = plt.subplots(figsize=(12, 8), dpi=150)
    fig.patch.set_facecolor("white")
    wmax = max(float(te.loc[te["kind"] == "chemical", "weight"].max() or 1), 1.0)

    for _, r in te.sort_values("weight").iterrows():
        (x0, y0) = pos[(r["layer_pre"], r["type_pre"])]
        (x1, y1) = pos[(r["layer_post"], r["type_post"])]
        if r["kind"] == "chemical":
            s = r["sign"]
            color = EXCITATORY if s == 1 else INHIBITORY if s == -1 else ZERO
            lw = 0.5 + 5.5 * np.sqrt(float(r["weight"]) / wmax)
            ax.plot([x0, x1], [y0, y1], color=color, lw=lw, alpha=0.55, solid_capstyle="round",
                    zorder=1)  # fmt: skip
        else:
            ax.plot([x0, x1], [y0, y1], color=ELECTRICAL, lw=2, ls=(0, (4, 2)), zorder=2)

    nmax = max(int(tn["n_neurons"].max()), 1)
    for _, r in tn.iterrows():
        x, y = pos[(r["layer"], r["type"])]
        size = 40 + 260 * np.sqrt(r["n_neurons"] / nmax)
        ax.scatter([x], [y], s=size, color="white", edgecolor=TEXT, lw=1.2, zorder=3)
        ha, dx = ("right", -0.06) if r["layer"] < 0 else ("left", 0.06)
        if r["layer"] == 0:
            ha, dx = "center", 0
        ax.text(x + dx, y + (0.035 if r["layer"] == 0 else 0), f"{r['type']} ({r['n_neurons']})",
                ha=ha, va="bottom" if r["layer"] == 0 else "center", fontsize=8, color=TEXT,
                zorder=4, bbox={"fc": "white", "ec": "none", "alpha": 0.85, "pad": 1})  # fmt: skip

    for lay in layers:
        ax.text(lay, 1.04, LAYER_TITLES.get(lay, f"hop {lay}"), ha="center", fontsize=10,
                color=TEXT_2, weight="bold")  # fmt: skip

    legend = [
        Line2D([], [], color=EXCITATORY, lw=3, label="Chemical, excitatory (+1)"),
        Line2D([], [], color=INHIBITORY, lw=3, label="Chemical, inhibitory (−1)"),
        Line2D([], [], color=ZERO, lw=3, label="Chemical, sign 0 (modulatory/unclear)"),
        Line2D([], [], color=ELECTRICAL, lw=2, ls=(0, (4, 2)), label="Electrical (literature)"),
    ]
    ax.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=4,
              frameon=False, fontsize=8)  # fmt: skip
    ax.set_title(title, fontsize=13, color=TEXT, loc="left", pad=24)
    fig.text(0.01, 0.01, caption, fontsize=7.5, color=TEXT_2, va="bottom", wrap=True)
    ax.set_xlim(min(layers) - 0.9, max(layers) + 0.9)
    ax.set_ylim(-0.03, 1.08)
    ax.axis("off")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.12)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
