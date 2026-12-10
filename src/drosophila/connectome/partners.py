"""Summaries of a neuron's synaptic partners, grouped by cell type.

Pure pandas: these functions take query results as DataFrames and never talk to neuPrint,
so they can be tested offline.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import pandas as pd

UNTYPED = "(untyped)"


def summarize_partner_types(
    conn: pd.DataFrame,
    partners: pd.DataFrame,
    focal_labels: Mapping[int, str],
    *,
    direction: str = "upstream",
) -> pd.DataFrame:
    """Rank partner cell types by synapse count with the focal neurons.

    conn: one row per (bodyId_pre, bodyId_post) with a `weight` column (synapse count).
    partners: one row per partner neuron with `bodyId`, `type` and optionally `somaSide`,
        `superclass`, `class`.
    focal_labels: focal bodyId -> label, e.g. {10001: "GF_R", 10010: "GF_L"}.
    direction: "upstream" (partners are presynaptic) or "downstream" (postsynaptic).

    Returns one row per partner type, sorted by total synapses, with columns: rank, type,
    n_neurons, syn_total, frac (of all synapses in `conn`), syn_<label> per focal neuron,
    n_side_<side> per partner soma side, and the most common superclass/class.
    """
    if direction == "upstream":
        partner_col, focal_col = "bodyId_pre", "bodyId_post"
    elif direction == "downstream":
        partner_col, focal_col = "bodyId_post", "bodyId_pre"
    else:
        raise ValueError(f"direction must be 'upstream' or 'downstream', got {direction!r}")

    edges = conn[conn[focal_col].isin(focal_labels.keys())]
    edges = edges.groupby([partner_col, focal_col], as_index=False)["weight"].sum()

    meta = partners.drop_duplicates("bodyId").set_index("bodyId")
    edges = edges.join(meta, on=partner_col)
    edges["type"] = edges["type"].fillna(UNTYPED)
    edges["focal"] = edges[focal_col].map(focal_labels)

    per_focal = edges.pivot_table(
        index="type", columns="focal", values="weight", aggfunc="sum", fill_value=0
    )
    per_focal = per_focal.reindex(columns=list(dict.fromkeys(focal_labels.values())), fill_value=0)
    per_focal.columns = [f"syn_{c}" for c in per_focal.columns]

    by_type = edges.groupby("type")
    out = pd.DataFrame(
        {
            "n_neurons": by_type[partner_col].nunique(),
            "syn_total": by_type["weight"].sum(),
        }
    )
    out["frac"] = out["syn_total"] / edges["weight"].sum()
    out = out.join(per_focal)

    if "somaSide" in edges:
        neurons = edges.drop_duplicates(partner_col)
        sides = neurons["somaSide"].fillna("NA").replace("", "NA")
        side_counts = pd.crosstab(neurons["type"], sides)
        side_counts.columns = [f"n_side_{s}" for s in side_counts.columns]
        out = out.join(side_counts).fillna({c: 0 for c in side_counts.columns})
        out[side_counts.columns] = out[side_counts.columns].astype(int)

    for col in ("superclass", "class", "subclass"):
        if col in edges:
            out[col] = by_type[col].agg(_mode)

    out = out.sort_values(["syn_total", "n_neurons"], ascending=[False, False]).reset_index()
    out.insert(0, "rank", range(1, len(out) + 1))
    return out


def threshold_table(weights: pd.Series, thresholds: Iterable[int]) -> pd.DataFrame:
    """How many connections and synapses survive a minimum synapse count per connection.

    weights: synapse count of each neuron-to-neuron connection.
    """
    total_syn = weights.sum()
    rows = []
    for t in thresholds:
        kept = weights[weights >= t]
        rows.append(
            {
                "min_synapses": t,
                "connections": len(kept),
                "frac_connections": len(kept) / len(weights) if len(weights) else 0.0,
                "frac_synapses": kept.sum() / total_syn if total_syn else 0.0,
            }
        )
    return pd.DataFrame(rows)


def roi_weight(roi_info: Mapping[str, Mapping[str, int]] | None, rois: Iterable[str]) -> int:
    """Synapses of one connection that lie in `rois`.

    roi_info: neuPrint's per-connection `conn_roiInfo`, e.g. {"LTct": {"pre": 3, "post": 3}}.
    Counts `post` (postsynaptic sites), which is what neuPrint's connection weight counts.
    Pass only non-overlapping (primary) ROIs, or synapses will be counted twice.
    """
    if not roi_info:
        return 0
    rois = set(rois)
    return sum(int(v.get("post", 0)) for roi, v in roi_info.items() if roi in rois)


def _mode(s: pd.Series):
    s = s.dropna()
    return s.mode().iloc[0] if len(s) else None
