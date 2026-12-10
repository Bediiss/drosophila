"""Neurotransmitter (NT) annotations: comparing the dataset's NT columns.

MaleCNS v1.0 carries three NT labels per neuron:
  predictedNt          per-neuron prediction from an image classifier on presynaptic sites
  celltypePredictedNt  the same prediction pooled over the neuron's cell type
  consensusNt          celltypePredictedNt, overridden where experimental ground truth exists;
                       octopamine and serotonin are always "unclear". The dataset authors
                       recommend it for most analyses.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

import pandas as pd

NT_LABEL_COLUMNS = ["predictedNt", "celltypePredictedNt", "consensusNt"]
NT_CONFIDENCE_COLUMNS = ["predictedNtConfidence", "celltypePredictedNtConfidence"]
UNCLEAR = "unclear"


def column_agreement(neurons: pd.DataFrame, cols: Sequence[str] = NT_LABEL_COLUMNS) -> pd.DataFrame:
    """Fraction of neurons on which each pair of label columns gives the same NT.

    Missing values count as the label "missing", so two missing values agree.
    """
    rows = []
    for a, b in combinations(cols, 2):
        same = neurons[a].fillna("missing") == neurons[b].fillna("missing")
        rows.append({"column_a": a, "column_b": b, "agree": same.mean(), "n": len(neurons)})
    return pd.DataFrame(rows)


def synapses_by_label(
    conn: pd.DataFrame, neurons: pd.DataFrame, partner_col: str, label_col: str
) -> pd.DataFrame:
    """Total synapses of `conn` grouped by a label of the partner neuron.

    conn: connections with `partner_col` (a bodyId column) and `weight`.
    neurons: one row per neuron with `bodyId` and `label_col`.
    Returns columns: <label_col>, synapses, frac. Unlabelled partners get "missing".
    """
    labels = neurons.drop_duplicates("bodyId").set_index("bodyId")[label_col]
    lab = conn[partner_col].map(labels).fillna("missing")
    out = conn["weight"].groupby(lab).sum().rename("synapses").sort_values(ascending=False)
    out = out.reset_index().rename(columns={partner_col: label_col, "index": label_col})
    out.columns = [label_col, "synapses"]
    out["frac"] = out["synapses"] / out["synapses"].sum()
    return out
