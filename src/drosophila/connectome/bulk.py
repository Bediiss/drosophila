"""Read the MaleCNS flat-connectome Feather files without loading them whole.

connectome-weights-*.feather has ~152 million rows (body_pre, body_post, weight), so reads go
through pyarrow.dataset with a filter pushed into the scan.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds

from drosophila.connectome.cache import REPO_ROOT

RAW_DIR = REPO_ROOT / "data" / "raw" / "male-cns-v1.0"
WEIGHTS = "connectome-weights-male-cns-v1.0-minconf-0.5.feather"
ANNOTATIONS = "body-annotations-male-cns-v1.0-minconf-0.5.feather"
NEUROTRANSMITTERS = "body-neurotransmitters-male-cns-v1.0.feather"


def read_edges(
    path: str | Path,
    *,
    pre: Iterable[int] | None = None,
    post: Iterable[int] | None = None,
) -> pd.DataFrame:
    """Edges whose body_pre is in `pre` and/or body_post is in `post` (both = AND).

    Returns columns bodyId_pre, bodyId_post, weight (neuPrint naming).
    """
    dataset = ds.dataset(str(path), format="feather")
    cond = None
    if pre is not None:
        cond = ds.field("body_pre").isin(list(map(int, pre)))
    if post is not None:
        c = ds.field("body_post").isin(list(map(int, post)))
        cond = c if cond is None else cond & c
    table = dataset.to_table(filter=cond)
    return table.to_pandas().rename(columns={"body_pre": "bodyId_pre", "body_post": "bodyId_post"})


def read_bodies(path: str | Path, body_ids: Iterable[int], id_col: str) -> pd.DataFrame:
    """Rows of a per-body table (annotations or neurotransmitters) for the given bodies."""
    dataset = ds.dataset(str(path), format="feather")
    table = dataset.to_table(filter=ds.field(id_col).isin(list(map(int, body_ids))))
    return table.to_pandas()


def compare_edge_weights(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Compare two edge lists (bodyId_pre, bodyId_post, weight) on their shared keys.

    Returns counts of edges only in a, only in b, in both, how many shared edges have equal
    weights, and the total synapses of each side.
    """
    key = ["bodyId_pre", "bodyId_post"]
    ga = a.groupby(key)["weight"].sum()
    gb = b.groupby(key)["weight"].sum()
    both = ga.index.intersection(gb.index)
    return {
        "edges_a": len(ga),
        "edges_b": len(gb),
        "only_a": len(ga.index.difference(gb.index)),
        "only_b": len(gb.index.difference(ga.index)),
        "shared": len(both),
        "shared_equal_weight": int((ga.loc[both] == gb.loc[both]).sum()),
        "synapses_a": int(ga.sum()),
        "synapses_b": int(gb.sum()),
    }
