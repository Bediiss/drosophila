"""On-disk cache of neuPrint query results, as Parquet under data/cache/.

Cache files are keyed by dataset and a caller-chosen name, so a dataset version bump never
serves stale results. Delete the file (or pass refresh=True) to re-query.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from drosophila.connectome.neuprint_client import DATASET

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CACHE_DIR = REPO_ROOT / "data" / "cache"

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def cache_path(name: str, dataset: str = DATASET, cache_dir: Path = DEFAULT_CACHE_DIR) -> Path:
    return cache_dir / _SAFE.sub("_", dataset) / f"{_SAFE.sub('_', name)}.parquet"


def cached_frame(
    name: str,
    fetch: Callable[[], pd.DataFrame],
    *,
    dataset: str = DATASET,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    refresh: bool = False,
) -> pd.DataFrame:
    """Return the cached DataFrame for `name`, calling `fetch()` and saving it on a miss."""
    path = cache_path(name, dataset, cache_dir)
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    df = fetch()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df
