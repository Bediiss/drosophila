"""Verify neuPrint access to MaleCNS v1.0 and fetch the Giant Fiber (DNp01).

Prints the dataset string, server version and query date, the DNp01 neurons (we expect a
left and a right one), and the neuron annotation columns as a head start for M0 task 5.

Usage: uv run python scripts/check_neuprint.py [--refresh]
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime

import pandas as pd
from neuprint import NeuronCriteria as NC
from neuprint import fetch_neurons

from drosophila.connectome.cache import cache_path, cached_frame
from drosophila.connectome.neuprint_client import DATASET, SERVER, get_client

GF_TYPE = "DNp01"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refresh", action="store_true", help="ignore the cache and re-query")
    args = parser.parse_args()

    client = get_client()

    datasets = client.fetch_datasets()
    if DATASET not in datasets:
        print(f"ERROR: {DATASET!r} not on {SERVER}. Available: {sorted(datasets)}")
        return 1

    print(f"server         : {SERVER}")
    print(f"server version : {client.fetch_version()}")
    print(f"dataset        : {DATASET}")
    print(f"query date     : {datetime.now(UTC).isoformat(timespec='seconds')}")
    print()

    neurons = cached_frame(
        f"neurons_type={GF_TYPE}",
        lambda: fetch_neurons(NC(type=GF_TYPE), client=client)[0],
        refresh=args.refresh,
    )
    print(f"{GF_TYPE} neurons: {len(neurons)} (cache: {cache_path(f'neurons_type={GF_TYPE}')})")
    show = [c for c in ["bodyId", "type", "instance", "somaSide", "status"] if c in neurons]
    print(neurons[show].to_string(index=False))
    print()

    if len(neurons) != 2:
        print(f"WARNING: expected 2 {GF_TYPE} neurons (left + right), got {len(neurons)}")

    print(f"Neuron annotation columns ({len(neurons.columns)}):")
    with pd.option_context("display.max_rows", None, "display.width", 120):
        print(neurons.dtypes.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
