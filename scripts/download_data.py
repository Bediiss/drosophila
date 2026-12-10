"""Download MaleCNS v1.0 flat-connectome files (pinned versions, MD5-verified).

Groups (see configs/male-cns-v1.0-manifest.json):
  core              (~1.9 GB, default) body annotations, neurotransmitters, body stats,
                    and the full connection-weights graph
  weights-variants  (~1.0 GB) the "-significant-only" and "-traced-only" weight tables
  synapses          (~28 GB) per-synapse tables: partners, points, per-T-bar NT predictions

Files go to data/raw/male-cns-v1.0/ (gitignored). Valid existing files are skipped.

Usage:
  uv run python scripts/download_data.py --dry-run
  uv run python scripts/download_data.py                 # core
  uv run python scripts/download_data.py --group core --group synapses
"""

from __future__ import annotations

import argparse
import sys
import time

from drosophila.connectome.cache import REPO_ROOT
from drosophila.connectome.download import download, is_valid, load_manifest

MANIFEST = REPO_ROOT / "configs" / "male-cns-v1.0-manifest.json"
DEST = REPO_ROOT / "data" / "raw" / "male-cns-v1.0"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--group", action="append", help="file group (repeatable; default: core)")
    parser.add_argument("--dry-run", action="store_true", help="list files and sizes only")
    args = parser.parse_args()

    manifest = load_manifest(MANIFEST)
    files = manifest.select(args.group or ["core"])
    total = sum(f.size for f in files)
    print(f"{manifest.dataset}: {len(files)} files, {total / 1e9:.2f} GB -> {DEST}")
    for f in files:
        print(f"  [{f.group}] {f.name}  {f.size / 1e6:,.0f} MB  generation {f.generation}")
    if args.dry_run:
        return 0

    for f in files:
        start = time.monotonic()
        last = [0.0]

        def progress(done: int, size: int, start=start, last=last, name=f.name) -> None:
            now = time.monotonic()
            if now - last[0] >= 5 or done == size:
                last[0] = now
                rate = done / max(now - start, 1e-6) / 1e6
                print(f"    {name}: {done / size:6.1%}  {rate:5.1f} MB/s", flush=True)

        target = DEST / f.name
        if is_valid(target, f):
            print(f"  ok (already valid): {f.name}")
            continue
        print(f"  downloading {f.name}", flush=True)
        download(manifest.bucket, f, DEST, progress=progress)
        print(f"  ok (md5 verified): {f.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
