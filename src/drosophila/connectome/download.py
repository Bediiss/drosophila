"""Download the MaleCNS flat-connectome files listed in a pinned manifest, with MD5 checks.

The manifest (configs/male-cns-v1.0-manifest.json) records each file's GCS object name,
generation, size and MD5 as listed by Google Cloud Storage. Downloading by generation pins
the exact object version: if the bucket is ever re-uploaded, the download fails instead of
silently fetching different data.

Standard library only (urllib, hashlib): no gsutil or cloud SDK needed.
"""

from __future__ import annotations

import base64
import hashlib
import json
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

CHUNK = 8 * 1024 * 1024
GCS_MEDIA = "https://storage.googleapis.com/download/storage/v1/b/{bucket}/o/{obj}"


@dataclass(frozen=True)
class ManifestFile:
    name: str
    object: str
    group: str
    size: int
    md5_base64: str
    generation: str


@dataclass(frozen=True)
class Manifest:
    dataset: str
    bucket: str
    files: list[ManifestFile]

    def select(self, groups: Iterable[str]) -> list[ManifestFile]:
        groups = set(groups)
        unknown = groups - {f.group for f in self.files}
        if unknown:
            raise ValueError(f"unknown group(s): {sorted(unknown)}")
        return [f for f in self.files if f.group in groups]


def load_manifest(path: str | Path) -> Manifest:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    files = [
        ManifestFile(
            name=f["name"],
            object=f["object"],
            group=f["group"],
            size=int(f["size"]),
            md5_base64=f["md5_base64"],
            generation=str(f["generation"]),
        )
        for f in raw["files"]
    ]
    names = [f.name for f in files]
    if len(names) != len(set(names)):
        raise ValueError("duplicate file names in manifest")
    return Manifest(dataset=raw["dataset"], bucket=raw["bucket"], files=files)


def media_url(bucket: str, f: ManifestFile) -> str:
    """URL for one exact object generation (public bucket, no auth)."""
    obj = urllib.parse.quote(f.object, safe="")
    return GCS_MEDIA.format(bucket=bucket, obj=obj) + f"?generation={f.generation}&alt=media"


def md5_base64_of(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK):
            h.update(chunk)
    return base64.b64encode(h.digest()).decode("ascii")


def is_valid(path: Path, f: ManifestFile) -> bool:
    """True if `path` exists with the manifest's size and MD5."""
    return path.exists() and path.stat().st_size == f.size and md5_base64_of(path) == f.md5_base64


def download(
    bucket: str,
    f: ManifestFile,
    dest_dir: Path,
    *,
    opener: Callable[[str], object] = urllib.request.urlopen,
    progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Download one file to dest_dir, verify size and MD5, and return its path.

    Writes to a .part file and renames only after verification, so an interrupted or
    corrupted download never looks like a valid file. Skips the download if a valid copy
    already exists.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / f.name
    if is_valid(target, f):
        return target

    part = target.with_name(target.name + ".part")
    h = hashlib.md5()
    done = 0
    with opener(media_url(bucket, f)) as resp, part.open("wb") as out:
        while chunk := resp.read(CHUNK):
            out.write(chunk)
            h.update(chunk)
            done += len(chunk)
            if progress:
                progress(done, f.size)

    got = base64.b64encode(h.digest()).decode("ascii")
    if done != f.size or got != f.md5_base64:
        part.unlink(missing_ok=True)
        raise OSError(
            f"{f.name}: verification failed (size {done} vs {f.size}, md5 {got} vs {f.md5_base64})"
        )
    part.replace(target)
    return target
