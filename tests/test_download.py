import base64
import hashlib
import io
import json

import pytest

from drosophila.connectome.cache import REPO_ROOT
from drosophila.connectome.download import (
    ManifestFile,
    download,
    is_valid,
    load_manifest,
    md5_base64_of,
    media_url,
)

PAYLOAD = b"connectome bytes " * 1000


def _md5(b: bytes) -> str:
    return base64.b64encode(hashlib.md5(b).digest()).decode()


def _file(payload=PAYLOAD, md5=None, size=None) -> ManifestFile:
    return ManifestFile(
        name="x.feather",
        object="v1.0/connectome-data/flat-connectome/x.feather",
        group="core",
        size=len(payload) if size is None else size,
        md5_base64=md5 or _md5(payload),
        generation="123",
    )


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def _opener(payload, calls):
    def open_(url):
        calls.append(url)
        return _Resp(payload)

    return open_


def test_media_url_pins_generation_and_encodes_object():
    url = media_url("flyem-male-cns", _file())
    assert url.startswith("https://storage.googleapis.com/download/storage/v1/b/flyem-male-cns/o/")
    assert "v1.0%2Fconnectome-data%2Fflat-connectome%2Fx.feather" in url
    assert url.endswith("?generation=123&alt=media")


def test_download_verifies_and_renames(tmp_path):
    calls = []
    path = download("b", _file(), tmp_path, opener=_opener(PAYLOAD, calls))
    assert path.read_bytes() == PAYLOAD
    assert not (tmp_path / "x.feather.part").exists()
    assert md5_base64_of(path) == _md5(PAYLOAD)
    assert len(calls) == 1


def test_valid_existing_file_is_skipped(tmp_path):
    (tmp_path / "x.feather").write_bytes(PAYLOAD)
    calls = []
    download("b", _file(), tmp_path, opener=_opener(PAYLOAD, calls))
    assert calls == []


def test_corrupt_download_raises_and_leaves_nothing(tmp_path):
    f = _file(md5=_md5(b"something else"))
    with pytest.raises(OSError, match="verification failed"):
        download("b", f, tmp_path, opener=_opener(PAYLOAD, []))
    assert not (tmp_path / "x.feather").exists()
    assert not (tmp_path / "x.feather.part").exists()


def test_truncated_download_raises(tmp_path):
    f = _file(size=len(PAYLOAD) + 1)
    with pytest.raises(OSError):
        download("b", f, tmp_path, opener=_opener(PAYLOAD, []))


def test_is_valid_detects_size_and_content(tmp_path):
    p = tmp_path / "x.feather"
    assert not is_valid(p, _file())
    p.write_bytes(PAYLOAD)
    assert is_valid(p, _file())
    p.write_bytes(PAYLOAD[:-1] + b"!")
    assert not is_valid(p, _file())


def test_repo_manifest_is_pinned_and_grouped():
    m = load_manifest(REPO_ROOT / "configs" / "male-cns-v1.0-manifest.json")
    assert m.dataset == "male-cns:v1.0"
    assert all(f.generation and f.md5_base64 and f.size > 0 for f in m.files)
    core = {f.name for f in m.select(["core"])}
    assert "connectome-weights-male-cns-v1.0-minconf-0.5.feather" in core
    assert sum(f.size for f in m.select(["core"])) < 2.5e9
    with pytest.raises(ValueError):
        m.select(["nope"])


def test_duplicate_names_rejected(tmp_path):
    f = {"name": "a", "object": "o", "group": "g", "size": 1, "md5_base64": "m", "generation": 1}
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"dataset": "d", "bucket": "b", "files": [f, f]}))
    with pytest.raises(ValueError, match="duplicate"):
        load_manifest(p)
