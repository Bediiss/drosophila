import pandas as pd

from drosophila.connectome.cache import cache_path, cached_frame


def test_cache_miss_fetches_then_hit_reads_disk(tmp_path):
    calls = []

    def fetch():
        calls.append(1)
        return pd.DataFrame({"bodyId": [1, 2], "type": ["DNp01", "DNp01"]})

    first = cached_frame("dnp01", fetch, cache_dir=tmp_path)
    second = cached_frame("dnp01", fetch, cache_dir=tmp_path)

    assert len(calls) == 1
    pd.testing.assert_frame_equal(first, second)


def test_refresh_refetches(tmp_path):
    calls = []

    def fetch():
        calls.append(1)
        return pd.DataFrame({"x": [len(calls)]})

    cached_frame("k", fetch, cache_dir=tmp_path)
    df = cached_frame("k", fetch, cache_dir=tmp_path, refresh=True)
    assert len(calls) == 2
    assert df["x"].iloc[0] == 2


def test_cache_path_separates_datasets_and_sanitizes(tmp_path):
    a = cache_path("type=LC4", "male-cns:v1.0", tmp_path)
    b = cache_path("type=LC4", "male-cns:v1.1", tmp_path)
    assert a != b
    assert ":" not in a.relative_to(tmp_path).as_posix()
    assert "=" not in a.name
