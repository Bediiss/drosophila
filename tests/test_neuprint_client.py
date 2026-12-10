import pytest

from drosophila.connectome import neuprint_client as npc


def test_missing_token_raises_clear_error(monkeypatch):
    monkeypatch.delenv(npc.TOKEN_ENV_VAR, raising=False)
    with pytest.raises(npc.MissingTokenError, match=npc.TOKEN_ENV_VAR):
        npc.get_client()


def test_blank_token_counts_as_missing(monkeypatch):
    monkeypatch.setenv(npc.TOKEN_ENV_VAR, "   ")
    with pytest.raises(npc.MissingTokenError):
        npc.get_token()


def test_dataset_is_pinned():
    assert npc.DATASET == "male-cns:v1.0"


@pytest.mark.network
def test_live_client_reaches_dataset():
    client = npc.get_client()
    assert npc.DATASET in client.fetch_datasets()
