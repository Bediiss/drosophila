"""neuPrint access for the MaleCNS connectome.

The token is read from the environment, never from a file in the repo.
"""

from __future__ import annotations

import os

from neuprint import Client

SERVER = "https://neuprint.janelia.org"
DATASET = "male-cns:v1.0"
TOKEN_ENV_VAR = "NEUPRINT_APPLICATION_CREDENTIALS"


class MissingTokenError(RuntimeError):
    """Raised when the neuPrint API token is not set in the environment."""


def get_token() -> str:
    token = os.environ.get(TOKEN_ENV_VAR, "").strip()
    if not token:
        raise MissingTokenError(
            f"{TOKEN_ENV_VAR} is not set. Log in at {SERVER}, copy the API token from your "
            f"account page, and set it as the environment variable {TOKEN_ENV_VAR}. "
            "Restart your shell or editor afterwards so the variable is visible."
        )
    return token


def get_client(dataset: str = DATASET) -> Client:
    """Return a neuPrint client pinned to `dataset` (default: MaleCNS v1.0)."""
    return Client(SERVER, dataset=dataset, token=get_token(), progress=False)
