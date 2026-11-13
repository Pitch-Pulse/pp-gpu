"""Fixtures.

Contract tests run against the in-process mock server by default. To run them against a real
server (a real engine on the GPU box), set:

    PP_GPU_BASE_URL=http://host:port PP_GPU_TEST_MODEL_KEY=... PP_GPU_TEST_ADMIN_KEY=...

Tests for features the server does not report in /v1/info are skipped.
"""

import os
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from pp_gpu.common.settings import Settings
from pp_gpu.mock.app import build_app

MODEL_KEY = os.environ.get("PP_GPU_TEST_MODEL_KEY", "test-model-key")
ADMIN_KEY = os.environ.get("PP_GPU_TEST_ADMIN_KEY", "test-admin-key")


def _wait_ready(client: httpx.Client, timeout_s: float = 600) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if client.get("/readyz").status_code == 200:
            return
        time.sleep(0.05)
    raise RuntimeError("server did not become ready")


@pytest.fixture(scope="session")
def client():
    base_url = os.environ.get("PP_GPU_BASE_URL")
    if base_url:
        with httpx.Client(base_url=base_url, timeout=120) as c:
            _wait_ready(c)
            yield c
        return
    settings = Settings(model_api_key=MODEL_KEY, admin_api_key=ADMIN_KEY, _env_file=None)
    with TestClient(build_app(settings)) as c:
        _wait_ready(c, timeout_s=10)
        yield c


@pytest.fixture(scope="session")
def is_mock() -> bool:
    return not os.environ.get("PP_GPU_BASE_URL")


@pytest.fixture(scope="session")
def auth() -> dict[str, str]:
    return {"Authorization": f"Bearer {MODEL_KEY}"}


@pytest.fixture(scope="session")
def admin() -> dict[str, str]:
    return {"Authorization": f"Bearer {ADMIN_KEY}"}


@pytest.fixture(scope="session")
def info(client, auth) -> dict:
    response = client.get("/v1/info", headers=auth)
    assert response.status_code == 200, response.text
    return response.json()


@pytest.fixture
def require(info):
    def _require(feature: str) -> None:
        if feature not in info["features"]:
            pytest.skip(f"server does not provide '{feature}'")

    return _require
