"""12.5 L9 embeddings."""

import math

import pytest

from tests.helpers import assert_error, assert_schema


@pytest.fixture(autouse=True)
def _embedding(require):
    require("embedding")


def _embed(client, auth, value):
    return client.post("/v1/embeddings", headers=auth, json={"model": "any", "input": value})


def test_single_string(client, auth, info):
    response = _embed(client, auth, "제안서의 가용성 목표는 99.9%입니다.")
    assert response.status_code == 200, response.text
    body = response.json()
    assert_schema("EmbeddingResponse", body)
    assert len(body["data"]) == 1
    vector = body["data"][0]["embedding"]
    assert len(vector) == info["limits"]["dim"]
    assert abs(math.sqrt(sum(v * v for v in vector)) - 1) < 1e-4


def test_batch_of_64_keeps_order(client, auth):
    texts = [f"조각 {i}" for i in range(64)]
    body = _embed(client, auth, texts).json()
    assert [d["index"] for d in body["data"]] == list(range(64))


def test_same_text_same_vector(client, auth):
    a = _embed(client, auth, ["같은 문장", "다른 문장", "같은 문장"]).json()["data"]
    assert a[0]["embedding"] == pytest.approx(a[2]["embedding"], abs=1e-5)


def test_65_items_is_413(client, auth):
    assert_error(_embed(client, auth, ["가"] * 65), 413, "too_large")


def test_too_long_item_is_413(client, auth, info):
    assert_error(_embed(client, auth, ["가" * (info["limits"]["max_input_chars"] + 1)]), 413)


def test_empty_list_is_400(client, auth):
    assert_error(_embed(client, auth, []), 400, "invalid_request")
