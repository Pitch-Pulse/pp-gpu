"""12.1 rules shared by every model server."""

from openapi_spec_validator import validate

from tests.helpers import SPEC, assert_error, assert_schema


def test_spec_is_valid_openapi():
    validate(SPEC)


def test_mock_routes_match_spec(client, is_mock):
    if not is_mock:
        return
    served = {
        (path, method) for path, item in client.app.openapi()["paths"].items() for method in item
    }
    specified = {
        (path, method)
        for path, item in SPEC["paths"].items()
        for method in item
        if method in {"get", "post", "put", "delete", "patch"}
    }
    assert served == specified


def test_healthz_and_readyz(client):
    for path in ("/healthz", "/readyz"):
        response = client.get(path)
        assert response.status_code == 200
        assert_schema("Status", response.json())


def test_info(info):
    assert_schema("Info", info)


def test_missing_key_is_401(client):
    assert_error(client.get("/v1/info"), 401, "unauthorized")
    assert_error(client.get("/v1/info", headers={"Authorization": "Bearer wrong"}), 401)


def test_unknown_path_is_404_in_error_format(client, auth):
    assert_error(client.get("/v1/nope", headers=auth), 404, "not_found")


def test_invalid_priority_is_400(client, auth, require):
    require("embedding")
    response = client.post(
        "/v1/embeddings", headers=auth | {"X-Priority": "urgent"}, json={"input": "가"}
    )
    assert_error(response, 400, "invalid_request")


def test_request_id_is_echoed(client, auth, require):
    require("embedding")
    response = client.post(
        "/v1/embeddings", headers=auth | {"X-Request-Id": "req-123"}, json={"input": "가"}
    )
    assert response.status_code == 200
    assert response.json()["request_id"] == "req-123"
