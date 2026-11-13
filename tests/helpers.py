import io
import pathlib
import wave

import yaml
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

from pp_gpu.mock.engines import noise_wav

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC = yaml.safe_load((ROOT / "contracts" / "openapi.yaml").read_text(encoding="utf-8"))

_URI = "urn:pp-gpu:openapi"
_REGISTRY = Registry().with_resource(_URI, Resource(contents=SPEC, specification=DRAFT202012))


def assert_schema(name: str, data: object) -> None:
    """Validate data against ``#/components/schemas/<name>`` of contracts/openapi.yaml."""
    validator = Draft202012Validator(
        {"$ref": f"{_URI}#/components/schemas/{name}"}, registry=_REGISTRY
    )
    errors = sorted(validator.iter_errors(data), key=lambda e: list(e.path))
    assert not errors, f"{name} schema errors: " + "; ".join(
        f"{list(e.path)}: {e.message}" for e in errors[:5]
    )


def assert_error(response, status: int, code: str | None = None) -> None:
    assert response.status_code == status, response.text
    body = response.json()
    assert_schema("Error", body)
    if code is not None:
        assert body["error"]["code"] == code


def speech_wav(seconds: float, rate: int = 16000) -> bytes:
    """Synthetic 'speech' (noise above the speech threshold)."""
    return noise_wav(seconds, rate)


def silent_wav(seconds: float, rate: int = 16000, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate) * channels)
    return buf.getvalue()
