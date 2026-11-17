"""12.3 L7 TTS."""

import io
import wave

import pytest

from tests.helpers import assert_error, assert_schema, speech_wav

TEXT = "말씀하신 구십구 점 구 퍼센트는 연동 구간까지 포함한 수치입니까?"


@pytest.fixture(autouse=True)
def _tts(require):
    require("tts")


@pytest.fixture(scope="module")
def voice(client, admin) -> dict:
    response = client.get("/v1/voices", headers=admin)
    assert response.status_code == 200, response.text
    voices = response.json()["voices"]
    assert voices, "server has no registered voice; register one before running contract tests"
    for v in voices:
        assert_schema("Voice", v)
    return voices[0]


def _speech(client, auth, **body):
    return client.post("/v1/speech", headers=auth, json={"text": TEXT} | body)


def _wav_seconds(data: bytes) -> float:
    with wave.open(io.BytesIO(data), "rb") as w:
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
        return w.getnframes() / w.getframerate()


def test_wav_response(client, auth, voice):
    response = _speech(client, auth, voice_id=voice["voice_id"], seed=7)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("audio/wav")
    seconds = _wav_seconds(response.content)
    assert seconds > 0
    assert abs(float(response.headers["X-Audio-Seconds"]) - seconds) < 0.01
    for header in ("X-Engine", "X-Model-Version", "X-Queue-Ms", "X-Infer-Ms"):
        assert header in response.headers


def test_same_input_same_length(client, auth, voice):
    lengths = {
        len(_speech(client, auth, voice_id=voice["voice_id"], seed=7).content) for _ in range(2)
    }
    assert len(lengths) == 1


def test_stream_matches_file(client, auth, voice, info):
    file_response = _speech(client, auth, voice_id=voice["voice_id"], seed=7)
    with client.stream(
        "POST",
        "/v1/speech",
        headers=auth | {"X-Priority": "qa"},
        json={"text": TEXT, "voice_id": voice["voice_id"], "seed": 7, "stream": True},
    ) as response:
        assert response.status_code == 200
        content_type = response.headers["content-type"]
        assert content_type.startswith("audio/L16")
        assert f"rate={info['limits']['sample_rate']}" in content_type
        assert "X-Queue-Ms" in response.headers
        pcm = b"".join(response.iter_bytes())
    with wave.open(io.BytesIO(file_response.content), "rb") as w:
        file_frames = w.getnframes()
    assert len(pcm) // 2 == file_frames


def test_unknown_style_falls_back_to_neutral(client, auth, voice):
    response = _speech(client, auth, voice_id=voice["voice_id"], style_id="no-such-style")
    assert response.status_code == 200
    assert response.headers["X-Style-Fallback"] == "neutral"


def test_unknown_voice_is_422(client, auth):
    assert_error(_speech(client, auth, voice_id="no-such-voice"), 422, "unsupported")


def test_text_over_limit_is_413(client, auth, voice, info):
    text = "가" * (info["limits"]["max_text_chars"] + 1)
    response = client.post(
        "/v1/speech", headers=auth, json={"text": text, "voice_id": voice["voice_id"]}
    )
    assert_error(response, 413, "too_large")


def test_empty_text_is_400(client, auth, voice):
    response = client.post(
        "/v1/speech", headers=auth, json={"text": " ", "voice_id": voice["voice_id"]}
    )
    assert_error(response, 400, "invalid_request")


def test_voices_need_admin_key(client, auth):
    assert_error(client.get("/v1/voices", headers=auth), 401, "unauthorized")


def test_register_voice(client, admin, is_mock):
    if not is_mock:
        pytest.skip("does not register test voices on a real server")
    response = client.post(
        "/v1/voices",
        headers=admin,
        data={"voice_id": "contract_voice", "style_id": "cold", "ref_text": "참조 문장입니다"},
        files={"ref_audio": ("ref.wav", speech_wav(6, 24000), "audio/wav")},
    )
    assert response.status_code == 201, response.text
    assert_schema("Voice", response.json())
    assert {"neutral", "cold"} <= set(response.json()["styles"])
    listed = client.get("/v1/voices", headers=admin).json()["voices"]
    assert any(v["voice_id"] == "contract_voice" for v in listed)


def test_register_voice_rejects_short_reference(client, admin):
    response = client.post(
        "/v1/voices",
        headers=admin,
        data={"voice_id": "short", "style_id": "neutral", "ref_text": "짧음"},
        files={"ref_audio": ("ref.wav", speech_wav(2, 24000), "audio/wav")},
    )
    assert_error(response, 400, "invalid_request")
