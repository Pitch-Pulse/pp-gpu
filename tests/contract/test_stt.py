"""12.2 L6 STT. Engine-specific checks (fillers vs. a reference transcript, hotword effect)
come with the real engine fixtures in issue #2."""

import json
import time

import pytest

from tests.helpers import assert_error, assert_schema, silent_wav, speech_wav


@pytest.fixture(autouse=True)
def _stt(require):
    require("stt")


def _post(client, auth, wav: bytes, params: dict | None = None, headers: dict | None = None):
    data = {"params": json.dumps(params)} if params is not None else None
    return client.post(
        "/v1/transcriptions",
        headers=auth | (headers or {}),
        files={"audio": ("a.wav", wav, "audio/wav")},
        data=data,
    )


def test_speech_matches_schema_and_word_rules(client, auth):
    response = _post(
        client,
        auth,
        speech_wav(10),
        {"language": "ko", "prev_text": "앞 문장", "hotwords": ["이중화"], "ref": {"chunk_no": 1}},
        {"X-Priority": "live", "X-Request-Id": "stt-1"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert_schema("Transcription", body)
    assert body["request_id"] == "stt-1"
    assert abs(body["audio_s"] - 10) < 0.01
    assert body["text"]
    previous_end = 0.0
    for word in body["words"]:
        assert " " not in word["w"], "words are eojeol (no spaces inside)"
        assert previous_end - 1e-6 <= word["start"] <= word["end"] <= body["audio_s"] + 1e-6
        previous_end = word["end"]


def test_silence_gives_empty_result(client, auth):
    response = _post(client, auth, silent_wav(10))
    assert response.status_code == 200, response.text
    body = response.json()
    assert_schema("Transcription", body)
    assert body["text"] == ""
    assert body["words"] == []


def test_over_60s_is_413(client, auth, info):
    seconds = info["limits"]["max_audio_s"] + 1
    assert_error(_post(client, auth, silent_wav(seconds)), 413, "too_large")


def test_wrong_sample_rate_is_422(client, auth):
    assert_error(_post(client, auth, silent_wav(2, rate=8000)), 422, "unsupported")


def test_stereo_is_422(client, auth):
    assert_error(_post(client, auth, silent_wav(2, channels=2)), 422, "unsupported")


def test_not_wav_is_400(client, auth):
    assert_error(_post(client, auth, b"not a wav file"), 400, "invalid_request")


def test_bad_params_json_is_400(client, auth):
    response = client.post(
        "/v1/transcriptions",
        headers=auth,
        files={"audio": ("a.wav", silent_wav(1), "audio/wav")},
        data={"params": "{not json"},
    )
    assert_error(response, 400, "invalid_request")


def test_unsupported_language_is_422(client, auth):
    assert_error(_post(client, auth, silent_wav(1), {"language": "xx"}), 422, "unsupported")


def test_job_lifecycle(client, auth, require):
    require("stt_jobs")
    created = client.post(
        "/v1/transcriptions/jobs",
        headers=auth | {"X-Priority": "batch"},
        json={"audio_url": "https://example.invalid/signed.wav", "params": {"language": "ko"}},
    )
    assert created.status_code == 202, created.text
    job_id = created.json()["job_id"]

    deadline = time.monotonic() + 60
    while True:
        job = client.get(f"/v1/transcriptions/jobs/{job_id}", headers=auth)
        assert job.status_code == 200
        body = job.json()
        assert_schema("TranscriptionJob", body)
        if body["status"] in ("done", "failed") or time.monotonic() > deadline:
            break
        time.sleep(0.05)
    assert body["status"] == "done", body
    assert body["progress"] == 1.0

    assert client.delete(f"/v1/transcriptions/jobs/{job_id}", headers=auth).status_code == 204
    assert_error(client.get(f"/v1/transcriptions/jobs/{job_id}", headers=auth), 404, "not_found")


def test_unknown_job_is_404(client, auth, require):
    require("stt_jobs")
    assert_error(client.get("/v1/transcriptions/jobs/job_missing", headers=auth), 404)
    assert_error(client.delete("/v1/transcriptions/jobs/job_missing", headers=auth), 404)
