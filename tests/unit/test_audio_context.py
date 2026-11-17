import pytest

from pp_gpu.common.audio import frame_rms, read_wav, require_format, write_wav
from pp_gpu.common.context import Priority, request_context
from pp_gpu.common.errors import ApiError
from tests.helpers import silent_wav, speech_wav


def test_read_wav_roundtrip():
    pcm = b"\x01\x00\xff\xff" * 800
    audio = read_wav(write_wav(pcm, 16000))
    assert audio.sample_rate == 16000 and audio.channels == 1
    assert audio.pcm == pcm
    assert audio.duration_s == pytest.approx(0.1)


def test_read_wav_rejects_garbage():
    with pytest.raises(ApiError) as err:
        read_wav(b"garbage")
    assert err.value.status == 400


def test_require_format():
    with pytest.raises(ApiError) as err:
        require_format(read_wav(silent_wav(1, rate=8000)), sample_rate=16000)
    assert err.value.status == 422


def test_frame_rms_separates_silence_and_speech():
    assert max(frame_rms(read_wav(silent_wav(1)))) == 0
    assert min(frame_rms(read_wav(speech_wav(1)))) > 200


def test_request_context_defaults_and_deadline():
    ctx = request_context(None, None, None)
    assert ctx.priority == Priority.batch and ctx.deadline is None and ctx.request_id
    ctx = request_context("r1", "qa", "1500")
    assert ctx.request_id == "r1" and ctx.priority == Priority.qa
    assert 1.4 < ctx.remaining_s() <= 1.5


@pytest.mark.parametrize("priority,deadline", [("urgent", None), (None, "abc"), (None, "0")])
def test_request_context_rejects_bad_headers(priority, deadline):
    with pytest.raises(ApiError) as err:
        request_context(None, priority, deadline)
    assert err.value.status == 400


def test_engine_interfaces_are_abstract():
    from pp_gpu.embedding.engine import EmbeddingEngine
    from pp_gpu.stt.engine import SttEngine
    from pp_gpu.tts.engine import TtsEngine

    for cls in (SttEngine, TtsEngine, EmbeddingEngine):
        with pytest.raises(TypeError):
            cls()
