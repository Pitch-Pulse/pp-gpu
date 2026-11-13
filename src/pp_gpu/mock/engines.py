"""Mock engines: same contract, fixed or deterministic outputs, no model, no GPU.

Used by pp-worker to develop against L6/L7/L9 before the GPU server exists, and by CI.
"""

import hashlib
import io
import math
import random
import wave
from collections.abc import Iterator

from pp_gpu.common.audio import PcmAudio, frame_rms
from pp_gpu.embedding.engine import EmbeddingEngine
from pp_gpu.stt.engine import Quality, Segment, SttEngine, SttResult, TranscriptionParams, Word
from pp_gpu.tts.engine import NEUTRAL, TtsEngine, Voice

# Korean words with fillers kept, like a real transcript
_WORDS = [
    "어", "이", "표를", "보시면", "음", "가용성이", "구십구", "점", "구", "퍼센트입니다",
    "그", "다음으로", "이중화", "구성을", "설명드리겠습니다",
]  # fmt: skip

_FRAME_S = 0.02


class MockStt(SttEngine):
    engine = "mock"
    model = "mock-stt"
    model_version = "mock-1"
    config_id = "mock-stt-1"
    #: frames at or above this RMS count as speech (energy-based stand-in for VAD)
    speech_rms = 200.0
    words_per_s = 2.5

    def transcribe(self, audio: PcmAudio, params: TranscriptionParams) -> SttResult:
        rms = frame_rms(audio, _FRAME_S)
        speech = [i for i, r in enumerate(rms) if r >= self.speech_rms]
        ratio = len(speech) / len(rms) if rms else 0.0
        if not speech or ratio < 0.05:
            return SttResult(
                language=params.language,
                text="",
                words=[],
                segments=[],
                quality=Quality(
                    avg_logprob=0.0, speech_ratio=round(ratio, 3), low_conf_word_ratio=0
                ),
            )

        start = speech[0] * _FRAME_S
        end = min(audio.duration_s, (speech[-1] + 1) * _FRAME_S)
        count = max(3, int((end - start) * self.words_per_s))
        step = (end - start) / count
        words = [
            Word(
                w=_WORDS[i % len(_WORDS)],
                start=round(start + i * step, 3),
                end=round(start + (i + 0.9) * step, 3),
                p=0.95,
            )
            for i in range(count)
        ]
        text = " ".join(w.w for w in words)
        return SttResult(
            language=params.language,
            text=text,
            words=words,
            segments=[
                Segment(
                    start=words[0].start,
                    end=words[-1].end,
                    text=text,
                    avg_logprob=-0.2,
                    no_speech_prob=0.01,
                    compression_ratio=1.4,
                )
            ],
            quality=Quality(avg_logprob=-0.2, speech_ratio=round(ratio, 3), low_conf_word_ratio=0),
        )

    def fetch_job_audio(self, url: str, max_bytes: int) -> bytes:
        """The mock never downloads. Every job transcribes 30 s of synthetic speech."""
        return noise_wav(30.0, self.sample_rate)


class MockTts(TtsEngine):
    engine = "mock"
    model = "mock-tts"
    model_version = "mock-1"
    config_id = "mock-tts-1"
    sample_rate = 24000
    seconds_per_char = 0.09
    chunk_s = 0.2

    def __init__(self) -> None:
        # three persona voices (attack, skeptic, neutral tendencies are assigned by pp-worker)
        self._voices: dict[str, dict] = {
            f"mock_voice_{n}": {"styles": [NEUTRAL, "cold", "warm"], "ref_text": None}
            for n in (1, 2, 3)
        }

    def list_voices(self) -> list[Voice]:
        return [
            Voice(
                voice_id=vid, styles=list(v["styles"]), engine=self.engine, ref_text=v["ref_text"]
            )
            for vid, v in self._voices.items()
        ]

    def styles(self, voice_id: str) -> list[str] | None:
        voice = self._voices.get(voice_id)
        return None if voice is None else list(voice["styles"])

    def register_voice(
        self, voice_id: str, style_id: str, ref_audio: PcmAudio, ref_text: str
    ) -> Voice:
        voice = self._voices.setdefault(voice_id, {"styles": [], "ref_text": None})
        if NEUTRAL not in voice["styles"]:
            voice["styles"].append(NEUTRAL)
        if style_id not in voice["styles"]:
            voice["styles"].append(style_id)
        voice["ref_text"] = ref_text
        return Voice(
            voice_id=voice_id, styles=list(voice["styles"]), engine=self.engine, ref_text=ref_text
        )

    def synthesize(self, text: str, voice_id: str, style_id: str, speed: float, seed: int) -> bytes:
        seconds = max(0.3, self.seconds_per_char * len(text) / speed)
        return tone_pcm(seconds, self.sample_rate, freq=180 + 20 * (seed % 5))

    def synthesize_stream(
        self, text: str, voice_id: str, style_id: str, speed: float, seed: int
    ) -> Iterator[bytes]:
        pcm = self.synthesize(text, voice_id, style_id, speed, seed)
        size = int(self.sample_rate * self.chunk_s) * 2
        for start in range(0, len(pcm), size):
            yield pcm[start : start + size]


class MockEmbedding(EmbeddingEngine):
    engine = "mock"
    model = "mock-embedding"
    model_version = "mock-1"
    config_id = "mock-embedding-1"
    dim = 1024

    def embed(self, texts: list[str]) -> tuple[list[list[float]], int]:
        vectors = []
        for text in texts:
            seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")
            rng = random.Random(seed)
            vectors.append([rng.gauss(0, 1) for _ in range(self.dim)])
        return vectors, sum(max(1, len(t) // 2) for t in texts)


# synthetic audio ------------------------------------------------------------------------------


def tone_pcm(seconds: float, sample_rate: int, freq: float = 200.0, amp: int = 2000) -> bytes:
    n = int(seconds * sample_rate)
    samples = (int(amp * math.sin(2 * math.pi * freq * i / sample_rate)) for i in range(n))
    return b"".join(s.to_bytes(2, "little", signed=True) for s in samples)


def noise_wav(seconds: float, sample_rate: int = 16000, amp: int = 3000, seed: int = 0) -> bytes:
    rng = random.Random(seed)
    n = int(seconds * sample_rate)
    pcm = b"".join(rng.randint(-amp, amp).to_bytes(2, "little", signed=True) for _ in range(n))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()
