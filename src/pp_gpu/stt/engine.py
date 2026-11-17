"""STT engine interface (C12, contract L6)."""

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from pp_gpu.common.audio import PcmAudio
from pp_gpu.common.engine import Engine
from pp_gpu.stt.jobs import download


class TranscriptionParams(BaseModel):
    model_config = ConfigDict(extra="ignore")

    language: str = "ko"
    #: last one or two sentences of the previous chunk (context, not hotwords)
    prev_text: str = ""
    #: domain terms from the proposal. Whisper engines merge prev_text + hotwords into
    #: initial_prompt; engines with native hotword support use that instead.
    hotwords: list[str] = Field(default_factory=list)
    vad: bool = True
    #: opaque reference for tracing only, never used for inference
    ref: dict[str, Any] | None = None


class Word(BaseModel):
    """One eojeol (space-separated word). Seconds from the start of the sent audio."""

    w: str
    start: float
    end: float
    p: float


class Segment(BaseModel):
    start: float
    end: float
    text: str
    avg_logprob: float
    no_speech_prob: float
    compression_ratio: float


class Quality(BaseModel):
    avg_logprob: float
    speech_ratio: float
    low_conf_word_ratio: float


class SttResult(BaseModel):
    language: str
    #: fillers ("어", "음", "그") are kept; numbers and symbols as the engine produced them
    text: str
    words: list[Word]
    segments: list[Segment]
    quality: Quality


class SttEngine(Engine, ABC):
    features = ("stt", "stt_jobs")
    #: input audio format the server accepts
    sample_rate: int = 16000
    #: synchronous request limit; longer audio goes through jobs
    max_audio_s: float = 60.0
    max_job_audio_s: float = 7200.0
    languages: tuple[str, ...] = ("ko", "en")

    @abstractmethod
    def transcribe(self, audio: PcmAudio, params: TranscriptionParams) -> SttResult:
        """Blocking transcription of audio of any length (sync requests are already <= 60 s).

        Must: merge tokens into eojeol words with non-decreasing times inside the audio, keep
        fillers, return empty text and words for audio without speech (no hallucination).
        """

    def fetch_job_audio(self, url: str, max_bytes: int) -> bytes:
        """Download job audio from a short-lived signed URL."""
        return download(url, max_bytes)

    def limits(self) -> dict[str, Any]:
        return {
            "sample_rate": self.sample_rate,
            "max_audio_s": self.max_audio_s,
            "max_job_audio_s": self.max_job_audio_s,
            "languages": list(self.languages),
        }
