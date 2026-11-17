"""TTS engine interface (C13, contract L7)."""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Any

from pydantic import BaseModel

from pp_gpu.common.audio import PcmAudio
from pp_gpu.common.engine import Engine

NEUTRAL = "neutral"


class Voice(BaseModel):
    voice_id: str
    styles: list[str]
    engine: str
    ref_text: str | None = None


class TtsEngine(Engine, ABC):
    features = ("tts", "tts_stream", "voices")
    #: output sample rate (engine native); mono s16le
    sample_rate: int = 24000
    max_text_chars: int = 300
    min_ref_s: float = 5.0
    max_ref_s: float = 15.0

    @abstractmethod
    def list_voices(self) -> list[Voice]: ...

    @abstractmethod
    def styles(self, voice_id: str) -> list[str] | None:
        """Styles registered for a voice, or None when the voice does not exist."""

    @abstractmethod
    def register_voice(
        self, voice_id: str, style_id: str, ref_audio: PcmAudio, ref_text: str
    ) -> Voice:
        """Register or replace one style of a voice from 5-15 s of reference audio."""

    @abstractmethod
    def synthesize(self, text: str, voice_id: str, style_id: str, speed: float, seed: int) -> bytes:
        """Blocking synthesis. Returns mono s16le PCM at ``sample_rate``.

        Text is already normalized by pp-worker. Same inputs + same model version
        must give the same audio length.
        """

    def synthesize_stream(
        self, text: str, voice_id: str, style_id: str, speed: float, seed: int
    ) -> Iterator[bytes]:
        """PCM chunks as they are produced. Engines with native streaming override this."""
        yield self.synthesize(text, voice_id, style_id, speed, seed)

    def limits(self) -> dict[str, Any]:
        return {
            "sample_rate": self.sample_rate,
            "max_text_chars": self.max_text_chars,
            "ref_audio_s": [self.min_ref_s, self.max_ref_s],
        }
