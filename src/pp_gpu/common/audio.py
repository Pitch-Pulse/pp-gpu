"""WAV helpers (standard library only)."""

import io
import math
import sys
import wave
from array import array
from dataclasses import dataclass

from pp_gpu.common.errors import bad_request, unsupported


@dataclass(frozen=True)
class PcmAudio:
    """16-bit little-endian PCM."""

    sample_rate: int
    channels: int
    pcm: bytes

    @property
    def frames(self) -> int:
        return len(self.pcm) // (2 * self.channels)

    @property
    def duration_s(self) -> float:
        return self.frames / self.sample_rate if self.sample_rate else 0.0

    def samples(self) -> array:
        data = array("h")
        data.frombytes(self.pcm)
        if sys.byteorder == "big":
            data.byteswap()
        return data


def read_wav(data: bytes) -> PcmAudio:
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            if w.getcomptype() != "NONE":
                raise unsupported("only uncompressed PCM WAV is supported")
            if w.getsampwidth() != 2:
                raise unsupported("WAV must be 16-bit (s16le)")
            return PcmAudio(w.getframerate(), w.getnchannels(), w.readframes(w.getnframes()))
    except (wave.Error, EOFError) as exc:
        raise bad_request(f"not a valid WAV file: {exc}") from None


def require_format(audio: PcmAudio, *, sample_rate: int, channels: int = 1) -> None:
    if audio.sample_rate != sample_rate or audio.channels != channels:
        raise unsupported(
            f"WAV must be {sample_rate} Hz, {channels} channel(s); "
            f"got {audio.sample_rate} Hz, {audio.channels} channel(s)"
        )


def write_wav(pcm: bytes, sample_rate: int, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


def frame_rms(audio: PcmAudio, frame_s: float = 0.02) -> list[float]:
    """RMS per frame (first channel only), for simple energy-based speech detection."""
    samples = audio.samples()[:: audio.channels]
    size = max(1, int(audio.sample_rate * frame_s))
    out = []
    for start in range(0, len(samples), size):
        frame = samples[start : start + size]
        out.append(math.sqrt(sum(s * s for s in frame) / len(frame)))
    return out
