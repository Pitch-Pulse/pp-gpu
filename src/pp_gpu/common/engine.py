"""Base class for engine adapters.

An engine adapter wraps one model library (faster-whisper, Qwen3-TTS, sentence-transformers...).
It only loads the model and runs blocking inference; queueing, auth, errors and response
format are handled by the shared server code.
"""

from typing import Any


class Engine:
    #: library or engine name, e.g. "faster-whisper"
    engine: str = "unknown"
    #: model name, e.g. "large-v3-turbo"
    model: str = "unknown"
    #: model revision (Hugging Face commit hash or release tag)
    model_version: str = "unknown"
    device: str = "cpu"
    dtype: str = "float32"
    #: id of the fixed decoding config this server runs with (config files, not requests)
    config_id: str = "default"
    #: capability names reported in /v1/info, e.g. ["stt", "stt_jobs"]
    features: tuple[str, ...] = ()

    def load(self) -> None:
        """Load weights. Blocking; called once at startup in a worker thread."""

    def warmup(self) -> None:
        """Run one small inference so the first real request is not slow."""

    def limits(self) -> dict[str, Any]:
        return {}

    def info(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "model": self.model,
            "model_version": self.model_version,
            "device": self.device,
            "dtype": self.dtype,
            "config_id": self.config_id,
            "features": list(self.features),
            "limits": self.limits(),
        }


def merged_info(engines: list[Engine]) -> dict[str, Any]:
    """/v1/info for a server that hosts several engines (the mock server)."""
    if len(engines) == 1:
        return engines[0].info()
    infos = [e.info() for e in engines]

    def join(key: str) -> str:
        return "+".join(dict.fromkeys(str(i[key]) for i in infos))

    limits: dict[str, Any] = {}
    for i in infos:
        limits.update(i["limits"])
    return {
        "engine": join("engine"),
        "model": join("model"),
        "model_version": join("model_version"),
        "device": join("device"),
        "dtype": join("dtype"),
        "config_id": join("config_id"),
        "features": [f for i in infos for f in i["features"]],
        "limits": limits,
    }
