"""Embedding engine interface (C14, contract L9)."""

from abc import ABC, abstractmethod
from typing import Any

from pp_gpu.common.engine import Engine


class EmbeddingEngine(Engine, ABC):
    features = ("embedding",)
    dim: int = 1024
    max_batch: int = 64
    max_input_chars: int = 1000

    @abstractmethod
    def embed(self, texts: list[str]) -> tuple[list[list[float]], int]:
        """Blocking. Returns (vectors, token count). The API normalizes vectors again."""

    def limits(self) -> dict[str, Any]:
        return {
            "dim": self.dim,
            "max_batch": self.max_batch,
            "max_input_chars": self.max_input_chars,
        }
