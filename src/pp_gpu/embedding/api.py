"""L9 embedding route (OpenAI compatible)."""

import math
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel

from pp_gpu.common.auth import require_model_key, require_ready
from pp_gpu.common.context import RequestContext, request_context
from pp_gpu.common.errors import bad_request, too_large
from pp_gpu.common.scheduler import Scheduler
from pp_gpu.embedding.engine import EmbeddingEngine


class EmbeddingRequest(BaseModel):
    input: str | list[str]
    #: accepted for OpenAI compatibility; the server always uses its configured model
    model: str | None = None


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    return [v / norm for v in vector] if norm > 0 else vector


def build_router(engine: EmbeddingEngine) -> APIRouter:
    router = APIRouter(
        tags=["embedding"], dependencies=[Depends(require_model_key), Depends(require_ready)]
    )

    @router.post("/v1/embeddings")
    async def embeddings(
        request: Request,
        body: EmbeddingRequest,
        ctx: Annotated[RequestContext, Depends(request_context)],
    ) -> dict[str, Any]:
        texts = [body.input] if isinstance(body.input, str) else body.input
        if not texts:
            raise bad_request("input is empty")
        if len(texts) > engine.max_batch:
            raise too_large(f"{len(texts)} inputs; the limit is {engine.max_batch} per request")
        for i, text in enumerate(texts):
            if len(text) > engine.max_input_chars:
                raise too_large(f"input[{i}] is {len(text)} chars; limit {engine.max_input_chars}")

        scheduler: Scheduler = request.app.state.scheduler
        (vectors, tokens), timing = await scheduler.submit(ctx, lambda: engine.embed(texts))
        return {
            "object": "list",
            "data": [
                {"object": "embedding", "index": i, "embedding": _normalize(v)}
                for i, v in enumerate(vectors)
            ],
            "model": engine.model,
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
            "request_id": ctx.request_id,
            "engine": engine.engine,
            "model_version": engine.model_version,
            "config_id": engine.config_id,
            "timing": timing.as_dict(),
        }

    return router
