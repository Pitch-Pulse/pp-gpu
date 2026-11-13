"""L7 TTS routes: synthesis (file or stream) and voice management."""

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, File, Form, Request, Response, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from pp_gpu.common.audio import read_wav, write_wav
from pp_gpu.common.auth import require_admin_key, require_model_key, require_ready
from pp_gpu.common.context import RequestContext, request_context
from pp_gpu.common.errors import bad_request, too_large, unsupported
from pp_gpu.common.scheduler import Scheduler
from pp_gpu.tts.engine import NEUTRAL, TtsEngine

_MAX_REF_BYTES = 5 * 1024 * 1024


class SpeechRequest(BaseModel):
    text: str
    voice_id: str
    style_id: str = NEUTRAL
    speed: float = Field(1.0, ge=0.5, le=2.0)
    stream: bool = False
    format: Literal["wav"] = "wav"
    seed: int = 0


def _engine_headers(engine: TtsEngine) -> dict[str, str]:
    return {
        "X-Engine": engine.engine,
        "X-Model-Version": engine.model_version,
        "X-Config-Id": engine.config_id,
    }


def build_routers(engine: TtsEngine) -> list[APIRouter]:
    speech = APIRouter(
        tags=["tts"], dependencies=[Depends(require_model_key), Depends(require_ready)]
    )
    voices = APIRouter(
        tags=["tts"], dependencies=[Depends(require_admin_key), Depends(require_ready)]
    )

    @speech.post("/v1/speech")
    async def synthesize(
        request: Request,
        body: SpeechRequest,
        ctx: Annotated[RequestContext, Depends(request_context)],
    ) -> Response:
        text = body.text.strip()
        if not text:
            raise bad_request("text is empty")
        if len(text) > engine.max_text_chars:
            raise too_large(f"text is {len(text)} chars; the limit is {engine.max_text_chars}")
        styles = engine.styles(body.voice_id)
        if styles is None:
            # never substitute another voice: the persona would change
            raise unsupported(f"voice '{body.voice_id}' is not registered")

        headers = _engine_headers(engine)
        style = body.style_id
        if style not in styles:
            style = NEUTRAL
            headers["X-Style-Fallback"] = NEUTRAL

        scheduler: Scheduler = request.app.state.scheduler
        args = (text, body.voice_id, style, body.speed, body.seed)

        if body.stream:
            chunks, queue_ms = await scheduler.submit_stream(
                ctx, lambda: engine.synthesize_stream(*args)
            )
            headers["X-Queue-Ms"] = str(queue_ms)
            return StreamingResponse(
                chunks,
                media_type=f"audio/L16; rate={engine.sample_rate}; channels=1",
                headers=headers,
            )

        pcm, timing = await scheduler.submit(ctx, lambda: engine.synthesize(*args))
        seconds = len(pcm) / 2 / engine.sample_rate
        headers |= {
            "X-Audio-Seconds": f"{seconds:.3f}",
            "X-Queue-Ms": str(timing.queue_ms),
            "X-Infer-Ms": str(timing.infer_ms),
        }
        return Response(write_wav(pcm, engine.sample_rate), media_type="audio/wav", headers=headers)

    @voices.get("/v1/voices")
    async def list_voices() -> dict[str, Any]:
        return {"voices": [v.model_dump(exclude_none=True) for v in engine.list_voices()]}

    @voices.post("/v1/voices", status_code=201)
    async def register_voice(
        request: Request,
        voice_id: Annotated[str, Form()],
        style_id: Annotated[str, Form()],
        ref_audio: Annotated[UploadFile, File()],
        ref_text: Annotated[str, Form()],
        ctx: Annotated[RequestContext, Depends(request_context)],
    ) -> dict[str, Any]:
        data = await ref_audio.read(_MAX_REF_BYTES + 1)
        if len(data) > _MAX_REF_BYTES:
            raise too_large("reference audio is too large")
        audio = read_wav(data)
        if audio.channels != 1:
            raise bad_request("reference audio must be mono")
        if not engine.min_ref_s <= audio.duration_s <= engine.max_ref_s:
            raise bad_request(
                f"reference audio must be {engine.min_ref_s:.0f}-{engine.max_ref_s:.0f}s; "
                f"got {audio.duration_s:.1f}s"
            )
        if not voice_id.strip() or not style_id.strip():
            raise bad_request("voice_id and style_id are required")

        scheduler: Scheduler = request.app.state.scheduler
        voice, _ = await scheduler.submit(
            ctx, lambda: engine.register_voice(voice_id, style_id, audio, ref_text)
        )
        return voice.model_dump(exclude_none=True)

    return [speech, voices]
