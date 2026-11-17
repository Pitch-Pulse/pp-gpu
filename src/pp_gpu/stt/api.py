"""L6 STT routes: synchronous transcription and long jobs."""

import asyncio
import json
import time
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Form, Request, Response, UploadFile
from pydantic import BaseModel, ValidationError

from pp_gpu.common.audio import PcmAudio, read_wav, require_format
from pp_gpu.common.auth import require_model_key, require_ready
from pp_gpu.common.context import Priority, RequestContext, request_context
from pp_gpu.common.errors import (
    ApiError,
    bad_request,
    error_body,
    not_found,
    queue_full,
    too_large,
    unsupported,
)
from pp_gpu.common.scheduler import Scheduler, Timing
from pp_gpu.stt.engine import SttEngine, SttResult, TranscriptionParams
from pp_gpu.stt.jobs import JobRecord, JobStore

_WAV_SLACK_BYTES = 64 * 1024


class TranscriptionJobRequest(BaseModel):
    audio_url: str
    params: TranscriptionParams = TranscriptionParams()


def _max_wav_bytes(engine: SttEngine, seconds: float) -> int:
    return int(engine.sample_rate * 2 * seconds) + _WAV_SLACK_BYTES


def _parse_params(raw: str | None) -> TranscriptionParams:
    if not raw:
        return TranscriptionParams()
    try:
        return TranscriptionParams.model_validate(json.loads(raw))
    except (json.JSONDecodeError, ValidationError) as exc:
        raise bad_request(f"params must be a JSON object: {exc}") from None


def _check_audio(engine: SttEngine, data: bytes, params: TranscriptionParams, max_s: float):
    if params.language not in engine.languages:
        raise unsupported(f"language '{params.language}' is not supported")
    audio = read_wav(data)
    require_format(audio, sample_rate=engine.sample_rate)
    if audio.duration_s > max_s:
        raise too_large(f"audio is {audio.duration_s:.1f}s; the limit is {max_s:.0f}s")
    return audio


def _response(
    ctx: RequestContext, engine: SttEngine, audio: PcmAudio, result: SttResult, timing: Timing
) -> dict[str, Any]:
    return {
        "request_id": ctx.request_id,
        "engine": engine.engine,
        "model": engine.model,
        "model_version": engine.model_version,
        "config_id": engine.config_id,
        "language": result.language,
        "audio_s": round(audio.duration_s, 3),
        "text": result.text,
        "words": [w.model_dump() for w in result.words],
        "segments": [s.model_dump() for s in result.segments],
        "quality": result.quality.model_dump(),
        "timing": timing.as_dict(),
    }


def build_router(engine: SttEngine, jobs: JobStore) -> APIRouter:
    router = APIRouter(
        tags=["stt"], dependencies=[Depends(require_model_key), Depends(require_ready)]
    )

    @router.post("/v1/transcriptions")
    async def transcribe(
        request: Request,
        audio: Annotated[UploadFile, File()],
        ctx: Annotated[RequestContext, Depends(request_context)],
        params: Annotated[str | None, Form()] = None,
    ) -> dict[str, Any]:
        limit = _max_wav_bytes(engine, engine.max_audio_s)
        data = await audio.read(limit + 1)
        if len(data) > limit:
            raise too_large(f"audio is larger than {engine.max_audio_s:.0f}s of WAV")
        p = _parse_params(params)
        pcm = _check_audio(engine, data, p, engine.max_audio_s)

        scheduler: Scheduler = request.app.state.scheduler
        result, timing = await scheduler.submit(ctx, lambda: engine.transcribe(pcm, p))
        return _response(ctx, engine, pcm, result, timing)

    @router.post("/v1/transcriptions/jobs", status_code=202)
    async def create_job(
        request: Request,
        body: TranscriptionJobRequest,
        ctx: Annotated[RequestContext, Depends(request_context)],
    ) -> dict[str, str]:
        scheduler: Scheduler = request.app.state.scheduler
        # jobs ignore X-Deadline-Ms; pp-worker polls and gives up on its own
        ctx.deadline = None
        if ctx.priority == Priority.batch and scheduler.batch_full():
            raise queue_full(scheduler.retry_after_s)
        record = jobs.create()
        record.task = asyncio.create_task(_run_job(record, body, ctx, engine, scheduler))
        return {"job_id": record.job_id}

    @router.get("/v1/transcriptions/jobs/{job_id}")
    async def get_job(job_id: str) -> dict[str, Any]:
        record = jobs.get(job_id)
        if record is None:
            raise not_found("job not found")
        return record.as_dict()

    @router.delete("/v1/transcriptions/jobs/{job_id}", status_code=204)
    async def delete_job(job_id: str) -> Response:
        if not jobs.delete(job_id):
            raise not_found("job not found")
        return Response(status_code=204)

    return router


async def _run_job(
    record: JobRecord,
    body: TranscriptionJobRequest,
    ctx: RequestContext,
    engine: SttEngine,
    scheduler: Scheduler,
) -> None:
    try:
        record.status = "running"
        limit = _max_wav_bytes(engine, engine.max_job_audio_s)
        data = await asyncio.to_thread(engine.fetch_job_audio, body.audio_url, limit)
        audio = _check_audio(engine, data, body.params, engine.max_job_audio_s)
        record.progress = 0.1
        result, timing = await scheduler.submit(ctx, lambda: engine.transcribe(audio, body.params))
        record.result = _response(ctx, engine, audio, result, timing)
        record.status = "done"
        record.progress = 1.0
    except ApiError as exc:
        record.status = "failed"
        record.error = error_body(exc.code, exc.message, exc.retryable)
    except asyncio.CancelledError:
        raise
    except Exception:
        record.status = "failed"
        record.error = error_body("internal", "transcription failed", True)
    finally:
        record.finished = time.monotonic()
