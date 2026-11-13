"""Mock server: STT + TTS + embedding on one port, same contract as the real servers."""

import logging

from fastapi import FastAPI

from pp_gpu.common.app import create_app
from pp_gpu.common.settings import Settings
from pp_gpu.embedding.api import build_router as embedding_router
from pp_gpu.mock.engines import MockEmbedding, MockStt, MockTts
from pp_gpu.stt.api import build_router as stt_router
from pp_gpu.stt.jobs import JobStore
from pp_gpu.tts.api import build_routers as tts_routers


def build_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    stt, tts, emb = MockStt(), MockTts(), MockEmbedding()
    return create_app(
        title="pp-gpu mock",
        settings=settings,
        engines=[stt, tts, emb],
        routers=[
            stt_router(stt, JobStore(settings.job_ttl_s)),
            *tts_routers(tts),
            embedding_router(emb),
        ],
    )


def main() -> None:
    import uvicorn

    settings = Settings()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(message)s")
    uvicorn.run(build_app(settings), host=settings.host, port=settings.port, log_level="warning")


if __name__ == "__main__":
    main()
