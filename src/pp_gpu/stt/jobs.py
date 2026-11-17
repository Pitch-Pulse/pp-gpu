"""In-memory store for long transcription jobs. Results are kept for ``ttl_s`` then deleted."""

import asyncio
import time
import urllib.request
import uuid
from dataclasses import dataclass, field
from typing import Any

from pp_gpu.common.errors import bad_request, too_large


@dataclass
class JobRecord:
    job_id: str
    status: str = "queued"  # queued | running | done | failed
    progress: float = 0.0
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    finished: float | None = None
    task: asyncio.Task | None = field(default=None, repr=False)

    def as_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "progress": self.progress,
            "result": self.result,
            "error": self.error,
        }


class JobStore:
    def __init__(self, ttl_s: int) -> None:
        self.ttl_s = ttl_s
        self._jobs: dict[str, JobRecord] = {}

    def create(self) -> JobRecord:
        self.purge()
        record = JobRecord(job_id=f"job_{uuid.uuid4().hex}")
        self._jobs[record.job_id] = record
        return record

    def get(self, job_id: str) -> JobRecord | None:
        self.purge()
        return self._jobs.get(job_id)

    def delete(self, job_id: str) -> bool:
        record = self._jobs.pop(job_id, None)
        if record is None:
            return False
        if record.task is not None and not record.task.done():
            record.task.cancel()
        return True

    def purge(self) -> None:
        now = time.monotonic()
        expired = [
            job_id
            for job_id, r in self._jobs.items()
            if r.finished is not None and now - r.finished > self.ttl_s
        ]
        for job_id in expired:
            del self._jobs[job_id]


def download(url: str, max_bytes: int, timeout_s: float = 60.0) -> bytes:
    """Fetch audio from a signed URL (http/https only), refusing anything over ``max_bytes``."""
    if not url.startswith(("https://", "http://")):
        raise bad_request("audio_url must be an http(s) URL")
    with urllib.request.urlopen(url, timeout=timeout_s) as resp:  # noqa: S310 (scheme checked)
        data = resp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise too_large("job audio is too large")
    return data
