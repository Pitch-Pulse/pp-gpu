"""Per-request headers: X-Request-Id, X-Priority, X-Deadline-Ms."""

import time
import uuid
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Annotated

from fastapi import Header

from pp_gpu.common.errors import bad_request


class Priority(IntEnum):
    """Lower value runs first."""

    qa = 0
    live = 1
    batch = 2


@dataclass
class RequestContext:
    request_id: str
    priority: Priority = Priority.batch
    # absolute time.monotonic() after which the result is no longer needed
    deadline: float | None = None
    received: float = field(default_factory=time.monotonic)

    def remaining_s(self) -> float | None:
        if self.deadline is None:
            return None
        return self.deadline - time.monotonic()

    def expired(self) -> bool:
        remaining = self.remaining_s()
        return remaining is not None and remaining <= 0


def request_context(
    x_request_id: Annotated[str | None, Header()] = None,
    x_priority: Annotated[str | None, Header()] = None,
    x_deadline_ms: Annotated[str | None, Header()] = None,
) -> RequestContext:
    received = time.monotonic()

    try:
        priority = Priority[x_priority] if x_priority else Priority.batch
    except KeyError:
        raise bad_request("X-Priority must be one of qa, live, batch") from None

    deadline = None
    if x_deadline_ms is not None:
        try:
            ms = int(x_deadline_ms)
        except ValueError:
            raise bad_request("X-Deadline-Ms must be an integer") from None
        if ms <= 0:
            raise bad_request("X-Deadline-Ms must be positive")
        deadline = received + ms / 1000

    return RequestContext(
        request_id=x_request_id or str(uuid.uuid4()),
        priority=priority,
        deadline=deadline,
        received=received,
    )
