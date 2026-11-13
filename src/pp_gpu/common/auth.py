import hmac

from fastapi import Request

from pp_gpu.common.errors import ApiError, loading


def _check_bearer(request: Request, expected: str) -> None:
    header = request.headers.get("Authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(token.encode(), expected.encode()):
        raise ApiError(
            401,
            "unauthorized",
            "missing or invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )


def require_model_key(request: Request) -> None:
    _check_bearer(request, request.app.state.settings.model_api_key)


def require_admin_key(request: Request) -> None:
    _check_bearer(request, request.app.state.settings.admin_api_key)


def require_ready(request: Request) -> None:
    """Inference APIs answer 503 + Retry-After until every engine is loaded and warmed up."""
    if not request.app.state.ready:
        raise loading(request.app.state.settings.retry_after_s)
