from __future__ import annotations

import secrets
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request, status

from demand_forecast.api.container import ServiceContainer


def get_container(request: Request) -> ServiceContainer:
    container = getattr(request.app.state, "container", None)
    if not isinstance(container, ServiceContainer):
        raise RuntimeError("service container is not initialized")
    return container


ContainerDependency = Annotated[ServiceContainer, Depends(get_container)]
ApiKeyHeader = Annotated[str | None, Header(alias="X-API-Key")]


def require_api_key(
    request: Request,
    x_api_key: ApiKeyHeader = None,
) -> None:
    configured = get_container(request).settings.api_key
    if configured is None:
        return
    expected = configured.get_secret_value()
    if x_api_key is None or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")
