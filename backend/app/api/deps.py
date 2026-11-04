from fastapi import Header, Request

from dq4ml.service import Service, clean_workspace


def get_service(request: Request) -> Service:
    return request.app.state.service


def get_workspace(x_workspace_id: str | None = Header(default=None)) -> str:
    """Each browser sends a random workspace id; data is scoped to it (no login)."""
    return clean_workspace(x_workspace_id or "local")
