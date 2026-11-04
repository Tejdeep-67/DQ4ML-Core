from fastapi import APIRouter, Depends

from dq4ml.service import Service

from .deps import get_service

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health")
def health(service: Service = Depends(get_service)):
    return {"ok": True, "engine": service.engine_name, "versions": service.meta()["versions"]}


@router.get("/meta")
def meta(service: Service = Depends(get_service)):
    """Models, remediation techniques, severity presets and metrics (single source of truth for the UI)."""
    return service.meta()


@router.get("/samples")
def samples(service: Service = Depends(get_service)):
    return service.samples()
