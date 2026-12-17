from typing import List

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile

from dq4ml.errors import DQError
from dq4ml.service import Service

from ..schemas import DatasetSummary, SchemaUpdate
from .deps import get_service, get_workspace

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


@router.post("/upload", status_code=201)
async def upload(file: UploadFile = File(...), name: str | None = Form(default=None),
                 service: Service = Depends(get_service), ws: str = Depends(get_workspace)):
    limit = service.limits.max_upload_bytes
    chunks, size = [], 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        size += len(chunk)
        if size > limit:
            raise DQError(f"The file is larger than {limit // (1024 * 1024)} MB.", code="file_too_large")
        chunks.append(chunk)
    return service.upload(ws, file.filename or "dataset.csv", b"".join(chunks), name=name)


@router.post("/samples/{key}", status_code=201)
def load_sample(key: str, service: Service = Depends(get_service), ws: str = Depends(get_workspace)):
    return service.load_sample(ws, key)


@router.get("", response_model=List[DatasetSummary])
def list_datasets(service: Service = Depends(get_service), ws: str = Depends(get_workspace)):
    return service.list_datasets(ws)


@router.get("/{dataset_id}")
def get_dataset(dataset_id: str, service: Service = Depends(get_service), ws: str = Depends(get_workspace)):
    return service.get_dataset(ws, dataset_id)


@router.get("/{dataset_id}/preview")
def preview(dataset_id: str, rows: int = 20, service: Service = Depends(get_service), ws: str = Depends(get_workspace)):
    return service.preview(ws, dataset_id, rows)


@router.get("/{dataset_id}/profile")
def profile(dataset_id: str, target: str | None = None, task_type: str | None = None,
            service: Service = Depends(get_service), ws: str = Depends(get_workspace)):
    return service.profile(ws, dataset_id, target, task_type)


@router.put("/{dataset_id}/schema")
def update_schema(dataset_id: str, body: SchemaUpdate, service: Service = Depends(get_service), ws: str = Depends(get_workspace)):
    overrides = {k: v.model_dump(exclude_none=True) for k, v in body.overrides.items()}
    return service.update_schema(ws, dataset_id, overrides, body.target, body.task_type)



@router.post("/{dataset_id}/quality")
def quality_check(dataset_id: str, target: str | None = None,
                  service: Service = Depends(get_service), ws: str = Depends(get_workspace)):
    """Run pre-training data quality checks (dq4ml.quality) on an uploaded dataset."""
    return service.quality_check(ws, dataset_id, target)


@router.delete("/{dataset_id}")
def delete_dataset(dataset_id: str, service: Service = Depends(get_service), ws: str = Depends(get_workspace)):
    return service.delete_dataset(ws, dataset_id)
