from typing import List

from fastapi import APIRouter, Depends

from dq4ml.service import Service

from ..schemas import ExperimentSummary
from .deps import get_service, get_workspace

router = APIRouter(prefix="/api/history", tags=["history"])


@router.get("", response_model=List[ExperimentSummary])
def history(search: str | None = None, issue: str | None = None, model: str | None = None, task_type: str | None = None,
            status: str | None = None, dataset_id: str | None = None, study_id: str | None = None, limit: int = 500,
            service: Service = Depends(get_service), ws: str = Depends(get_workspace)):
    return service.history(ws, search=search, issue=issue, model=model, task_type=task_type, status=status,
                           dataset_id=dataset_id, study_id=study_id, limit=limit)


@router.get("/{experiment_id}")
def history_item(experiment_id: str, service: Service = Depends(get_service), ws: str = Depends(get_workspace)):
    return service.get_experiment(ws, experiment_id)


@router.delete("/{experiment_id}")
def delete_item(experiment_id: str, service: Service = Depends(get_service), ws: str = Depends(get_workspace)):
    return service.delete_experiment(ws, experiment_id)


@router.delete("")
def clear(confirm: bool = False, service: Service = Depends(get_service), ws: str = Depends(get_workspace)):
    from dq4ml.errors import DQError
    if not confirm:
        raise DQError("Pass confirm=true to delete the whole experiment history.", code="confirm_required")
    return service.clear_history(ws)
