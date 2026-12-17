from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool

from dq4ml.service import Service

from ..schemas import CompareRequest, ExperimentConfig, PaperStudyConfig
from .deps import get_service, get_workspace

router = APIRouter(prefix="/api/experiments", tags=["experiments"])


@router.post("/validate")
def validate(cfg: ExperimentConfig, service: Service = Depends(get_service), ws: str = Depends(get_workspace)):
    """Check a configuration and return it with defaults filled in."""
    return service.validate_config(ws, cfg.engine_dict())


@router.post("/corrupt")
def corrupt(cfg: ExperimentConfig, service: Service = Depends(get_service), ws: str = Depends(get_workspace)):
    """Preview the corruption (and the matching remediation) on the training split without saving anything."""
    return service.corrupt_preview(ws, cfg.engine_dict())


@router.post("/remediate")
def remediate(cfg: ExperimentConfig, service: Service = Depends(get_service), ws: str = Depends(get_workspace)):
    """Same preview as /corrupt; the remediation report is included in the response."""
    return service.corrupt_preview(ws, cfg.engine_dict())


@router.post("/run", status_code=201)
async def run(cfg: ExperimentConfig, service: Service = Depends(get_service), ws: str = Depends(get_workspace)):
    """Run baseline, corrupted and remediated conditions and save the experiment."""
    return await run_in_threadpool(service.run, ws, cfg.engine_dict())



@router.post("/study", status_code=201)
async def run_study(cfg: PaperStudyConfig, service: Service = Depends(get_service), ws: str = Depends(get_workspace)):
    """Run the full paper-matched Controlled Experiment Study (Clean vs Degraded vs Strategy 1 vs Strategy 2 across 5 models)."""
    return await run_in_threadpool(service.run_study, ws, cfg.model_dump())


@router.post("/compare")
def compare(body: CompareRequest, service: Service = Depends(get_service), ws: str = Depends(get_workspace)):
    return service.compare(ws, body.ids)


@router.get("/{experiment_id}/results")
def results(experiment_id: str, service: Service = Depends(get_service), ws: str = Depends(get_workspace)):
    return service.get_experiment(ws, experiment_id)


@router.get("/{experiment_id}/corruption")
def corruption(experiment_id: str, service: Service = Depends(get_service), ws: str = Depends(get_workspace)):
    return service.experiment_section(ws, experiment_id, "corruption")


@router.get("/{experiment_id}/remediation")
def remediation(experiment_id: str, service: Service = Depends(get_service), ws: str = Depends(get_workspace)):
    return service.experiment_section(ws, experiment_id, "remediation")


@router.get("/{experiment_id}/analysis")
def analysis(experiment_id: str, service: Service = Depends(get_service), ws: str = Depends(get_workspace)):
    return service.experiment_section(ws, experiment_id, "analysis")


@router.get("/{experiment_id}/shap")
def shap(experiment_id: str, service: Service = Depends(get_service), ws: str = Depends(get_workspace)):
    return service.experiment_section(ws, experiment_id, "shap")
