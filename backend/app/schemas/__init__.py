"""Request and response schemas for the REST API (shown in Swagger UI at /docs)."""
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ColumnOverride(BaseModel):
    type: Optional[Literal["numeric", "categorical"]] = None
    role: Optional[Literal["feature", "excluded"]] = None


class SchemaUpdate(BaseModel):
    overrides: Dict[str, ColumnOverride] = Field(default_factory=dict)
    target: Optional[str] = None
    task_type: Optional[Literal["classification", "regression"]] = None


class CorruptionConfig(BaseModel):
    mode: Literal["inject", "none"] = "inject"
    severity: Literal["low", "medium", "high", "custom", "none"] = "medium"
    value: Optional[float] = None
    columns: Optional[List[str]] = None
    strategy: Optional[Literal["random", "columnwise"]] = None
    method: Optional[Literal["extreme", "iqr"]] = None
    magnitude: Optional[float] = None
    minority_class: Optional[str] = None
    duplicate_mode: Optional[Literal["mixed", "exact"]] = None


class RemediationConfig(BaseModel):
    method: str
    params: Dict[str, Any] = Field(default_factory=dict)
    columns: Optional[List[str]] = None


class ModelConfig(BaseModel):
    name: str
    params: Dict[str, Any] = Field(default_factory=dict)


class SplitConfig(BaseModel):
    test_size: float = 0.2
    seed: int = 42


class ExplainConfig(BaseModel):
    enabled: bool = True
    rows: int = 100
    kernel_samples: int = 512


class ExperimentConfig(BaseModel):
    dataset_id: str
    target: str
    task_type: Optional[Literal["classification", "regression"]] = None
    issue: Literal["missing", "outliers", "duplicates", "mislabeled", "imbalance"]
    corruption: CorruptionConfig = Field(default_factory=CorruptionConfig)
    remediation: RemediationConfig
    model: ModelConfig
    split: SplitConfig = Field(default_factory=SplitConfig)
    repeats: int = 1
    primary_metric: Optional[str] = None
    positive_label: Optional[str] = None
    explain: ExplainConfig = Field(default_factory=ExplainConfig)
    label: Optional[str] = None
    study_id: Optional[str] = None

    def engine_dict(self):
        d = self.model_dump()
        # drop unset optional corruption fields so engine defaults apply
        d["corruption"] = {k: v for k, v in d["corruption"].items() if v is not None}
        return d




class PaperStudyConfig(BaseModel):
    dataset_id: str
    target: str
    issue: Literal["missing", "outliers", "duplicates", "mislabeled"]
    severity: Literal["low", "medium", "high"] = "medium"
    strategy_1: Optional[str] = None
    strategy_2: Optional[str] = None
    strategy_1_params: Dict[str, Any] = Field(default_factory=dict)
    strategy_2_params: Dict[str, Any] = Field(default_factory=dict)
    models: Optional[List[str]] = None
    test_size: float = 0.2
    seed: int = 42
    repeats: int = 5
    primary_metric: Literal["accuracy", "precision", "recall", "f1", "roc_auc"] = "f1"
    positive_label: Optional[str] = None
    duplicate_mode: Literal["mixed", "exact"] = "mixed"
    include_severity_sweep: bool = False
    max_rows: Optional[int] = None
    label: Optional[str] = None
    study_id: Optional[str] = None


class CompareRequest(BaseModel):
    ids: List[str]


class DatasetSummary(BaseModel):
    id: str
    name: str
    filename: str
    rows: int
    columns: int
    size_bytes: int
    sha256: str
    encoding: str
    delimiter: str
    created_at: str
    target: Optional[str] = None
    task_type: Optional[str] = None


class ExperimentSummary(BaseModel):
    id: str
    dataset_id: Optional[str]
    dataset_name: str
    study_id: Optional[str]
    label: Optional[str]
    status: str
    created_at: str
    finished_at: Optional[str]
    duration_ms: Optional[float]
    task_type: Optional[str]
    target: Optional[str]
    issue: Optional[str]
    severity: Optional[str]
    severity_value: Optional[float]
    remediation: Optional[str]
    model: Optional[str]
    seed: Optional[int]
    repeats: Optional[int]
    primary_metric: Optional[str]
    baseline_score: Optional[float]
    corrupted_score: Optional[float]
    remediated_score: Optional[float]
    recovery_pct: Optional[float]
    recovery_status: Optional[str]
    engine: Optional[str]
    error: Optional[str]


class ErrorBody(BaseModel):
    code: str
    message: str
    details: Optional[Any] = None


class ErrorResponse(BaseModel):
    error: ErrorBody
