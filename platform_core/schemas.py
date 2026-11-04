from pydantic import BaseModel
from typing import Optional, Dict, Any, List

class ExperimentRequest(BaseModel):
    file_id: str
    dataset_name: str
    target_column: str
    corruption_type: str
    corruption_severity: float
    remediation_strategy: str
    model_name: str
    random_seed: int = 42
    
class UploadResponse(BaseModel):
    file_id: str
    filename: str

class OptionsResponse(BaseModel):
    options: List[str]
