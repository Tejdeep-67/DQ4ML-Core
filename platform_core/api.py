import os
import uuid
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import Dict, Any

from schemas import ExperimentRequest, UploadResponse, OptionsResponse
from dataset_profiler import DatasetProfiler
from experiment_runner import ExperimentRunner
from database import DatabaseManager

app = FastAPI(
    title="Data Quality Remediation API",
    description="API for running tabular machine learning data quality experiments.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Initialize database
db_manager = DatabaseManager("sqlite:///experiments.db")

@app.post("/upload", response_model=UploadResponse)
async def upload_dataset(file: UploadFile = File(...)):
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")
        
    file_id = str(uuid.uuid4())
    file_path = os.path.join(UPLOAD_DIR, f"{file_id}.csv")
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    return UploadResponse(file_id=file_id, filename=file.filename)

@app.get("/profile/{file_id}")
def profile_dataset(file_id: str, target_col: str = None):
    file_path = os.path.join(UPLOAD_DIR, f"{file_id}.csv")
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Dataset not found.")
        
    try:
        df = DatasetProfiler.load_csv(file_path)
        profile = DatasetProfiler.profile(df, target_col=target_col)
        return profile
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/corruptions", response_model=OptionsResponse)
def get_corruptions():
    return OptionsResponse(options=["None", "MissingValues", "Outliers", "ClassImbalance"])

@app.get("/remediations", response_model=OptionsResponse)
def get_remediations():
    return OptionsResponse(options=["None", "mean", "median", "knn", "iqr", "z-score", "isolation_forest", "random_oversampling", "random_undersampling", "smote"])

@app.get("/models", response_model=OptionsResponse)
def get_models():
    return OptionsResponse(options=["logistic_regression", "decision_tree", "random_forest"])

from research_run import ResearchRunner

@app.post("/experiment")
def run_experiment(req: ExperimentRequest):
    file_path = os.path.join(UPLOAD_DIR, f"{req.file_id}.csv")
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Dataset not found.")
        
    try:
        df = DatasetProfiler.load_csv(file_path)
        
        runner = ResearchRunner()
        result = runner.run_grouped(
            df=df,
            target_col=req.target_column,
            corruption_type=req.corruption_type,
            corruption_severity=req.corruption_severity,
            remediation_strategy=req.remediation_strategy,
            model_name=req.model_name,
            random_seed=req.random_seed,
            dataset_name=req.dataset_name
        )
        
        # Save to DB
        exp_id = db_manager.save_research_run(result)
        result["research_run_id"] = exp_id
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/experiments")
def list_experiments():
    return db_manager.get_all_research_runs()

@app.get("/experiments/{exp_id}")
def get_experiment(exp_id: str):
    record = db_manager.get_research_run(exp_id)
    if not record:
        # Fallback to single experiment for backward compatibility if needed
        record = db_manager.get_experiment(exp_id)
        if not record:
            raise HTTPException(status_code=404, detail="Experiment not found.")
    return record

@app.get("/experiments/{exp_id}/stats")
def get_experiment_stats(exp_id: str):
    record = db_manager.get_research_run(exp_id)
    if not record:
        record = db_manager.get_experiment(exp_id)
        if not record:
            raise HTTPException(status_code=404, detail="Experiment not found.")
    return record.get("statistical_analysis_results", {})

@app.get("/experiments/{exp_id}/shap")
def get_experiment_shap(exp_id: str):
    record = db_manager.get_research_run(exp_id)
    if not record:
        record = db_manager.get_experiment(exp_id)
        if not record:
            raise HTTPException(status_code=404, detail="Experiment not found.")
    return record.get("shap_results", {})
