import pandas as pd
import uuid
from datetime import datetime
from typing import Dict, Any, Optional

from experiment_runner import ExperimentRunner
from shap_explainability import compute_shap_importance
from statistics import compare_models

class ResearchRunner:
    """
    Executes a Grouped Research Run:
    Baseline -> Corrupted -> Remediated.
    """
    def __init__(self):
        self.experiment_runner = ExperimentRunner()
        
    def run_grouped(self,
                    df: pd.DataFrame, 
                    target_col: str,
                    corruption_type: str,
                    corruption_severity: float,
                    remediation_strategy: str,
                    model_name: str,
                    random_seed: int = 42,
                    dataset_name: str = "unknown") -> Dict[str, Any]:
                        
        run_id = str(uuid.uuid4())
        timestamp = datetime.utcnow().isoformat()
        
        # 1. Baseline
        b_res, b_clf, b_X, b_y, b_pred = self.experiment_runner.run(
            df=df, target_col=target_col,
            corruption_type='None', corruption_severity=0.0,
            remediation_strategy='None', model_name=model_name,
            random_seed=random_seed, dataset_name=dataset_name,
            return_internal=True
        )
        
        # 2. Corrupted
        c_res, c_clf, c_X, c_y, c_pred = self.experiment_runner.run(
            df=df, target_col=target_col,
            corruption_type=corruption_type, corruption_severity=corruption_severity,
            remediation_strategy='None', model_name=model_name,
            random_seed=random_seed, dataset_name=dataset_name,
            return_internal=True
        )
        
        # 3. Remediated
        r_res, r_clf, r_X, r_y, r_pred = self.experiment_runner.run(
            df=df, target_col=target_col,
            corruption_type=corruption_type, corruption_severity=corruption_severity,
            remediation_strategy=remediation_strategy, model_name=model_name,
            random_seed=random_seed, dataset_name=dataset_name,
            return_internal=True
        )
        
        # 4. Statistical Analysis
        stats_results = {}
        if b_res["experiment_status"] == "SUCCESS" and c_res["experiment_status"] == "SUCCESS":
            stats_results["baseline_vs_corrupted"] = compare_models(b_y, b_pred, c_pred, "Baseline", "Corrupted")
            
        if c_res["experiment_status"] == "SUCCESS" and r_res["experiment_status"] == "SUCCESS":
            stats_results["corrupted_vs_remediated"] = compare_models(c_y, c_pred, r_pred, "Corrupted", "Remediated")
            
        if b_res["experiment_status"] == "SUCCESS" and r_res["experiment_status"] == "SUCCESS":
            stats_results["baseline_vs_remediated"] = compare_models(b_y, b_pred, r_pred, "Baseline", "Remediated")
            
        # 5. SHAP Explainability
        shap_results = {}
        if b_clf is not None:
            shap_results["baseline"] = compute_shap_importance(b_clf, b_X)
        if c_clf is not None:
            shap_results["corrupted"] = compute_shap_importance(c_clf, c_X)
        if r_clf is not None:
            shap_results["remediated"] = compute_shap_importance(r_clf, r_X)
            
        # Inject SHAP and Stats directly into the inner experiment results for backward compatibility 
        # (or just store them at the root of the Research Run)
        if "baseline" in shap_results:
            b_res["shap_results"] = shap_results["baseline"]
        if "corrupted" in shap_results:
            c_res["shap_results"] = shap_results["corrupted"]
        if "remediated" in shap_results:
            r_res["shap_results"] = shap_results["remediated"]
            
        return {
            "research_run_id": run_id,
            "timestamp": timestamp,
            "dataset_info": b_res.get("dataset_info"),
            "target_column": target_col,
            "corruption_type": corruption_type,
            "corruption_severity": corruption_severity,
            "remediation_strategy": remediation_strategy,
            "model_name": model_name,
            "random_seed": random_seed,
            "baseline": b_res,
            "corrupted": c_res,
            "remediated": r_res,
            "statistical_analysis_results": stats_results,
            "shap_results": shap_results,
            "experiment_status": "SUCCESS" if (b_res["experiment_status"] == "SUCCESS" and r_res["experiment_status"] == "SUCCESS") else "FAILED"
        }
