import pandas as pd
import uuid
from datetime import datetime
from typing import Dict, Any, Optional

from corruption import MissingValueCorruptor, OutlierCorruptor, ClassImbalanceCorruptor
from remediation import MissingValueRemediator, OutlierRemediator, ClassImbalanceRemediator
from ml_pipeline import MLEvaluator

class ExperimentRunner:
    """
    Executes an end-to-end reproducible experiment: 
    Clean Dataset -> Corruption -> Remediation -> ML Evaluation.
    """
    def __init__(self):
        pass

    def run(self, 
            df: pd.DataFrame, 
            target_col: str,
            corruption_type: str,
            corruption_severity: float,
            remediation_strategy: str,
            model_name: str,
            random_seed: int = 42,
            corruption_kwargs: Optional[Dict[str, Any]] = None,
            remediation_kwargs: Optional[Dict[str, Any]] = None,
            dataset_name: str = "unknown",
            return_internal: bool = False) -> Any:
        """
        Runs the full end-to-end experiment.
        Returns a structured, serializable experiment result.
        """
        experiment_id = str(uuid.uuid4())
        timestamp = datetime.utcnow().isoformat()
        
        corruption_kwargs = corruption_kwargs or {}
        remediation_kwargs = remediation_kwargs or {}
        
        try:
            # 1. Corruption Phase
            corruptor = None
            if corruption_type == 'MissingValues':
                corruptor = MissingValueCorruptor(severity=corruption_severity, random_state=random_seed, **corruption_kwargs)
            elif corruption_type == 'Outliers':
                corruptor = OutlierCorruptor(severity=corruption_severity, random_state=random_seed, **corruption_kwargs)
            elif corruption_type == 'ClassImbalance':
                corruptor = ClassImbalanceCorruptor(severity=corruption_severity, random_state=random_seed, **corruption_kwargs)
            elif corruption_type == 'None':
                df_corrupted = df.copy()
                corruption_metadata = {"corruption_type": "None"}
            else:
                raise ValueError(f"Unknown corruption_type: {corruption_type}")
                
            if corruptor:
                df_corrupted, corruption_metadata = corruptor.corrupt(df, target_col=target_col)
                if "error" in corruption_metadata:
                    raise ValueError(f"Corruption failed: {corruption_metadata['error']}")
            
            # 2. Remediation Phase
            remediator = None
            if remediation_strategy == 'None':
                df_remediated = df_corrupted.copy()
                remediation_metadata = {"strategy": "None"}
            elif corruption_type == 'MissingValues':
                remediator = MissingValueRemediator(strategy=remediation_strategy, **remediation_kwargs)
            elif corruption_type == 'Outliers':
                remediator = OutlierRemediator(strategy=remediation_strategy, random_state=random_seed, **remediation_kwargs)
            elif corruption_type == 'ClassImbalance':
                remediator = ClassImbalanceRemediator(strategy=remediation_strategy, random_state=random_seed, **remediation_kwargs)
            else:
                # If remediation is requested but doesn't match corruption type structure cleanly,
                # we assume standard mapping based on strategy names, or fail. 
                # For this MVP, we map by the known valid strategies.
                raise ValueError(f"Mismatched or unknown remediation strategy for corruption type: {remediation_strategy}")
                
            if remediator:
                df_remediated, remediation_metadata = remediator.remediate(df_corrupted, target_col=target_col)
                if "error" in remediation_metadata:
                    raise ValueError(f"Remediation failed: {remediation_metadata['error']}")
            
            # 3. ML Evaluation Phase
            evaluator = MLEvaluator(model_name=model_name, random_state=random_seed)
            ml_metadata, clf, X_test, y_test, y_pred = evaluator.evaluate(df_remediated, target_col=target_col)
            
            status = "SUCCESS"
            error_message = None
            
        except Exception as e:
            status = "FAILED"
            error_message = str(e)
            corruption_metadata = locals().get('corruption_metadata', {})
            remediation_metadata = locals().get('remediation_metadata', {})
            ml_metadata = {}
            clf, X_test, y_test, y_pred = None, None, None, None
        
        # 4. Compile structured serializable result
        result = {
            "experiment_id": experiment_id,
            "timestamp": timestamp,
            "dataset_info": {
                "name": dataset_name,
                "original_shape": df.shape
            },
            "target_column": target_col,
            "corruption_type": corruption_type,
            "corruption_severity": corruption_severity,
            "remediation_strategy": remediation_strategy,
            "model_name": model_name,
            "random_seed": random_seed,
            "corruption_metadata": corruption_metadata,
            "remediation_metadata": remediation_metadata,
            "ml_evaluation": ml_metadata,
            "experiment_status": status
        }
        
        if error_message:
            result["error_message"] = error_message
            
        if return_internal:
            return result, clf, X_test, y_test, y_pred
        return result
