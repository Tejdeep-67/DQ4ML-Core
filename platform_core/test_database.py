import os
import uuid
import datetime
from database import DatabaseManager

def test_database():
    print("--- Testing Database Manager ---")
    
    # Use an in-memory database for testing
    db = DatabaseManager("sqlite:///:memory:")
    
    print("Database initialized successfully.")
    
    # Mock result from the ExperimentRunner
    mock_result = {
        "experiment_id": str(uuid.uuid4()),
        "timestamp": datetime.datetime.utcnow().isoformat(),
        "dataset_info": {
            "name": "mock_data.csv",
            "original_shape": (1000, 10)
        },
        "target_column": "target",
        "corruption_type": "MissingValues",
        "corruption_severity": 0.2,
        "remediation_strategy": "mean",
        "model_name": "random_forest",
        "random_seed": 42,
        "corruption_metadata": {"cells_corrupted": 200},
        "remediation_metadata": {"strategy": "mean", "columns": ["f1", "f2"]},
        "ml_evaluation": {
            "metrics": {
                "accuracy": 0.85,
                "f1_score": 0.84
            }
        },
        "statistical_analysis_results": {
            "p_value": 0.04,
            "significant": True
        },
        "shap_results": {
            "feature_importance": {"f1": 0.5, "f2": 0.3}
        },
        "experiment_status": "SUCCESS"
    }
    
    # 1. Create experiment record
    exp_id = db.save_experiment(mock_result)
    assert exp_id == mock_result['experiment_id']
    print(f"Experiment {exp_id} saved successfully.")
    
    # 2. Retrieve experiment record
    retrieved = db.get_experiment(exp_id)
    assert retrieved is not None
    assert retrieved['dataset_name'] == "mock_data.csv"
    assert retrieved['dataset_shape'] == (1000, 10)
    assert retrieved['corruption_type'] == "MissingValues"
    print("Experiment retrieved successfully.")
    
    # 3. Check JSON fields (metrics, stats, shap)
    assert retrieved['evaluation_metrics']['accuracy'] == 0.85
    assert retrieved['statistical_analysis_results']['p_value'] == 0.04
    assert retrieved['shap_results']['feature_importance']['f1'] == 0.5
    print("JSON fields (metrics, stats, shap) stored and retrieved successfully.")
    
    # 4. Create an errored record
    error_result = {
        "experiment_id": str(uuid.uuid4()),
        "dataset_info": {"name": "bad_data.csv"},
        "experiment_status": "FAILED",
        "error_message": "ValueError: Unsupported model"
    }
    error_id = db.save_experiment(error_result)
    retrieved_err = db.get_experiment(error_id)
    assert retrieved_err['experiment_status'] == "FAILED"
    assert "ValueError" in retrieved_err['error_message']
    print("Errored experiment record saved and retrieved successfully.")
    
    # 5. Get all
    all_exps = db.get_all_experiments()
    assert len(all_exps) == 2
    print(f"Retrieved all {len(all_exps)} experiments successfully.")
    
    print("\nDatabase tests complete!")

if __name__ == '__main__':
    test_database()
