import pandas as pd
import numpy as np
from experiment_runner import ExperimentRunner

def generate_mock_dataset(n_samples=300):
    np.random.seed(42)
    return pd.DataFrame({
        'feature1': np.random.normal(0, 1, n_samples),
        'feature2': np.random.normal(5, 2, n_samples),
        'feature3': np.random.normal(-5, 1, n_samples),
        'category': np.random.choice(['A', 'B', 'C'], size=n_samples),
        'target': np.random.choice([0, 1], size=n_samples)
    })

def test_full_experiment():
    print("--- Testing Complete Experiment Runner ---")
    df = generate_mock_dataset()
    runner = ExperimentRunner()
    
    result = runner.run(
        df=df,
        target_col='target',
        corruption_type='MissingValues',
        corruption_severity=0.1,
        remediation_strategy='mean',
        model_name='random_forest',
        random_seed=123,
        dataset_name='mock_data'
    )
    
    assert result['experiment_status'] == "SUCCESS"
    assert 'experiment_id' in result
    assert 'timestamp' in result
    assert result['ml_evaluation']['model_name'] == 'random_forest'
    assert result['corruption_metadata']['severity'] == 0.1
    print("Full experiment passed successfully!")

def test_different_strategies():
    print("--- Testing Different Remediation Strategies ---")
    df = generate_mock_dataset()
    runner = ExperimentRunner()
    
    # KNN Imputation
    res1 = runner.run(
        df=df, target_col='target', corruption_type='MissingValues', 
        corruption_severity=0.2, remediation_strategy='knn', model_name='logistic_regression'
    )
    assert res1['experiment_status'] == "SUCCESS"
    assert res1['remediation_metadata']['strategy'] == 'knn'
    
    # IQR Outliers
    res2 = runner.run(
        df=df, target_col='target', corruption_type='Outliers', 
        corruption_severity=0.05, remediation_strategy='iqr', model_name='decision_tree'
    )
    assert res2['experiment_status'] == "SUCCESS"
    assert res2['remediation_metadata']['strategy'] == 'iqr'
    
    # SMOTE Class Imbalance
    df_imbalanced = pd.DataFrame({
        'f1': np.random.rand(100),
        'f2': np.random.rand(100),
        'target': [0]*80 + [1]*20
    })
    res3 = runner.run(
        df=df_imbalanced, target_col='target', corruption_type='ClassImbalance', 
        corruption_severity=0.5, remediation_strategy='smote', model_name='random_forest'
    )
    assert res3['experiment_status'] == "SUCCESS"
    assert res3['remediation_metadata']['strategy'] == 'smote'
    print("Different strategies passed successfully!")

def test_different_severities():
    print("--- Testing Different Severities ---")
    df = generate_mock_dataset()
    runner = ExperimentRunner()
    
    res1 = runner.run(df=df, target_col='target', corruption_type='MissingValues', corruption_severity=0.1, remediation_strategy='mean', model_name='logistic_regression')
    res2 = runner.run(df=df, target_col='target', corruption_type='MissingValues', corruption_severity=0.5, remediation_strategy='mean', model_name='logistic_regression')
    
    assert res1['corruption_metadata']['cells_corrupted'] < res2['corruption_metadata']['cells_corrupted']
    print("Different severities passed successfully!")

def test_reproducibility():
    print("--- Testing Reproducibility ---")
    df = generate_mock_dataset()
    runner = ExperimentRunner()
    
    res1 = runner.run(df=df, target_col='target', corruption_type='Outliers', corruption_severity=0.1, remediation_strategy='z-score', model_name='decision_tree', random_seed=42)
    res2 = runner.run(df=df, target_col='target', corruption_type='Outliers', corruption_severity=0.1, remediation_strategy='z-score', model_name='decision_tree', random_seed=42)
    
    # Check that metrics are completely identical
    assert res1['ml_evaluation']['metrics']['accuracy'] == res2['ml_evaluation']['metrics']['accuracy']
    assert res1['ml_evaluation']['metrics']['f1_score'] == res2['ml_evaluation']['metrics']['f1_score']
    print("Reproducibility passed successfully!")

def test_invalid_configurations():
    print("--- Testing Invalid Configurations ---")
    df = generate_mock_dataset()
    runner = ExperimentRunner()
    
    # Invalid model
    res1 = runner.run(df=df, target_col='target', corruption_type='MissingValues', corruption_severity=0.1, remediation_strategy='mean', model_name='invalid_model')
    assert res1['experiment_status'] == "FAILED"
    assert "Unsupported model" in res1['error_message']
    
    # Invalid severity
    res2 = runner.run(df=df, target_col='target', corruption_type='MissingValues', corruption_severity=5.0, remediation_strategy='mean', model_name='logistic_regression')
    assert res2['experiment_status'] == "FAILED"
    
    print("Invalid configurations caught successfully!")

if __name__ == '__main__':
    test_full_experiment()
    test_different_strategies()
    test_different_severities()
    test_reproducibility()
    test_invalid_configurations()
    print("\nAll Experiment Runner tests passed successfully!")
