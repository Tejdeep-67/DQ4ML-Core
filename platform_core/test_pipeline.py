import pandas as pd
import numpy as np
from ml_pipeline import MLEvaluator
from experiment_runner import ExperimentRunner
from corruption import MissingValueCorruptor
from research_run import ResearchRunner
from statistics import compare_models
from shap_explainability import compute_shap_importance

def generate_mock_dataset(n_samples=200):
    np.random.seed(42)
    return pd.DataFrame({
        'feature1': np.random.normal(0, 1, n_samples),
        'feature2': np.random.normal(5, 2, n_samples),
        'category': np.random.choice(['A', 'B', 'C'], size=n_samples),
        'target': np.random.choice([0, 1], size=n_samples) # Binary target
    })

def test_ml_pipeline():
    print("--- Testing ML Pipeline ---")
    df = generate_mock_dataset()
    
    models = ['logistic_regression', 'decision_tree', 'random_forest']
    
    for model in models:
        evaluator = MLEvaluator(model_name=model)
        result, clf, X_test, y_test, y_pred = evaluator.evaluate(df, target_col='target')
        
        assert result['model_name'] == model
        assert 'accuracy' in result['metrics']
        assert 'roc_auc' in result['metrics']
        assert result['train_size'] + result['test_size'] == len(df)
        print(f"{model} Evaluation Passed! Accuracy: {result['metrics']['accuracy']:.4f}")
    
    print("ML Pipeline tests complete!\n")

def test_experiment_runner():
    print("--- Testing End-to-End Experiment Runner ---")
    df = generate_mock_dataset()
    
    # 1. Corrupt
    corruptor = MissingValueCorruptor(severity=0.1)
    df_corrupted, corr_meta = corruptor.corrupt(df, target_col='target')
    
    # 2. Run Experiment (Remediation -> ML)
    runner = ExperimentRunner()
    result = runner.run(
        df=df_corrupted,
        target_col='target',
        corruption_type='MissingValues',
        corruption_severity=0.1,
        remediation_strategy='mean',
        model_name='random_forest',
        random_seed=42
    )
    
    # Assert structured format
    assert result['experiment_status'] == "SUCCESS"
    assert result['corruption_metadata']['corruption_type'] == "MissingValues"
    assert result['remediation_metadata']['strategy'] == "mean"
    assert result['ml_evaluation']['model_name'] == "random_forest"
    
    print("End-to-End Experiment Passed!")
    print(f"Final Accuracy: {result['ml_evaluation']['metrics']['accuracy']:.4f}")
    print("\nExperiment Runner tests complete!")
    
def test_statistics():
    print("--- Testing Statistical Analysis ---")
    y_test = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    y_pred1 = [0, 1, 0, 0, 0, 1, 0, 1, 0, 1] # 1 wrong
    y_pred2 = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0] # all wrong
    
    res = compare_models(y_test, y_pred1, y_pred2)
    assert res["status"] == "SUCCESS"
    assert "p_value" in res
    assert res["significant"] == True
    print("Statistical Analysis tests passed!")
    
def test_research_run():
    print("--- Testing Grouped Research Run ---")
    df = generate_mock_dataset()
    
    runner = ResearchRunner()
    result = runner.run_grouped(
        df=df,
        target_col='target',
        corruption_type='MissingValues',
        corruption_severity=0.1,
        remediation_strategy='mean',
        model_name='random_forest',
        random_seed=42
    )
    
    assert result["experiment_status"] == "SUCCESS"
    assert "baseline" in result
    assert "corrupted" in result
    assert "remediated" in result
    assert "statistical_analysis_results" in result
    assert "shap_results" in result
    
    # Ensure stats are populated
    assert "baseline_vs_corrupted" in result["statistical_analysis_results"]
    assert "corrupted_vs_remediated" in result["statistical_analysis_results"]
    
    # Ensure SHAP is populated
    assert "baseline" in result["shap_results"]
    assert "feature_importance" in result["shap_results"]["baseline"]
    
    print("Research Run tests passed!")

if __name__ == '__main__':
    test_ml_pipeline()
    test_experiment_runner()
    test_statistics()
    test_research_run()
    print("All tests passed successfully!")
