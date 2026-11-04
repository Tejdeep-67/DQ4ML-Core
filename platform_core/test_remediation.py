import pandas as pd
import numpy as np
from remediation import MissingValueRemediator, OutlierRemediator, ClassImbalanceRemediator

def test_missing_value_remediator():
    print("--- Testing Missing Value Remediation ---")
    df = pd.DataFrame({
        'A': [1.0, 2.0, np.nan, 4.0, 5.0],
        'B': [10.0, np.nan, 30.0, 40.0, 50.0],
        'target': [0, 1, 0, 1, 0]
    })
    
    # Test Mean
    rem_mean = MissingValueRemediator(strategy='mean')
    df_mean, meta_mean = rem_mean.remediate(df, target_col='target')
    assert df_mean.isna().sum().sum() == 0
    assert df_mean['A'].iloc[2] == 3.0 # Mean of [1,2,4,5]
    print(f"Mean Imputation Passed: {meta_mean}")

    # Test Median
    rem_median = MissingValueRemediator(strategy='median')
    df_median, meta_median = rem_median.remediate(df, target_col='target')
    assert df_median.isna().sum().sum() == 0
    print(f"Median Imputation Passed: {meta_median}")

    # Test KNN
    rem_knn = MissingValueRemediator(strategy='knn', n_neighbors=2)
    df_knn, meta_knn = rem_knn.remediate(df, target_col='target')
    assert df_knn.isna().sum().sum() == 0
    print(f"KNN Imputation Passed: {meta_knn}\n")

def test_outlier_remediator():
    print("--- Testing Outlier Remediation ---")
    df = pd.DataFrame({
        'A': np.random.normal(0, 1, 99).tolist() + [100.0], # 1 extreme outlier
        'target': [0]*50 + [1]*50
    })
    
    # IQR
    rem_iqr = OutlierRemediator(strategy='iqr', threshold=1.5)
    df_iqr, meta_iqr = rem_iqr.remediate(df, target_col='target')
    assert df_iqr['A'].max() < 100.0
    print(f"IQR Capping Passed: {meta_iqr}")

    # Z-score
    rem_z = OutlierRemediator(strategy='z-score', threshold=3.0)
    df_z, meta_z = rem_z.remediate(df, target_col='target')
    assert df_z['A'].max() < 100.0
    print(f"Z-score Capping Passed: {meta_z}")

    # Isolation Forest
    rem_if = OutlierRemediator(strategy='isolation_forest', contamination=0.05)
    df_if, meta_if = rem_if.remediate(df, target_col='target')
    assert len(df_if) < 100
    assert df_if['A'].max() < 100.0
    print(f"Isolation Forest Passed: {meta_if}\n")

def test_class_imbalance_remediator():
    print("--- Testing Class Imbalance Remediation ---")
    df = pd.DataFrame({
        'A': np.random.rand(100),
        'B': np.random.rand(100),
        'target': [0]*80 + [1]*20
    })
    
    # ROS
    rem_ros = ClassImbalanceRemediator(strategy='random_oversampling')
    df_ros, meta_ros = rem_ros.remediate(df, target_col='target')
    assert df_ros['target'].value_counts()[0] == df_ros['target'].value_counts()[1]
    assert len(df_ros) == 160
    print(f"ROS Passed: {meta_ros}")

    # RUS
    rem_rus = ClassImbalanceRemediator(strategy='random_undersampling')
    df_rus, meta_rus = rem_rus.remediate(df, target_col='target')
    assert df_rus['target'].value_counts()[0] == df_rus['target'].value_counts()[1]
    assert len(df_rus) == 40
    print(f"RUS Passed: {meta_rus}")

    # SMOTE
    rem_smote = ClassImbalanceRemediator(strategy='smote')
    df_smote, meta_smote = rem_smote.remediate(df, target_col='target')
    assert df_smote['target'].value_counts()[0] == df_smote['target'].value_counts()[1]
    assert len(df_smote) == 160
    print(f"SMOTE Passed: {meta_smote}\n")

if __name__ == '__main__':
    test_missing_value_remediator()
    test_outlier_remediator()
    test_class_imbalance_remediator()
    print("All Remediation Tests Passed Successfully!")
