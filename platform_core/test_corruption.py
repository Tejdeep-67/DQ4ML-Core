import pandas as pd
import numpy as np
from corruption import MissingValueCorruptor, OutlierCorruptor, ClassImbalanceCorruptor

def test_missing_values():
    print("--- Testing Missing Value Corruption ---")
    df = pd.DataFrame({
        'A': range(100),
        'B': range(100, 200),
        'target': [0]*50 + [1]*50
    })
    
    # Original should have 0 NaNs
    assert df.isna().sum().sum() == 0, "Original DF should have no NaNs."
    
    corruptor = MissingValueCorruptor(severity=0.1, random_state=42)
    df_corrupted, meta = corruptor.corrupt(df, target_col='target')
    
    # Check original unchanged
    assert df.isna().sum().sum() == 0, "Original DF was modified!"
    
    # Target column shouldn't have NaNs
    assert df_corrupted['target'].isna().sum() == 0, "Target column corrupted!"
    
    # Check severity
    total_cells = 100 * 2 # excluding target
    expected_nans = int(total_cells * 0.1)
    actual_nans = df_corrupted.isna().sum().sum()
    print(f"Missing Values: Expected ~{expected_nans}, Actual {actual_nans}")
    assert actual_nans == expected_nans, "Severity not applied correctly."
    
    print("Metadata:", meta)
    print("Missing Value Corruption Test Passed!\n")

def test_outliers():
    print("--- Testing Outlier Corruption ---")
    df = pd.DataFrame({
        'A': np.random.normal(0, 1, 100),
        'B': np.random.normal(5, 2, 100),
        'target': [0]*50 + [1]*50
    })
    
    original_mean_A = df['A'].mean()
    
    corruptor = OutlierCorruptor(severity=0.1, random_state=42, multiplier=10.0)
    df_corrupted, meta = corruptor.corrupt(df, target_col='target')
    
    # Check original unchanged
    assert df['A'].mean() == original_mean_A, "Original DF was modified!"
    
    # Check target unchanged
    assert (df['target'] == df_corrupted['target']).all(), "Target column was corrupted!"
    
    # Verify there are extreme values now
    max_A_orig = df['A'].abs().max()
    max_A_corr = df_corrupted['A'].abs().max()
    max_B_orig = df['B'].abs().max()
    max_B_corr = df_corrupted['B'].abs().max()
    
    print(f"Max abs values - Orig A: {max_A_orig:.2f}, Corr A: {max_A_corr:.2f}")
    print(f"Max abs values - Orig B: {max_B_orig:.2f}, Corr B: {max_B_corr:.2f}")
    
    assert max_A_corr > max_A_orig or max_B_corr > max_B_orig, "No outliers injected!"
    
    print("Metadata:", meta)
    print("Outlier Corruption Test Passed!\n")

def test_class_imbalance():
    print("--- Testing Class Imbalance Corruption ---")
    # Initial balance: 80 vs 20
    df = pd.DataFrame({
        'A': range(100),
        'target': [0]*80 + [1]*20
    })
    
    assert len(df) == 100
    assert df['target'].value_counts()[1] == 20
    
    # Drop 50% of minority class
    corruptor = ClassImbalanceCorruptor(severity=0.5, random_state=42)
    df_corrupted, meta = corruptor.corrupt(df, target_col='target')
    
    # Check original unchanged
    assert len(df) == 100, "Original DF was modified!"
    assert df['target'].value_counts()[1] == 20, "Original DF target was modified!"
    
    # Check new distribution
    assert len(df_corrupted) == 90, "Row count incorrect after dropping minority."
    assert df_corrupted['target'].value_counts()[1] == 10, "Minority class not dropped correctly."
    assert df_corrupted['target'].value_counts()[0] == 80, "Majority class was altered!"
    
    print("Metadata:", meta)
    print("Class Imbalance Corruption Test Passed!\n")

if __name__ == '__main__':
    test_missing_values()
    test_outliers()
    test_class_imbalance()
    print("All Corruption Tests Passed Successfully!")
