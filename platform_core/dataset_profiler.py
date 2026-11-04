import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List

class DatasetProfiler:
    """
    Handles loading, validating, and profiling of tabular datasets.
    """

    @staticmethod
    def load_csv(filepath: str) -> pd.DataFrame:
        """
        Load a CSV file into a Pandas DataFrame.
        """
        try:
            df = pd.read_csv(filepath)
            return df
        except Exception as e:
            raise ValueError(f"Error loading CSV file: {str(e)}")

    @staticmethod
    def validate_dataset(df: pd.DataFrame) -> bool:
        """
        Validate that the dataset is a usable tabular dataset.
        Returns True if valid, raises ValueError otherwise.
        """
        if df is None or df.empty:
            raise ValueError("Dataset is empty.")
        if df.shape[0] < 10:
            raise ValueError("Dataset has too few rows (minimum 10 required for meaningful analysis).")
        if df.shape[1] < 2:
            raise ValueError("Dataset has too few columns (minimum 2 required).")
        return True

    @staticmethod
    def profile(df: pd.DataFrame, target_col: Optional[str] = None) -> Dict[str, Any]:
        """
        Profile the dataset and return a dictionary of statistics and metadata.
        """
        DatasetProfiler.validate_dataset(df)

        # 1. Detect numerical and categorical columns
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

        # 2. Report row and column counts
        n_rows, n_cols = df.shape

        # 3. Report missing values
        missing_counts = df.isnull().sum().to_dict()
        missing_percentages = (df.isnull().sum() / n_rows * 100).to_dict()
        total_missing = int(df.isnull().sum().sum())

        # 4. Report duplicate rows
        n_duplicates = int(df.duplicated().sum())

        # 5. Provide basic numerical statistics
        numerical_stats = {}
        if numerical_cols:
            desc = df[numerical_cols].describe().to_dict()
            for col in numerical_cols:
                numerical_stats[col] = {
                    'mean': desc[col].get('mean'),
                    'std': desc[col].get('std'),
                    'min': desc[col].get('min'),
                    '25%': desc[col].get('25%'),
                    '50%': desc[col].get('50%'),
                    '75%': desc[col].get('75%'),
                    'max': desc[col].get('max'),
                }

        # 6. Provide categorical value information
        categorical_stats = {}
        for col in categorical_cols:
            categorical_stats[col] = {
                'unique_count': int(df[col].nunique()),
                'top_value': df[col].mode()[0] if not df[col].mode().empty else None,
                'top_freq': int(df[col].value_counts().iloc[0]) if not df[col].value_counts().empty else 0
            }

        # 7. Report class distribution (if target_col is provided)
        target_distribution = None
        if target_col:
            if target_col not in df.columns:
                raise ValueError(f"Target column '{target_col}' not found in dataset.")
            target_distribution = df[target_col].value_counts(normalize=True).to_dict()

        # 8. Provide basic outlier information for numerical columns (using IQR)
        outliers_info = {}
        for col in numerical_cols:
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            outliers_count = int(((df[col] < lower_bound) | (df[col] > upper_bound)).sum())
            outliers_info[col] = {
                'outliers_count': outliers_count,
                'outliers_percentage': (outliers_count / n_rows) * 100
            }

        return {
            'shape': {'rows': n_rows, 'columns': n_cols},
            'columns': {
                'numerical': numerical_cols,
                'categorical': categorical_cols
            },
            'missing_values': {
                'total_missing': total_missing,
                'counts': missing_counts,
                'percentages': missing_percentages
            },
            'duplicates': n_duplicates,
            'numerical_statistics': numerical_stats,
            'categorical_statistics': categorical_stats,
            'outliers_iqr': outliers_info,
            'target_distribution': target_distribution
        }
