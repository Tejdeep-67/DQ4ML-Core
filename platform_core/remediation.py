import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
from typing import Tuple, Dict, Any, Optional

from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.ensemble import IsolationForest
from scipy.stats import zscore
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler

class BaseRemediator(ABC):
    """
    Abstract base class for data quality remediators.
    """
    @abstractmethod
    def remediate(self, df: pd.DataFrame, target_col: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        pass

class MissingValueRemediator(BaseRemediator):
    def __init__(self, strategy: str = 'mean', n_neighbors: int = 5):
        self.strategy = strategy.lower()
        self.n_neighbors = n_neighbors
        if self.strategy not in ['mean', 'median', 'knn']:
            raise ValueError("Strategy must be one of: 'mean', 'median', 'knn'.")

    def remediate(self, df: pd.DataFrame, target_col: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        df_remediated = df.copy()
        
        # Only impute numerical columns for simplicity in this MVP
        numerical_cols = df_remediated.select_dtypes(include=[np.number]).columns.tolist()
        if target_col and target_col in numerical_cols:
            numerical_cols.remove(target_col)
            
        if not numerical_cols:
            return df_remediated, {"strategy": self.strategy, "error": "No numerical columns to impute."}

        if self.strategy in ['mean', 'median']:
            imputer = SimpleImputer(strategy=self.strategy)
            df_remediated[numerical_cols] = imputer.fit_transform(df_remediated[numerical_cols])
        elif self.strategy == 'knn':
            imputer = KNNImputer(n_neighbors=self.n_neighbors)
            df_remediated[numerical_cols] = imputer.fit_transform(df_remediated[numerical_cols])
            
        metadata = {
            "remediation_type": "MissingValues",
            "strategy": self.strategy,
            "columns_remediated": numerical_cols
        }
        if self.strategy == 'knn':
            metadata['n_neighbors'] = self.n_neighbors
            
        return df_remediated, metadata

class OutlierRemediator(BaseRemediator):
    def __init__(self, strategy: str = 'iqr', threshold: float = 1.5, contamination: float = 0.05, random_state: int = 42):
        self.strategy = strategy.lower()
        self.threshold = threshold
        self.contamination = contamination
        self.random_state = random_state
        
        if self.strategy not in ['iqr', 'z-score', 'isolation_forest']:
            raise ValueError("Strategy must be one of: 'iqr', 'z-score', 'isolation_forest'.")

    def remediate(self, df: pd.DataFrame, target_col: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        df_remediated = df.copy()
        
        numerical_cols = df_remediated.select_dtypes(include=[np.number]).columns.tolist()
        if target_col and target_col in numerical_cols:
            numerical_cols.remove(target_col)
            
        if not numerical_cols:
            return df_remediated, {"strategy": self.strategy, "error": "No numerical columns for outlier detection."}

        initial_len = len(df_remediated)
        
        if self.strategy == 'iqr':
            # Cap (clip) outliers
            for col in numerical_cols:
                q1 = df_remediated[col].quantile(0.25)
                q3 = df_remediated[col].quantile(0.75)
                iqr = q3 - q1
                lower_bound = q1 - self.threshold * iqr
                upper_bound = q3 + self.threshold * iqr
                df_remediated[col] = df_remediated[col].clip(lower=lower_bound, upper=upper_bound)
                
        elif self.strategy == 'z-score':
            # Cap based on Z-score
            for col in numerical_cols:
                col_zscore = zscore(df_remediated[col], nan_policy='omit')
                # Need to handle NaNs manually if present, but assuming SimpleImputer might run before
                is_outlier = np.abs(col_zscore) > self.threshold
                mean_val = df_remediated[col].mean()
                std_val = df_remediated[col].std()
                lower_bound = mean_val - self.threshold * std_val
                upper_bound = mean_val + self.threshold * std_val
                df_remediated[col] = df_remediated[col].clip(lower=lower_bound, upper=upper_bound)
                
        elif self.strategy == 'isolation_forest':
            # Isolation forest typically drops anomalous rows entirely
            df_clean = df_remediated.dropna(subset=numerical_cols) # IF cannot handle NaNs directly
            clf = IsolationForest(contamination=self.contamination, random_state=self.random_state)
            preds = clf.fit_predict(df_clean[numerical_cols])
            
            # Keep rows that are not outliers (preds == 1)
            # Reconstruct maintaining index to align with NaNs we dropped
            normal_indices = df_clean.index[preds == 1]
            # Include rows that had NaNs to not drop them arbitrarily just for missing values
            nan_indices = df_remediated[df_remediated[numerical_cols].isna().any(axis=1)].index
            all_keep_indices = normal_indices.union(nan_indices)
            
            df_remediated = df_remediated.loc[all_keep_indices].reset_index(drop=True)
            
        metadata = {
            "remediation_type": "Outliers",
            "strategy": self.strategy,
            "threshold": self.threshold,
            "contamination": self.contamination,
            "rows_modified": initial_len - len(df_remediated) if self.strategy == 'isolation_forest' else "Capped values"
        }
        return df_remediated, metadata

class ClassImbalanceRemediator(BaseRemediator):
    def __init__(self, strategy: str = 'smote', random_state: int = 42):
        self.strategy = strategy.lower()
        self.random_state = random_state
        if self.strategy not in ['random_oversampling', 'random_undersampling', 'smote']:
            raise ValueError("Strategy must be one of: 'random_oversampling', 'random_undersampling', 'smote'.")

    def remediate(self, df: pd.DataFrame, target_col: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        if not target_col or target_col not in df.columns:
            raise ValueError("Target column must be specified for class imbalance remediation.")
            
        # Drop rows with NaN in target
        df_remediated = df.dropna(subset=[target_col]).copy()
        
        # Check if we have missing values in features, as SMOTE fails with NaNs
        # In a real pipeline, imputation should happen first
        X = df_remediated.drop(columns=[target_col])
        y = df_remediated[target_col]
        
        has_nans = X.isna().any().any()
        
        if self.strategy == 'smote':
            if has_nans:
                raise ValueError("SMOTE cannot handle missing values. Apply MissingValueRemediator first.")
            resampler = SMOTE(random_state=self.random_state)
            
        elif self.strategy == 'random_oversampling':
            resampler = RandomOverSampler(random_state=self.random_state)
            
        elif self.strategy == 'random_undersampling':
            resampler = RandomUnderSampler(random_state=self.random_state)

        # Apply resampling (Note: RandomUnderSampler/OverSampler can handle categorical if configured, 
        # but SMOTE only handles numerical natively unless SMOTENC is used. Assuming numerical for MVP)
        # Select numerical columns for simplicity if needed, or just let imblearn try.
        # Random samplers handle all data because they just duplicate/drop rows.
        if self.strategy == 'smote':
            num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
            if not num_cols:
                 return df, {"strategy": self.strategy, "error": "No numerical columns for SMOTE."}
            X_num = X[num_cols]
            X_res, y_res = resampler.fit_resample(X_num, y)
            # Combine back (dropping non-numerical for simplicity during SMOTE in MVP)
            df_remediated = pd.concat([X_res, y_res], axis=1)
        else:
            X_res, y_res = resampler.fit_resample(X, y)
            df_remediated = pd.concat([X_res, y_res], axis=1)
            
        metadata = {
            "remediation_type": "ClassImbalance",
            "strategy": self.strategy,
            "original_shape": df.shape,
            "new_shape": df_remediated.shape,
            "random_state": self.random_state
        }
        return df_remediated, metadata
