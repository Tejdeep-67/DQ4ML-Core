import pandas as pd
import numpy as np
from typing import Dict, Any

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

class MLEvaluator:
    """
    Machine Learning Evaluation Pipeline for tabular datasets.
    Handles train/test splitting, numerical/categorical preprocessing (without leakage),
    model training, and evaluation.
    """
    def __init__(self, model_name: str = 'logistic_regression', test_size: float = 0.2, random_state: int = 42):
        self.model_name = model_name.lower()
        self.test_size = test_size
        self.random_state = random_state

        if self.model_name == 'logistic_regression':
            self.model = LogisticRegression(random_state=random_state, max_iter=1000)
        elif self.model_name == 'decision_tree':
            self.model = DecisionTreeClassifier(random_state=random_state)
        elif self.model_name == 'random_forest':
            self.model = RandomForestClassifier(random_state=random_state)
        else:
            raise ValueError("Unsupported model. Choose from: 'logistic_regression', 'decision_tree', 'random_forest'.")

    def evaluate(self, df: pd.DataFrame, target_col: str) -> Dict[str, Any]:
        """
        Evaluates the chosen model on the provided dataset.
        Returns a structured dictionary of results.
        """
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in dataset.")

        # Drop rows where target is missing
        df_clean = df.dropna(subset=[target_col]).copy()
        
        if len(df_clean) < 10:
            raise ValueError("Dataset is too small to split and evaluate.")

        X = df_clean.drop(columns=[target_col])
        y = df_clean[target_col]
        
        # Check if target is valid for stratification
        stratify_param = y if len(np.unique(y)) > 1 else None

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=stratify_param
        )
        
        numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()
        
        # Define preprocessing for numerical and categorical features
        # Note: We include baseline SimpleImputers to ensure the pipeline doesn't crash 
        # on un-remediated datasets. Because we use Pipeline, these are fit ONLY on the training data.
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])
        
        # Combine preprocessing
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('cat', categorical_transformer, categorical_features)
            ])
            
        # Full ML Pipeline
        clf = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', self.model)
        ])
                              
        # Fit on training data ONLY to prevent leakage
        clf.fit(X_train, y_train)
        
        # Predict on test data
        y_pred = clf.predict(X_test)
        
        # Calculate metrics
        classes = np.unique(y)
        is_binary = len(classes) == 2
        average_method = 'binary' if is_binary else 'macro'
            
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average=average_method, zero_division=0),
            'recall': recall_score(y_test, y_pred, average=average_method, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, average=average_method, zero_division=0)
        }
        
        # Compute ROC-AUC if applicable
        if hasattr(clf, "predict_proba") and is_binary:
            y_proba = clf.predict_proba(X_test)[:, 1]
            try:
                # Catch cases where test set only has 1 class
                metrics['roc_auc'] = roc_auc_score(y_test, y_proba)
            except ValueError:
                metrics['roc_auc'] = None
        else:
            metrics['roc_auc'] = None
            
        metrics_dict = {
            "model_name": self.model_name,
            "target_column": target_col,
            "dataset_shape": df.shape,
            "train_size": len(X_train),
            "test_size": len(X_test),
            "metrics": metrics,
            "parameters": {
                "test_size": self.test_size,
                "random_state": self.random_state
            }
        }
        
        return metrics_dict, clf, X_test, y_test, y_pred
