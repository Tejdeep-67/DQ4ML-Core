export interface DatasetProfile {
  shape: {
    rows: number;
    columns: number;
  };
  columns: {
    numerical: string[];
    categorical: string[];
  };
  missing_values: {
    total_missing: number;
    counts: Record<string, number>;
    percentages: Record<string, number>;
  };
  duplicates: number;
  numerical_statistics: Record<string, any>;
  categorical_statistics: Record<string, any>;
  target_distribution?: Record<string, number>;
}

export interface ExperimentRequest {
  file_id: string;
  dataset_name: string;
  target_column: string;
  corruption_type: string;
  corruption_severity: number;
  remediation_strategy: string;
  model_name: string;
  random_seed?: number;
}

export interface ExperimentResult {
  experiment_id: string;
  timestamp: string;
  dataset_info: {
    name: string;
    original_shape: [number, number];
  };
  target_column: string;
  corruption_type: string;
  corruption_severity: number;
  remediation_strategy: string;
  model_name: string;
  random_seed: number;
  corruption_metadata: Record<string, any>;
  remediation_metadata: Record<string, any>;
  ml_evaluation: {
    metrics: {
      accuracy: number;
      precision: number;
      recall: number;
      f1_score: number;
      roc_auc: number | null;
    };
  };
  experiment_status: string;
  error_message?: string;
}

export interface ResearchRunResult {
  research_run_id: string;
  timestamp: string;
  dataset_name: string;
  target_column: string;
  corruption_type: string;
  corruption_severity: number;
  remediation_strategy: string;
  model_name: string;
  random_seed: number;
  baseline: ExperimentResult | null;
  corrupted: ExperimentResult | null;
  remediated: ExperimentResult | null;
  statistical_analysis_results: Record<string, any>;
  shap_results: Record<string, any>;
  experiment_status: string;
}
