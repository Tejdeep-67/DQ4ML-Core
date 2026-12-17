// Shapes returned by the dq4ml service (identical for the REST API and the browser engine).

export type TaskType = "classification" | "regression";
export type Issue = "missing" | "outliers" | "duplicates" | "mislabeled" | "imbalance";
export type PaperIssue = "missing" | "outliers" | "duplicates" | "mislabeled";
export type PaperMetric = "accuracy" | "precision" | "recall" | "f1" | "roc_auc";
export type StudyCondition = "clean" | "degraded" | "strategy_1" | "strategy_2";
export type Condition = "baseline" | "corrupted" | "remediated";
export const CONDITIONS: Condition[] = ["baseline", "corrupted", "remediated"];

export interface ParamSpec {
  type: "int" | "float" | "int_or_none" | "choice";
  default: number | string | null;
  min?: number;
  max?: number;
  choices?: string[];
  help?: string;
}

export interface ModelSpec {
  label: string;
  task: TaskType;
  scale: boolean;
  family: "linear" | "tree" | "kernel";
  params: Record<string, ParamSpec>;
}

export interface RemediationSpec {
  label: string;
  description: string;
  params?: Record<string, ParamSpec>;
}

export interface MetricSpec {
  label: string;
  higher_is_better: boolean;
}

export interface Meta {
  engine: "server" | "browser" | string;
  versions: Record<string, string | null>;
  limits: Record<string, number>;
  models: Record<string, ModelSpec>;
  paper_issues?: PaperIssue[];
  paper_models?: string[];
  paper_strategies?: Record<PaperIssue, [string, string]>;
  duplicate_modes?: Record<string, string>;
  remediation: Record<Issue, Record<string, RemediationSpec>>;
  severity_presets: Record<Issue, Record<string, number>>;
  outlier_methods: Record<string, string>;
  metrics: Record<TaskType, Record<string, MetricSpec>>;
}

export interface ColumnSchema {
  name: string;
  type: "numeric" | "categorical";
  role: "feature" | "identifier" | "constant" | "excluded";
  inferred_type: string;
  inferred_role: string;
  missing: number;
  missing_pct: number;
  unique: number;
  examples: string[];
  notes: string[];
  overridden?: boolean;
  is_target?: boolean;
  pandas_dtype: string;
}

export interface TargetAnalysis {
  target: string;
  suggested_task: TaskType;
  task_type: TaskType;
  valid: boolean;
  messages: string[];
  missing_target_rows: number;
  classes?: { label: string; count: number }[];
  target_stats?: { min: number; max: number; mean: number; std: number };
}

export interface Dataset {
  id: string;
  name: string;
  filename: string;
  rows: number;
  columns: number;
  size_bytes: number;
  sha256: string;
  encoding: string;
  delimiter: string;
  created_at: string;
  target: string | null;
  task_type: TaskType | null;
  schema?: ColumnSchema[];
  target_analysis?: TargetAnalysis | null;
  duplicate_rows?: number;
}

export interface Sample {
  key: string;
  name: string;
  file: string;
  target: string;
  task_type: TaskType;
  rows: number;
  columns: number;
  description: string;
  source: string;
  license: string;
}

export interface HistBin { x0: number; x1: number; count: number }
export interface NumericProfile {
  name: string; count: number; missing: number; mean?: number; median?: number; std?: number; min?: number; max?: number;
  q1?: number; q3?: number; iqr?: number; skew?: number | null; histogram?: HistBin[];
  outliers?: { method: string; lower_fence: number; upper_fence: number; count: number; pct: number };
  box?: { whisker_low: number; q1: number; median: number; q3: number; whisker_high: number; outlier_sample: number[] };
}
export interface CategoricalProfile {
  name: string; count: number; missing: number; unique: number; most_frequent: string | null; most_frequent_count: number;
  categories: { value: string; count: number; pct: number }[]; other_count: number;
}
export interface ClassBalance {
  classes: { label: string; count: number; pct: number }[];
  majority_class: string; minority_class: string; imbalance_ratio: number; n_classes: number;
}
export interface Profile {
  overview: { rows: number; columns: number; numeric_features: number; categorical_features: number; excluded_columns: number;
    missing_cells: number; missing_cells_pct: number; duplicate_rows: number; memory_bytes: number };
  missing: { name: string; missing: number; pct: number }[];
  missing_map: { columns: string[]; row_index: number[]; rows: number[][] };
  numeric: NumericProfile[];
  categorical: CategoricalProfile[];
  target: { kind: "classification"; balance: ClassBalance } | { kind: "regression"; numeric: NumericProfile } | null;
  quality_flags: { level: "ok" | "info" | "warn"; issue: string; text: string }[];
  notes: string[];
  target_analysis?: TargetAnalysis;
}

export interface ExperimentConfig {
  dataset_id: string;
  target: string;
  task_type?: TaskType;
  issue: Issue;
  corruption: {
    mode?: "inject" | "none"; severity?: string; value?: number | null; columns?: string[] | null;
    strategy?: "random" | "columnwise"; method?: "extreme" | "iqr"; magnitude?: number; minority_class?: string | null;
  };
  remediation: { method: string; params?: Record<string, number>; columns?: string[] | null };
  model: { name: string; params?: Record<string, number | string | null> };
  split?: { test_size: number; seed: number; stratified?: boolean };
  repeats?: number;
  primary_metric?: string;
  positive_label?: string | null;
  explain?: { enabled: boolean; rows: number; kernel_samples: number };
  label?: string | null;
  study_id?: string | null;
}

export interface MetricComparison {
  metric: string; label: string; higher_is_better: boolean;
  baseline: number | null; corrupted: number | null; remediated: number | null;
  corrupted_minus_baseline?: number; remediated_minus_corrupted?: number; remediated_minus_baseline?: number;
  corrupted_pct_change?: number | null; remediated_pct_change?: number | null;
  degradation?: number; improvement_over_corrupted?: number; beats_baseline?: boolean;
  recovery: { value: number | null; status: string; note: string; min_measurable_change?: number };
}

export interface ConditionEval {
  metrics: Record<string, number | null>;
  train_rows: number;
  features_used: number;
  fit_ms: number;
  notes: string[];
  averaging?: string;
  confusion_matrix?: { labels: string[]; matrix: number[][] };
  per_class?: { label: string; precision: number; recall: number; f1: number; support: number }[];
  roc_curve?: { fpr: number[]; tpr: number[] } | null;
  train_class_distribution?: Record<string, number>;
  scatter?: { y_true: number[]; y_pred: number[] };
  abs_error_quantiles?: Record<string, number>;
  score_kind?: string | null;
}

export interface StatTest {
  test: string; comparison: string; applicable: boolean; statistic?: number | null; p_value?: number | null;
  p_holm?: number; significant?: boolean; interpretation?: string; null_hypothesis?: string; variant?: string | null;
  n_test_rows?: number; n_pairs?: number; discordant_pairs?: number; both_correct?: number; both_wrong?: number;
  median_difference?: number | null; mean_difference?: number | null; minimum_possible_p?: number; unit?: string;
  note?: string | null; shapiro_p?: number; normality_ok?: boolean; assumption?: string; method?: string;
  nonzero_differences?: number; ids?: string[];
  [k: string]: unknown;
}

export interface ShapCondition {
  skipped: boolean; reason?: string; method?: string; exact?: boolean; output_space?: string; implementation?: string;
  background?: string; additivity_max_error?: number | null; features?: string[]; mean_abs_shap?: Record<string, number>;
  base_value?: number[]; output_classes?: string[]; n_rows?: number; aggregation?: string; model_family?: string;
  beeswarm?: { feature: string; shap: number[]; value: (number | string)[]; value_norm: number[] | null }[];
}

export interface ExperimentResult {
  status: string;
  task_type: TaskType;
  primary_metric: string;
  preparation: {
    rows_original: number; rows_used: number; rows_dropped_missing_target: number; numeric_features: string[];
    categorical_features: string[]; excluded_columns: { name: string; reason: string }[]; natural_missing_cells: number;
    classes?: string[]; class_counts?: Record<string, number>; positive_label?: string;
  };
  split: { train_rows: number; test_rows: number; test_fingerprint: string; natural_missing: { cells_train: number; cells_test: number; method?: string } };
  corruption: Record<string, unknown>;
  remediation: Record<string, unknown>;
  conditions: Record<Condition, ConditionEval>;
  summary: Record<Condition, Record<string, { mean: number | null; std: number | null; median?: number; min?: number; max?: number; n: number }>>;
  comparison: Record<string, MetricComparison>;
  comparison_run1: Record<string, MetricComparison>;
  statistics: {
    per_row: { description: string; tests: StatTest[]; caveat: string };
    across_runs: { metric: string; n_runs: number; values: Record<Condition, (number | null)[]>; tests: StatTest[]; note?: string };
    alpha: number; correction: string;
  };
  shap: { enabled: boolean; rows_requested?: number; rows_explained?: number; row_selection?: string; rows_note?: string;
    skipped_reason?: string; conditions?: Record<Condition, ShapCondition>; notes?: string[] };
  runs: { seed: number; test_fingerprint: string; metrics: Record<Condition, Record<string, number | null>>; train_rows: Record<Condition, number>; corruption_cells: number | null }[];
  duration_ms: number;
  versions: Record<string, string | null>;
  finished_at: string;
}

export interface ExperimentSummary {
  id: string; dataset_id: string | null; dataset_name: string; study_id: string | null; label: string | null;
  status: "running" | "completed" | "failed"; created_at: string; finished_at: string | null; duration_ms: number | null;
  task_type: TaskType; target: string; issue: Issue; severity: string; severity_value: number | null; remediation: string;
  model: string; seed: number; repeats: number; primary_metric: string; baseline_score: number | null;
  corrupted_score: number | null; remediated_score: number | null; recovery_pct: number | null; recovery_status: string | null;
  engine: string; error: string | null;
}

export interface Experiment extends ExperimentSummary {
  config: ExperimentConfig & { split: { test_size: number; seed: number; stratified: boolean }; corruption: Record<string, unknown> };
  dataset_meta: { id: string; name: string; rows: number; columns: number; sha256: string };
  result: ExperimentResult | null;
}

export interface CompareGroup {
  task_type: TaskType;
  metrics: string[];
  metric_info: Record<string, MetricSpec>;
  primary_metrics: string[];
  varying_factors: string[];
  note?: string;
  notes?: string[];
  experiments: (ExperimentSummary & { metrics: Record<string, Record<Condition, number | null>>; recovery: Record<string, number | null>;
    recovery_status: Record<string, string | null>; test_size: number; fingerprints: string[] })[];
  rankings: Record<string, { by_remediated_score: string[]; by_recovery: string[] }>;
  pairwise: { wilcoxon_across_runs: StatTest[]; mcnemar_run1: StatTest[]; note?: string };
}

export interface CompareResult { n: number; groups: CompareGroup[]; warnings: string[]; skipped: { id: string; status: string }[] }

export interface CorruptPreview {
  corruption: Record<string, unknown>;
  remediation?: Record<string, unknown>;
  remediation_error?: string;
  train_rows: number;
  test_rows: number;
  before_sample?: Record<string, unknown>[];
  after_sample?: Record<string, unknown>[];
  remediated_sample?: Record<string, unknown>[];
  config: ExperimentConfig;
}

export interface HistoryFilters { search?: string; issue?: string; model?: string; task_type?: string; status?: string; dataset_id?: string; study_id?: string }

export type ProgressFn = (stage: string, message: string) => void;

export interface EngineStatus {
  kind: "server" | "browser";
  phase: "idle" | "loading" | "ready" | "error";
  progress: number; // 0..1 while loading
  message: string;
  persistent?: boolean; // browser engine: history saved in IndexedDB
}


export interface PaperStudyConfig {
  dataset_id: string;
  target: string;
  issue: PaperIssue;
  severity: "low" | "medium" | "high";
  strategy_1?: string;
  strategy_2?: string;
  models?: string[];
  test_size?: number;
  seed?: number;
  repeats?: number;
  primary_metric?: PaperMetric;
  positive_label?: string;
  duplicate_mode?: "mixed" | "exact";
  include_severity_sweep?: boolean;
  max_rows?: number;
  label?: string;
}

export interface Recovery {
  value: number | null;
  status: string;
  note?: string | null;
}

export interface MetricStat {
  mean: number | null;
  std: number | null;
  n: number;
}

export interface StudyStatComparison {
  comparison: string;
  label_a: string;
  label_b: string;
  metric: PaperMetric;
  n_pairs: number;
  mean_a: number | null;
  mean_b: number | null;
  mean_diff: number | null;
  ci95: [number, number] | null;
  alpha: number;
  primary_test: string;
  p_value: number | null;
  significant: boolean;
  winner: string | null;
  verdict: string;
  paired_t: StatTest;
  wilcoxon: StatTest;
}

export interface PaperStudyResult {
  kind: "paper_study";
  config: Record<string, unknown> & {
    issue: PaperIssue;
    severity: "low" | "medium" | "high";
    severity_value: number;
    target: string;
    repeats: number;
    models: string[];
    strategy_1: { method: string; label: string; params: Record<string, unknown> };
    strategy_2: { method: string; label: string; params: Record<string, unknown> };
    split: { test_size: number; seed: number; stratified: boolean };
  };
  primary_metric: PaperMetric;
  classes: string[];
  positive_label: string | null;
  data_preparation: {
    rows_original: number;
    rows_used: number;
    rows_evaluated: number;
    subsampled: boolean;
    numeric_features: string[];
    categorical_features: string[];
  };
  split: {
    train_rows: number;
    test_rows: number;
    test_fingerprint: string;
    stratified: boolean;
    test_untouched_verified: boolean;
  };
  natural_missing: { cells_train: number; cells_test: number };
  corruption_report: Record<string, unknown>;
  remediation_reports: {
    strategy_1: Record<string, unknown>;
    strategy_2: Record<string, unknown>;
  };
  aggregate: Record<StudyCondition, Record<PaperMetric, MetricStat>>;
  per_model: Record<string, {
    label: string;
    conditions: Record<StudyCondition, Record<PaperMetric, MetricStat>>;
    recovery: { strategy_1: Recovery; strategy_2: Recovery };
    degradation_drop: number | null;
  }>;
  recovery: Record<PaperMetric, {
    clean: number | null;
    degraded: number | null;
    strategy_1: number | null;
    strategy_2: number | null;
    degradation_delta: number | null;
    s1_gain: number | null;
    s2_gain: number | null;
    s1_recovery: Recovery;
    s2_recovery: Recovery;
  }>;
  statistical_comparisons: StudyStatComparison[];
  per_model_stats: Record<string, StudyStatComparison>;
  severity_sweep: Array<{
    severity: "low" | "medium" | "high";
    rate: number;
    degraded: Record<PaperMetric, MetricStat>;
    strategy_1: Record<PaperMetric, MetricStat>;
    strategy_2: Record<PaperMetric, MetricStat>;
  }>;
  recommendation: {
    recommended_key: "strategy_1" | "strategy_2";
    recommended_method: string;
    recommended_label: string;
    statistically_significant: boolean;
    s1_vs_s2_p_value: number | null;
    most_sensitive_model: string;
    most_resilient_model: string;
    summary: string;
  };
  duration_ms: number;
  versions: Record<string, string | null>;
  finished_at: string;
}

export interface QualityReport {
  dataset_id: string;
  dataset_name: string;
  created_at: string;
  runtime_seconds: number;
  dataset: { name: string; rows: number; columns: number; target?: string | null };
  score: {
    overall: number;
    grade: string;
    dimensions: Record<string, number | null>;
    weights: Record<string, number>;
  };
  checks: Array<{
    name: string;
    dimension: string;
    score: number | null;
    status: string;
    summary: string;
  }>;
  issues: Array<{
    check: string;
    dimension: string;
    severity: "error" | "warning" | "info" | string;
    column?: string | null;
    message: string;
    metric?: number | null;
    recommendation?: string | null;
  }>;
  markdown: string;
}

export interface Engine {
  kind: "server" | "browser";
  meta(): Promise<Meta>;
  samples(): Promise<Sample[]>;
  loadSample(key: string): Promise<Dataset>;
  upload(file: File): Promise<Dataset>;
  listDatasets(): Promise<Dataset[]>;
  getDataset(id: string): Promise<Dataset>;
  preview(id: string, rows?: number): Promise<{ columns: string[]; rows: Record<string, unknown>[]; total_rows: number }>;
  profile(id: string, target?: string | null, taskType?: string | null): Promise<Profile>;
  updateSchema(id: string, overrides: Record<string, { type?: string; role?: string }>, target?: string | null, taskType?: string | null): Promise<Dataset>;
  deleteDataset(id: string): Promise<unknown>;
  validate(cfg: ExperimentConfig): Promise<ExperimentConfig>;
  corruptPreview(cfg: ExperimentConfig): Promise<CorruptPreview>;
  run(cfg: ExperimentConfig, onProgress?: ProgressFn): Promise<Experiment>;
  runStudy(cfg: PaperStudyConfig, onProgress?: ProgressFn): Promise<Experiment>;
  qualityCheck(id: string, target?: string | null): Promise<QualityReport>;
  getExperiment(id: string): Promise<Experiment>;
  history(filters?: HistoryFilters): Promise<ExperimentSummary[]>;
  deleteExperiment(id: string): Promise<unknown>;
  clearHistory(): Promise<{ deleted: number }>;
  compare(ids: string[]): Promise<CompareResult>;
}

export class EngineError extends Error {
  code: string;
  status: number;
  details?: unknown;
  constructor(message: string, code = "error", status = 400, details?: unknown) {
    super(message);
    this.code = code;
    this.status = status;
    this.details = details;
  }
}
