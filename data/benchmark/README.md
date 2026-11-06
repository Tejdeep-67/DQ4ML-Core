# Benchmark datasets (public)

Used by `scripts/quality_benchmark.py` together with the datasets in `../samples/`.

| File | Rows | Target | Source |
|---|---|---|---|
| credit_g.csv | 1,000 | class | Statlog (German Credit Data), Hofmann (1994); OpenML data id 31 (version 1), downloaded with `sklearn.datasets.fetch_openml`, categorical columns written as text |
| pima_diabetes.csv | 768 | class | Pima Indians Diabetes, Smith et al. (1988); OpenML data id 37 (version 1), same download |

Both are public research datasets listed as "Public" on OpenML. They are redistributed unchanged
(only the column dtypes were converted to text for CSV) so the benchmark is reproducible offline.
