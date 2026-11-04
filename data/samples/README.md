# Sample datasets

Public datasets bundled so the platform can be tried without preparing a file.
They are used as-is (or as a seeded random sample, noted below). None of them is
"perfectly clean": the profile page reports their natural quality issues.

| File | Rows | Target | Source | Licence |
|---|---|---|---|---|
| breast_cancer_wisconsin.csv | 569 | diagnosis | UCI ML Repository, Wolberg, Street & Mangasarian (1995), exported from scikit-learn's copy; an `id` column was added | CC BY 4.0 |
| adult_income_10k.csv | 10,000 | income | UCI ML Repository, Becker & Kohavi (1996), random 10,000-row sample of `adult.data` (seed 0), `?` kept as missing marker | CC BY 4.0 |
| wine_quality_red.csv | 1,599 | quality | UCI ML Repository, Cortez et al. (2009), original semicolon-delimited file | CC BY 4.0 |
| diabetes_progression.csv | 442 | disease_progression | Efron et al. (2004), unscaled version shipped with scikit-learn | BSD-3-Clause |
| california_housing_5k.csv | 5,000 | MedHouseVal | Pace & Barry (1997), StatLib, random 5,000-row sample (seed 0) | public |

`catalog.json` describes them for the app ("Load sample" on the Datasets page).
