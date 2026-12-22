# Preprocessing Report

*Generated: 2026-12-20T21:53:53*  
*Raw file SHA-256: `90b02beeb554921f81d3b9a774d0f7766f6a65240162565f6b4082165dc2a1d3`*

## Row accounting

- Raw records: **8790**
- Exact duplicate rows removed: **0**
- Duplicate `show_id` rows removed: **0**
- Near-duplicates (same title/type/year) kept and flagged: **8**
- Excluded: missing rating label: **0**
- Excluded: unrecognised rating label: **0** 
- **Records usable for supervised learning: 8790**

## Placeholder / missing values

| Column | Placeholder cells in raw file | Missing after cleaning | % missing |
|---|---:|---:|---:|
| show_id | 0 | 0 | 0.0 |
| type | 0 | 0 | 0.0 |
| title | 0 | 0 | 0.0 |
| director | 2588 | 2588 | 29.44 |
| country | 287 | 287 | 3.27 |
| date_added | 0 | 0 | 0.0 |
| release_year | 0 | 0 | 0.0 |
| rating | 0 | 0 | 0.0 |
| duration | 0 | 0 | 0.0 |
| listed_in | 0 | 0 | 0.0 |

## Target class distribution (`rating`)

| Rating | Count | Percent | Rarity |
|---|---:|---:|---|
| TV-MA | 3205 | 36.462% | adequate |
| TV-14 | 2157 | 24.539% | adequate |
| TV-PG | 861 | 9.795% | adequate |
| R | 799 | 9.09% | adequate |
| PG-13 | 490 | 5.575% | adequate |
| TV-Y7 | 333 | 3.788% | adequate |
| TV-Y | 306 | 3.481% | adequate |
| PG | 287 | 3.265% | adequate |
| TV-G | 220 | 2.503% | adequate |
| NR | 79 | 0.899% | adequate |
| G | 41 | 0.466% | adequate |
| TV-Y7-FV | 6 | 0.068% | very rare |
| NC-17 | 3 | 0.034% | very rare |
| UR | 3 | 0.034% | very rare |

## Class imbalance

- Number of rating categories: **14**
- Most common: **TV-MA** (3205 rows, 36.462%)
- Least common: **UR** (3 rows)
- Imbalance ratio (largest : smallest): **1068.3 : 1**
- Majority-class baseline accuracy: **36.46%**
- Rare classes (< 30 rows): []
- Very rare classes (< 10 rows): ['TV-Y7-FV', 'NC-17', 'UR']

### Why rare classes matter

With only a handful of examples a class cannot be learned reliably, may be missing from some cross-validation folds, and its test-set precision/recall rest on 0-2 samples. Such classes are **kept** in the data and reported honestly; they are never merged or deleted automatically.

## Reproducibility

Run `python preprocessing.py` to regenerate this report. Cleaning is deterministic.
