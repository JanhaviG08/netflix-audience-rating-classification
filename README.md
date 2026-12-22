# Netflix Audience Rating Classification

A complete, beginner-friendly machine-learning project that predicts the **maturity rating** of a Netflix title
(TV-MA, TV-14, PG-13, TV-Y7, ...) from its public metadata, with a professional Streamlit dashboard.

> **Independent academic project** created for the Auspify Technologies Machine Learning Internship.
> It is **not** an official Netflix product and is not affiliated with Netflix. Predictions are statistical
> estimates, not official classifications.

---

## Table of contents
1. [Project objective](#1-project-objective)
2. [Features](#2-features)
3. [Dataset](#3-dataset)
4. [Target variable and rating categories](#4-target-variable-and-rating-categories)
5. [Maturity ratings vs audience satisfaction ratings](#5-maturity-ratings-vs-audience-satisfaction-ratings)
6. [Feature engineering](#6-feature-engineering)
7. [Data preprocessing](#7-data-preprocessing)
8. [Machine-learning algorithms](#8-machine-learning-algorithms)
9. [Hyper-parameter tuning](#9-hyper-parameter-tuning)
10. [Evaluation metrics](#10-evaluation-metrics)
11. [Class imbalance and its impact](#11-class-imbalance-and-its-impact)
12. [Actual results from the run included in this project](#12-actual-results-from-the-run-included-in-this-project)
13. [Project architecture](#13-project-architecture)
14. [System requirements](#14-system-requirements)
15. [Setup on Windows 11 (step by step)](#15-setup-on-windows-11-step-by-step)
16. [Running the project](#16-running-the-project)
17. [Making sample predictions and loading saved models](#17-making-sample-predictions-and-loading-saved-models)
18. [Model compatibility](#18-model-compatibility)
19. [Troubleshooting](#19-troubleshooting)
20. [Deactivating the virtual environment](#20-deactivating-the-virtual-environment)
21. [macOS / Linux equivalents](#21-macos--linux-equivalents)
22. [GitHub upload instructions (for later)](#22-github-upload-instructions-for-later)
23. [Limitations and future improvements](#23-limitations-and-future-improvements)
24. [Interview cheat-sheet](#24-interview-cheat-sheet)

---

## 1. Project objective
Build a **multiclass classification** system that learns patterns in title metadata (type, director, country,
genre, runtime, release year, date added) and predicts the most likely **maturity rating category**.
The project demonstrates a full, leak-free ML workflow: data cleaning, class-imbalance analysis, pipelines,
cross-validated model selection, honest evaluation, persistence, an interactive app and automated tests.

## 2. Features
- Reproducible preprocessing with a written report (`reports/preprocessing_report.md`).
- Detailed target-class and class-imbalance analysis; rare classes are kept and reported, never silently removed.
- Leak-proof scikit-learn `Pipeline` + `ColumnTransformer` (all encoders are fitted on training data only).
- Five models compared: Dummy baseline, Decision Tree, Random Forest, Logistic Regression, Gradient Boosting.
- Hyper-parameter tuning (`GridSearchCV` / `RandomizedSearchCV`) optimising **macro-F1**.
- Best model chosen by **cross-validation on the training set**, never by the test set.
- Dark-theme Streamlit dashboard with 5 sections (Home, Data Explorer, Training, Prediction Playground, Insights).
- Saved model + metadata JSON, CLI predictions, and a 124-test pytest suite.

## 3. Dataset
`data/Dataset.csv` is the original file and is **never modified** (the pipeline hashes it before and after to prove it).
It contains **8,790 records** and 10 columns.

| Column | Meaning | Used as a feature? |
|---|---|---|
| `show_id` | Unique identifier of the title | No - an ID carries no generalisable information |
| `type` | `Movie` or `TV Show` | Yes |
| `title` | Name of the title | No - almost unique text; would be memorised, not generalised (kept only for display) |
| `director` | Director(s), comma separated; "Not Given" if unknown | Yes (multi-hot, frequent directors only) |
| `country` | Production country/countries, comma separated | Yes (multi-hot) |
| `date_added` | Date the title was added to the service | Yes (year, month, delay after release) |
| `release_year` | Year of original release | Yes |
| `rating` | **Target**: maturity rating label | **Never** an input |
| `duration` | "90 min" (movies) or "2 Seasons" (TV) | Yes (parsed into minutes / seasons) |
| `listed_in` | Genres / categories, comma separated | Yes (multi-hot) |

Placeholders such as `"Not Given"` (2,588 directors, 287 countries)
are converted to real missing values. Findings of the preprocessing report for this file: **0 exact duplicates**,
**0 missing rating labels**, **0 unrecognised labels**,
and 8 near-duplicate rows (same title/type/year) that are flagged but kept.

## 4. Target variable and rating categories
The target is `rating`. There are **14 categories**. Original labels are preserved exactly - nothing is merged to inflate accuracy.

| Rating | Titles | Share | Rarity |
|---|---|---|---|
| TV-MA | 3205 | 36.46% | adequate |
| TV-14 | 2157 | 24.54% | adequate |
| TV-PG | 861 | 9.79% | adequate |
| R | 799 | 9.09% | adequate |
| PG-13 | 490 | 5.58% | adequate |
| TV-Y7 | 333 | 3.79% | adequate |
| TV-Y | 306 | 3.48% | adequate |
| PG | 287 | 3.27% | adequate |
| TV-G | 220 | 2.50% | adequate |
| NR | 79 | 0.90% | adequate |
| G | 41 | 0.47% | adequate |
| TV-Y7-FV | 6 | 0.07% | very rare |
| NC-17 | 3 | 0.03% | very rare |
| UR | 3 | 0.03% | very rare |

- Most common: **TV-MA** (36.5%). Least common: **UR** (3 titles).
- Imbalance ratio (largest : smallest) = **1068 : 1**.
- Always predicting TV-MA would already give **36.5% accuracy** - this is the number to beat.

Quick glossary: **TV-Y** all children, **TV-Y7 / TV-Y7-FV** older children (FV = fantasy violence), **TV-G** general audience,
**TV-PG** parental guidance, **TV-14** unsuitable under 14, **TV-MA** mature audiences only, **G / PG / PG-13 / R / NC-17** US film ratings,
**NR / UR** not rated / unrated.

## 5. Maturity ratings vs audience satisfaction ratings
| | Maturity / content rating (this project) | Audience satisfaction rating |
|---|---|---|
| Examples | TV-MA, PG-13 | 4.5 stars, IMDb 8.1, "92% liked" |
| Who decides | Rating board / distributor, based on violence, language, sexual content ... | Viewers |
| Question answered | "Who is this suitable for?" | "How much did people enjoy it?" |
| In this project | **Target** | **Not used at all** |

## 6. Feature engineering
Implemented in `MetadataFeatureBuilder` (stateless: it only parses text, so it cannot leak) and `build_preprocessor` in `preprocessing.py`.

| Input | Engineered features | Why it helps |
|---|---|---|
| `type` | one-hot | Kids' content and TV shows have different rating mixes |
| `listed_in` | multi-hot genres, `n_genres` | Genre is the strongest signal (e.g. "Kids' TV" -> TV-Y/TV-Y7, "Horror" -> R/TV-MA) |
| `country` | multi-hot countries, `n_countries`, `country_known` | Regional rating customs differ |
| `director` | multi-hot **frequent** directors, `n_directors`, `director_known` | Directors with many titles have a typical audience |
| `duration` | `duration_minutes`, `n_seasons` | Runtime correlates with content type/audience |
| `release_year` | numeric | Rating practice changes over time |
| `date_added` | `year_added`, `month_added`, `years_to_netflix` | Catalogue/licensing patterns |

**High-cardinality fields.** There are 4,527 distinct director strings and 85 distinct country strings.
Naive one-hot encoding would create thousands of mostly-empty columns that overfit. Instead each value is split on commas
and only tokens that occur in at least 5 **training** rows get a column (`min_df=5`). Rare/unseen values map to all-zeros.
The final model has 180 input columns.

**Leakage prevention (checklist).**
1. `rating` is separated into `y` before anything else and is rejected as an input by `predict.py`.
2. `show_id` and `title` are excluded (`config.FORBIDDEN_FEATURES`; enforced in code and by tests).
3. Train/test split happens **before** any encoder, imputer or scaler is fitted.
4. All learning transformers live inside the `Pipeline`, so cross-validation re-fits them on each training fold.
5. The test set is never used to tune or to choose the model.

## 7. Data preprocessing
Run `python preprocessing.py`. It performs: placeholder normalisation (free-text `title` keeps real titles like *"Unknown"*), duplicate handling
(exact duplicates and repeated IDs removed; near-duplicates reported only), target validation (missing or unrecognised labels excluded
**and counted**, never invented), target-class analysis and a Markdown/JSON report. Inside the model pipeline:
`SimpleImputer(median, add_indicator=True)` + `StandardScaler` for numbers, `OneHotEncoder(handle_unknown="ignore")` for type,
multi-hot `CountVectorizer` for lists, and `VarianceThreshold` to drop constant columns.

## 8. Machine-learning algorithms
| Model | Role |
|---|---|
| `DummyClassifier(most_frequent)` | Baseline - any real model must beat it |
| `DecisionTreeClassifier` | Simple, interpretable, tends to overfit |
| `RandomForestClassifier` | Many decorrelated trees; robust to mixed features |
| `LogisticRegression` | Linear probabilistic model (needs scaling, which the pipeline does) |
| `HistGradientBoostingClassifier` | Fast gradient boosting for multiclass tabular data |

## 9. Hyper-parameter tuning
| Model | Search | Space |
|---|---|---|
| Decision Tree | `GridSearchCV` (32 combos) | `max_depth` [5, 10, 20, None] x `min_samples_leaf` [1, 3, 5, 10] x `class_weight` [None, balanced] |
| Random Forest | `RandomizedSearchCV` (n_iter=8) | `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`, `class_weight` |
| Logistic Regression | `GridSearchCV` (6 combos) | `C` [0.1, 1, 10] x `class_weight` |
| Gradient Boosting | fixed sensible defaults | - |

Scoring is **macro-F1** with 5-fold `StratifiedKFold`. Selection protocol:
1. Search on the training set (CV split #1).
2. Re-estimate the tuned model on a **different** CV split (#2) - this avoids reusing the optimistic search score.
3. The model with the highest step-2 macro-F1 is the "best model". The test set is scored once per model for reporting only.

Winning Random Forest parameters: `{'n_estimators': 200, 'min_samples_leaf': 2, 'max_features': 0.3, 'max_depth': None, 'class_weight': 'balanced_subsample'}`.

## 10. Evaluation metrics
Accuracy, macro precision/recall/F1, weighted F1, per-class precision/recall/F1/support, confusion matrix, classification report and
cross-validation mean ± std. **Macro** averages treat every class equally (rare classes matter); **weighted** averages follow class size.

**Why accuracy alone misleads.** Predicting "TV-MA" for everything scores 36.5% accuracy yet its
macro-F1 is 0.038 - it never identifies 13 of the 14 classes.

**Classes missing from a fold or test set.** Recall/F1 of a class with no true examples is 0/0 (undefined). `evaluation.py` therefore
averages only over classes **present** in the true labels, shows absent classes as "not evaluable" (NaN) and passes `zero_division=0`
so no misleading warnings appear. The unavoidable sklearn warning that a class has fewer examples than CV folds is suppressed and documented in the run notes.

## 11. Class imbalance and its impact
- Large classes (TV-MA, TV-14) dominate learning; the model is biased towards them.
- **TV-Y7-FV (6), NC-17 (3), UR (3)** are "very rare": in the test set each has just **1** title, so their scores are 0 or 1 by chance and **cannot be interpreted reliably**. They also appear in only some CV folds.
- Mitigations used: stratified splitting, `class_weight` options in the search, macro-F1 for tuning/selection, honest per-class reporting.
- Not done on purpose: no oversampling that would copy 3 examples, no deleting classes, no label merging in the main results.
- **Optional experiment** (`reports/grouped_rating_experiment.json`): the winning configuration on 5 coarse age groups
  (Kids / Parental guidance / Teens / Adults / Unrated) reaches **62.7% test accuracy** (CV macro-F1 0.515) vs a majority baseline of 45.6%.
  It shows that much of the difficulty is telling *neighbouring* ratings apart. Groups are approximate because TV and film systems are not identical; original labels are untouched.

## 12. Actual results from the run included in this project
Produced by `python train.py` (stratified 80/20 split, `random_state=42`, 7,032 training / 1,758 test titles, 5-fold CV).
Numbers will vary slightly with different library versions or CPU counts.

| Model | CV accuracy | CV macro-F1 (mean ± std) | CV weighted-F1 | Test accuracy | Test macro-F1 | Test weighted-F1 |
|---|---|---|---|---|---|---|
| Random Forest | 0.552 | 0.400 ± 0.031 | 0.546 | 0.538 | 0.354 | 0.532 |
| Gradient Boosting | 0.570 | 0.381 ± 0.017 | 0.553 | 0.564 | 0.370 | 0.544 |
| Logistic Regression | 0.556 | 0.347 ± 0.016 | 0.533 | 0.550 | 0.304 | 0.529 |
| Decision Tree | 0.474 | 0.329 ± 0.026 | 0.473 | 0.489 | 0.327 | 0.488 |
| Dummy Baseline | 0.365 | 0.042 ± 0.001 | 0.195 | 0.365 | 0.038 | 0.195 |

**Best model by cross-validated macro-F1: Random Forest.** Note that Gradient Boosting scored a little higher on the *test* set - that is expected noise
(the test macro-F1 depends heavily on three classes with one test title each) and the rule is deliberately **not** to switch to it, because choosing by test score would leak information.
Compare the CV standard deviations when interpreting differences.

Per-class results of Random Forest on the test set:

| Rating | Precision | Recall | F1 | Test titles |
|---|---|---|---|---|
| TV-MA | 0.639 | 0.658 | 0.649 | 641 |
| TV-14 | 0.517 | 0.501 | 0.509 | 431 |
| TV-PG | 0.309 | 0.250 | 0.277 | 172 |
| R | 0.563 | 0.613 | 0.587 | 160 |
| PG-13 | 0.462 | 0.500 | 0.480 | 98 |
| TV-Y7 | 0.493 | 0.493 | 0.493 | 67 |
| TV-Y | 0.487 | 0.623 | 0.547 | 61 |
| PG | 0.618 | 0.596 | 0.607 | 57 |
| TV-G | 0.129 | 0.091 | 0.107 | 44 |
| NR | 0.125 | 0.125 | 0.125 | 16 |
| G | 0.462 | 0.750 | 0.571 | 8 |
| TV-Y7-FV | 0.000 | 0.000 | 0.000 | 1 |
| UR | 0.000 | 0.000 | 0.000 | 1 |
| NC-17 | 0.000 | 0.000 | 0.000 | 1 |

Strongest classes (>= 10 test titles): TV-MA, PG, R. Hardest: TV-G, TV-PG, NR - they overlap heavily with their neighbours.
The most frequent mistakes are TV-14 predicted as TV-MA and TV-MA as TV-14 (see `reports/top_misclassifications_best_model.csv`).
Permutation importance ranks **genre (`listed_in`)** first, then duration and release year; director adds almost nothing on top.
Charts are in `reports/figures/`.

## 13. Project architecture
```
netflix-audience-rating-classification/
├── app.py                 # Streamlit entry point (navigation)
├── config.py              # paths, constants, settings (pathlib, no absolute paths)
├── preprocessing.py       # loading, cleaning, target analysis, feature builder, sklearn pipeline
├── train.py               # split, tuning, CV, model selection, saving artifacts, reports
├── evaluation.py          # metrics, scorers, absent-class handling, plots, importances
├── predict.py             # load model, validate input, predict, CLI
├── pytest.ini  requirements.txt  .gitignore  .env.example  README.md
├── .streamlit/config.toml # dark theme
├── data/
│   ├── Dataset.csv        # ORIGINAL, never modified
│   └── processed/         # cleaned_dataset.csv, train.csv, test.csv (generated)
├── models/                # best_model.joblib, best_model_metadata.json (generated)
├── reports/               # preprocessing report, metrics CSV/JSON, figures/ (generated)
├── ui/                    # one module per dashboard section + shared styles/data access
└── tests/                 # pytest suite
```

## 14. System requirements
- Windows 11 (macOS/Linux also work), 4 GB RAM minimum (16 GB is more than enough), ~500 MB disk.
- Full tuned training takes about 4-8 minutes on a laptop (about 3 minutes on a single core in our test environment); `--no-tune` takes about 1 minute.
- **Recommended Python: 3.12** (tested with 3.12.3). Minimum 3.11 because pandas 3.x requires it.

## 15. Setup on Windows 11 (step by step)
### 15.1 Install Python
1. Download Python 3.12 from <https://www.python.org/downloads/windows/>.
2. In the installer **tick "Add python.exe to PATH"**, then *Install Now*.
3. Open a new PowerShell window and check: `python --version` (should print 3.12.x).

### 15.2 Install and set up VS Code
1. Install VS Code from <https://code.visualstudio.com/>.
2. Open *Extensions* (Ctrl+Shift+X) and install **Python** (Microsoft).
3. Use **File -> Open Folder...** and choose the project folder. Open a terminal with **Ctrl+`** (make sure it is PowerShell).

### 15.3 Get the project
- **From the ZIP:** right-click `netflix-audience-rating-classification.zip` -> *Extract All...* (for example to `C:\Projects`).
- **Later from GitHub:** `git clone <your-repository-url>`.

### 15.4 Dataset location
The original file is already included at `data\Dataset.csv`. If you ever replace it, it must be at exactly that path with the same 10 column names.

### 15.5 Create and activate a virtual environment (PowerShell)
```powershell
cd C:\Projects\netflix-audience-rating-classification
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
The prompt now starts with `(.venv)`. In VS Code choose the interpreter: Ctrl+Shift+P -> *Python: Select Interpreter* -> `.venv`.

### 15.6 If PowerShell blocks activation
Error: *"running scripts is disabled on this system"*. Fix (current user only, no admin needed):
```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```
Answer `Y`, then run the activate command again. Alternative without changing policy: run `.\.venv\Scripts\activate.bat` in **Command Prompt (cmd)**,
or only for the current window: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

### 15.7 Install dependencies
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 16. Running the project
Run every command from the project root folder with the virtual environment active.

```powershell
python preprocessing.py       # clean data + reports/preprocessing_report.md
python train.py               # tune, compare, select, save model (4-8 min)
python -m pytest -q           # 124 automated tests
streamlit run app.py          # opens http://localhost:8501
```
Optional training switches (all exist in `train.py`):
```powershell
python train.py --no-tune                                  # fast run, default hyper-parameters
python train.py --models decision_tree random_forest       # keys: dummy decision_tree random_forest logistic_regression gradient_boosting
python train.py --cv-folds 3 --rf-iter 4                   # cheaper search
python train.py --skip-grouped                             # skip the optional grouped experiment
```
`python train.py` already runs preprocessing, so `preprocessing.py` is only needed on its own to inspect the cleaning report.
The dashboard reads saved results and never retrains when you switch pages; training only happens when you press **Train selected models**.
Press **Ctrl+C** in the terminal to stop Streamlit.

**Dashboard sections:** Home Dashboard - Data Explorer - Model Training & Comparison - Rating Prediction Playground - Model Insights.

## 17. Making sample predictions and loading saved models
Command line:
```powershell
python predict.py --demo
python predict.py --type Movie --country "India" --release-year 2016 --genre "Dramas, International Movies" --duration 140 --date-added 2018-05-01
```
In Python:
```python
import predict
model = predict.load_model()                      # models/best_model.joblib + metadata
result = predict.predict_rating(model, {
    "type": "TV Show", "country": "United States", "release_year": 2019,
    "listed_in": "Kids' TV", "duration": 2, "date_added": "2020-03-15",
})
print(result["predicted_rating"], result["top_k"])
```
Missing fields are allowed; unseen directors/countries/genres are ignored safely; supplying `rating` raises an error.

## 18. Model compatibility
`models/best_model.joblib` is a pickled scikit-learn `Pipeline` (feature builder + encoders + classifier). Pickles are tied to
library versions, so use the versions in `requirements.txt` (the metadata file records the versions used for training:
`models/best_model_metadata.json`). The pickle refers to functions in `preprocessing.py`, so **run Python from the project root**.
`predict.load_model()` warns about scikit-learn version mismatches and gives a clear error if loading fails.
If in doubt, simply recreate the model on your machine with `python train.py`.

## 19. Troubleshooting
| Problem | Fix |
|---|---|
| `python` is not recognised | Re-run the Python installer and tick *Add python.exe to PATH*, or try `py -3.12 -m venv .venv`. |
| `running scripts is disabled` | See 15.6. |
| `ModuleNotFoundError: No module named 'sklearn'` (or streamlit, pandas) | The virtual environment is not active or dependencies are missing: activate it, then `pip install -r requirements.txt`. |
| `streamlit` is not recognised | Use `python -m streamlit run app.py`. |
| `FileNotFoundError: Dataset not found` | Put `Dataset.csv` in the `data` folder. |
| Dashboard says model / report not found | Run `python preprocessing.py` then `python train.py`. |
| `Could not load 'best_model.joblib'` / version warning | Different library versions: `pip install -r requirements.txt` or retrain with `python train.py`. |
| `ModuleNotFoundError: preprocessing` when loading the model | Start Python / Streamlit from the project root folder. |
| Training is slow | Use `python train.py --no-tune`, fewer folds (`--cv-folds 3`), or fewer models. |
| `BrokenProcessPool` or odd multiprocessing errors on Windows | Run single-process: `$env:NRC_N_JOBS = "1"` then train again. |
| Port 8501 already in use | `streamlit run app.py --server.port 8502`. |
| Out of memory | Close other programs; set `$env:NRC_N_JOBS = "1"`. |
| Changed code but dashboard looks old | Press **R** in the browser, or stop and restart Streamlit. |

## 20. Deactivating the virtual environment
```powershell
deactivate
```

## 21. macOS / Linux equivalents
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python preprocessing.py
python train.py
python -m pytest -q
streamlit run app.py
```

## 22. GitHub upload instructions (for later)
Nothing has been uploaded. When all projects are verified:
```powershell
git init
git add .
git commit -m "Netflix audience rating classification"
git branch -M main
git remote add origin https://github.com/<your-username>/netflix-audience-rating-classification.git
git push -u origin main
```
`.gitignore` already excludes `.venv`, caches, `.env` and `models/*.joblib` (regenerate with `python train.py`; remove that line if you want to publish the model file, 21 MB).
Never commit secrets (this project has none).

## 23. Limitations and future improvements
- Metadata is only a proxy for content: plot, dialogue, violence or nudity (what raters actually assess) are not available.
- Overall accuracy is modest (54%); neighbouring ratings are inherently hard to separate from metadata.
- TV-Y7-FV, NC-17 and UR have too few titles to learn or evaluate; metrics for them are unreliable.
- 8 near-duplicate rows (same title, type and year) could fall on both sides of the split (tiny effect, reported but not removed).
- Single train/test split: test numbers carry sampling noise (see CV standard deviations).
- Ideas: add title/description text (TF-IDF or embeddings) with a leakage review, ordinal-aware models (ratings have an order), probability calibration, repeated cross-validation, cost-sensitive learning, SHAP explanations, more data for rare classes.

## 24. Interview cheat-sheet
1. **Problem:** predict maturity rating (14 classes) from metadata; *not* viewer satisfaction.
2. **Data issues:** "Not Given" placeholders, high-cardinality director/country, severe imbalance (36% vs 3 titles).
3. **No leakage:** split first, pipelines, encoders fitted on training folds only, target/ID/title excluded.
4. **Why macro-F1:** accuracy hides failure on small classes (the baseline gets 36% accuracy).
5. **Selection:** CV on training data (second independent CV after tuning); test set only for the final report.
6. **Result:** Random Forest CV macro-F1 0.400 vs baseline 0.042; genre is the most important signal.
7. **Honest limits:** rare classes can't be evaluated; neighbouring ratings blur together; metadata is a weak proxy.
