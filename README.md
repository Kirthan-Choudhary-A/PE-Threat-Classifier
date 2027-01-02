# Machine-Learning-Based Classification of Executable Files Using Static Analysis

A university malware-analysis lab project. It trains and compares three classifiers (Logistic Regression, Decision Tree, Random Forest) that label Windows PE files as benign (0) or malicious (1), using only statically extracted PE-header features from the ClaMP dataset. All models are tuned with cross-validation on a single training split, and the held-out test split is used once for the final evaluation. Full write-up: [report/REPORT.md](report/REPORT.md).

## Safety note

This project works only from a pre-extracted feature CSV. No malware binary is downloaded, unpacked, or executed at any point.

## Dataset

`data/ClaMP_Integrated-5184.csv` is the dataset file (ClaMP, 69 PE-header features plus the `class` label). Despite the "5184" in the file name, it actually contains 5,210 rows. It is already included in `data/`.

Source: [urwithajit9/ClaMP](https://github.com/urwithajit9/ClaMP) (Classification of Malware with PE headers).

## Install

```
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt
```

## Run (in order, from the project root)

```
python src/prepare_data.py      # clean, dedupe, EDA, ONE stratified 80/20 split (seed 42)
python src/analyze_features.py  # feature analysis on the train split only; writes selected_features.txt
python src/train_models.py      # GridSearchCV (5-fold) on train only; saves models/*.joblib
python src/evaluate_models.py   # opens the test split once; metrics, plots, evaluation_summary.txt
python src/robustness_cv.py     # optional: CV-only robustness check (train split), wider LR C grid
python src/dll_shortcut_cv.py   # optional: CV-only check of the DLL-like flag shortcut (train split)
python src/repeated_splits.py   # optional: variance across 20 random splits (about 2 minutes)
python src/improve_cv.py        # optional: CV-only search for better models (about 10 minutes; found no clear gain)
python src/evaluate_triage.py   # optional: what the dashboard's Uncertain label does on the test split
python src/grouped_cv.py        # optional: effect of near-twin files on CV scores
python src/threshold_cv.py      # optional: thresholds for a target false-positive rate, and calibration
```

Each script depends on the output of the previous one. Seed 42 is used everywhere.

## Second experiment: EMBER2024

The same three model types on newer data with 2,568 features (report section 6.13). It uses extracted features only, about 0.6 GB of downloads and 2 GB of disk, outside the repo (`EMBER_DIR`, default `~/datasets/ember2024`). Use a separate environment there so the dashboard can find it:

```
python -m venv --system-site-packages ~/datasets/ember2024/venv
~/datasets/ember2024/venv/Scripts/python -m pip install -r requirements-ember.txt   # Linux/macOS: venv/bin/python
```

Then, with that Python:

```
src/ember_download.py        # sample of the weekly files
src/ember_train.py           # tune, train, evaluate -> outputs/ember_*
src/ember_signature_cv.py    # optional: digital-signature shortcut check
src/ember_challenge.py       # optional: recall on evasive malware (31 MB download)
src/ember_reweight.py        # optional: reweighting against the signature shortcut
src/ember_twins.py           # optional: near-twin files across the EMBER split
src/ember_scan.py --probe    # optional: false alarms on installed programs
```

Once the models exist, the dashboard's executable scan shows their scores too.

## Demo dashboard

After running the four scripts above (the dashboard reads their saved outputs and models), start it from the project root:

```
python -m streamlit run src/app.py
```

Use `python -m streamlit` (not the bare `streamlit` command) so it runs in the same Python that has the project packages. It opens at http://localhost:8501 with a dark multi-page layout:

- **Overview**: scan counts, activity chart and recent scans (zeros and empty states until you scan something), plus the real test accuracy.
- **Scan File**: score a dataset sample (with what-if editing), an uploaded feature CSV (template provided), or an uploaded Windows executable (**approximate**: parsed statically with `pefile`, never run; 10 of the 58 features are guessed or defaulted, and the report says which). Shows all three models, PE sections and imports, "outside training data" warnings, what pushes the score up, top features vs dataset medians, and a Markdown download.
- **Scan History**: search, filter, export, open a report, or compare two scans.
- **Model Performance**: real test metrics, grouped bar chart, ROC and precision-recall curves, confusion matrices, feature importance, CV vs test and the robustness check.
- **Dataset Explorer**: class balance, data-quality counts, per-class feature histograms and a correlation heatmap.
- **About Project**: method and limitations.

Scans are stored in `data/scans.db` (not committed). Uploaded executables are parsed in a separate process with a timeout and deleted afterwards; only their features and SHA-256 are stored. Nothing is ever executed. Real-file scanning has only been checked for false alarms on programs installed on this PC (`python src/probe_benign_files.py`, results in `outputs/real_file_probe.txt`), not on malware. Dataset samples come from the test split, which was already scored once, so they illustrate the models and are not a new evaluation.

A scan has three possible verdicts: **Potentially malicious**, **Predicted benign** and **Uncertain** (the selected model's score is within 0.40 to 0.60, or the three models disagree). Uncertain is a triage label on top of unchanged models; on the test split it sets aside 5.6% of files and catches 8 of the Random Forest's 11 mistakes (`outputs/triage_check.md`, report section 6.10).

Tests: `pip install pytest`, then `python -m pytest` (also run by GitHub Actions on every push). Screenshots of every page are in `report/screenshots/` (regenerate with `python tests/take_screenshots.py`, needs `pip install playwright` and Microsoft Edge; it uses a throwaway scan database).

## Folder structure

```
data/      dataset CSV and the persisted split (X_train, X_test, y_train, y_test)
src/       the pipeline scripts, plus app.py and views/ (dashboard)
tests/     dashboard tests (pytest)
models/    trained pipelines (logistic_regression, decision_tree, random_forest .joblib)
outputs/   all results: text summaries, CSV tables, PNG plots
report/    REPORT.md, screenshots/
```

## Where the results are

- `outputs/eda_summary.txt` - dataset cleaning and split sizes
- `outputs/feature_analysis.txt`, `outputs/selected_features.txt` - feature analysis and the 58 kept features
- `outputs/cv_results.csv`, `outputs/cv_best_params.json` - cross-validation results and best hyperparameters
- `outputs/metrics.csv`, `outputs/evaluation_summary.txt` - final test-set metrics
- `outputs/robustness_cv.csv`, `outputs/lr_C_extended_cv.csv` - robustness check (CV on train only)
- `outputs/dll_shortcut_cv.csv`, `outputs/dll_shortcut_subgroups.csv` - DLL-like flag check (CV on train only)
- `outputs/repeated_splits.csv`, `outputs/repeated_splits_summary.csv` - variation across 20 random splits
- `outputs/grouped_cv.csv` - random vs grouped cross-validation (near-twin files)
- `outputs/threshold_cv.csv` - thresholds and calibration (CV on train only)
- `outputs/*.png` - confusion matrices, ROC curves, model comparison, feature importance

## Report

See [report/REPORT.md](report/REPORT.md) for the aim, method, results and limitations.

## License

The code is under the [MIT License](LICENSE). The ClaMP dataset in `data/` belongs to its authors and is not covered by it.
