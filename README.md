# Gut Microbiome Features and Discrimination of Concurrent Possible Sarcopenia in Middle-Aged Women: An Exploratory Secondary Analysis of a Randomized Controlled Trial


Research code for a machine learning pipeline that integrates gut microbiome and clinical features for sarcopenia risk stratification in middle-aged women.

## Directory structure

```
.
├── main_p.py                      # Runs the full analysis
├── data/
│   ├── README.md                  # Input file format
│   └── data.xlsx                  # Synthetic input (sheet: sheet1)
├── src/
│   ├── README.md                  # What each module does
│   ├── preprocessing.py           # CLR transform
│   ├── feature_selection.py       # LASSO feature selection
│   ├── models.py                  # Classifiers
│   ├── model_search.py            # Hyperparameter search
│   ├── roc_metrics.py             # Imported by visualization; 5-fold helpers unused by main
│   ├── visualization_p.py         # Confusion matrix, SHAP, PCA
│   ├── stable_pca.py              # PCA input, coordinate, and loading Excel
│   ├── sta_bootstrap.py           # AUC bootstrap
│   └── sta_NRI.py                 # NRI
├── requirements.txt
└── LICENSE
```

Result folders are created when `main_p.py` runs and are not stored in the repository. See Usage for where they are written.

## `src/` modules

| File | Description |
|------|-------------|
| `preprocessing.py` | Microbiome preprocessing transformers (e.g., CLR / centred log-ratio) |
| `feature_selection.py` | LASSO-based feature selection (`SelectFromModel`) |
| `models.py` | Default ML classifiers (Logistic, RF, SVM, XGBoost, etc.) |
| `model_search.py` | Hyperparameter grids for Smart Conservative GridSearch |
| `roc_metrics.py` | Contains 5-fold OOF and Table 2 helpers, which `main_p.py` does not call. The running 5-fold loop is `StratifiedGroupKFold` in `main_p.py`. `visualization_p.py` imports this file, so it has to stay. |
| `visualization_p.py` | Figures produced by `main_p.py`: confusion matrix, SHAP summary, and PCA (score plot, scree, loadings) |
| `stable_pca.py` | PCA input Excel, plus coordinate and loading Excel |
| `sta_bootstrap.py` | Bootstrap comparison of AUC |
| `sta_NRI.py` | Net reclassification improvement |

## Installation

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Usage

From the project root:

```bash
python main_p.py
```

Cross-validation is switched in `main_p.py` with `RUN_MODE`. Only one mode runs.

- `5FOLDCV` (default): 5-fold group cross-validation, repeated 100 times.
- `LOPOCV`: leave-one-participant-out, one pass. Set `RUN_MODE = 'LOPOCV'` to use this instead of 5-fold.

Default input path:

- `data/data.xlsx` (sheet name: `sheet1`)

Outputs:

- Graphs, Excel files, and the console log go in `{output root}/{YYYYMMDD}_run`.
- If that folder already exists, the run uses `{YYYYMMDD}_run_(1)`, `{YYYYMMDD}_run_(2)`, and so on.
- With `data/data.xlsx` in this repository and `BASE_OUTPUT_DIR` unset, the output root is the `output` folder four directories above that Excel file. That is two directories above the repository, not `./output` inside the clone.

## Environment variables (optional)

| Variable | Default | Description |
|----------|---------|-------------|
| `BASE_OUTPUT_DIR` | `output` four directories above `data/data.xlsx` | Root directory for analysis outputs. Set this to a path such as `./output` to keep results inside the repository. |

## Data notes

- This repository includes **synthetic dummy data only**, with placeholder names (`Taxon_1`–`Taxon_5`, `Clin_1`–`Clin_5`).
- Do not commit real study data.
- For local runs with your own data, replace `data/data.xlsx` using the same sheet name (`sheet1`) and keep a `DH` column plus `SampleID` in `group_participant_visit` form.
- Target definition: `DH < 18` → sarcopenia (0), `DH ≥ 18` → normal (1)

## License and Acknowledgements

This research code has been developed by the Functional Nutrition Microbiome Laboratory (기능성 영양 마이크로바이옴 연구실), including Minkyung Son, Subin Hwang, Hyunsook Kim and others. It is distributed under a **Non-Commercial Research License**. The Software may be used for non-commercial research, education, and academic purposes only. **Commercial use, sale, and commercial sublicensing are not permitted.** Patent rights are reserved by the copyright holders.

See [LICENSE](LICENSE) for the full license text. For commercial licensing inquiries, please use the contact information below.

## Contact

For questions about this repository, please contact Minkyung Son at [smkkms402@gmail.com](mailto:smkkms402@gmail.com).
