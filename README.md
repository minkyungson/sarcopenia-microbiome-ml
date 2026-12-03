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
│   ├── roc_metrics.py             # 5-fold performance
│   ├── visualization_p.py         # Figures
│   ├── excel_charts.py            # Insert figures into Excel
│   ├── stable_pca.py              # PCA
│   ├── save_figure2_roc_rebuild.py
│   ├── sta_bootstrap.py           # AUC bootstrap
│   └── sta_NRI.py                 # NRI
├── requirements.txt
└── LICENSE
```

`output/` is created when `main_p.py` runs and is not stored in the repository.

## `src/` modules

| File | Description |
|------|-------------|
| `preprocessing.py` | Microbiome preprocessing transformers (e.g., CLR / centred log-ratio) |
| `feature_selection.py` | LASSO-based feature selection (`SelectFromModel`) |
| `models.py` | Default ML classifiers (Logistic, RF, SVM, XGBoost, etc.) |
| `model_search.py` | Hyperparameter grids for Smart Conservative GridSearch |
| `roc_metrics.py` | 5-fold OOF evaluation and Table 2 / reproducibility metrics |
| `visualization_p.py` | Plots (ROC, SHAP, PCA, calibration, Venn diagrams, etc.) |
| `excel_charts.py` | Insert charts and images into Excel via openpyxl |
| `save_figure2_roc_rebuild.py` | Rebuild and save Figure 2 ROC Excel outputs |
| `stable_pca.py` | Stable PCA inputs and plots |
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

Default input path:

- `data/data.xlsx` (sheet name: `sheet1`)

Outputs:

- Graphs, Excel files, and logs under `output/<date>_.../`

## Environment variables (optional)

| Variable | Default | Description |
|----------|---------|-------------|
| `BASE_OUTPUT_DIR` | `./output` | Root directory for analysis outputs |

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
