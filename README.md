# Integrating Gut Microbiome and Clinical Features Improves Sarcopenia Risk Stratification in Middle-Aged Women

Research code for a machine learning pipeline that integrates gut microbiome and clinical features for sarcopenia risk stratification in middle-aged women.

## Directory structure

```
.
├── main_p.py                 # Main analysis script
├── input/Data/Final/
│   └── dummy_data.xlsx       # Public dummy input data
├── OR/OR.py                  # Odds ratio / forest plot auxiliary analysis
├── Heatmap/spearman_heatmap.py
├── src/                      # Preprocessing, modeling, and visualization modules
├── output/                   # Created at runtime (gitignored)
├── requirements.txt
└── LICENSE
```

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
| `shared_features.py` | Shared microbiome and clinical feature lists |
| `feature_loader.py` | Load feature lists (from Excel path or `shared_features` defaults) |
| `debug_roc_trace.py` | ROC / prediction debug tracing to JSON |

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

- `input/Data/Final/dummy_data.xlsx` (sheet name: `Merged`)

Outputs:

- Graphs, Excel files, and logs under `output/<date>_.../`

Run auxiliary scripts only:

```bash
python OR/OR.py
python Heatmap/spearman_heatmap.py
```

## Environment variables (optional)

| Variable | Default | Description |
|----------|---------|-------------|
| `AUTO_CONFIRM` | `1` | Skip interactive y/n prompts when `1`. Set to `0` to confirm manually. |
| `BASE_OUTPUT_DIR` | `./output` | Root directory for analysis outputs |
| `FEATURE_EXCEL_PATH` | (none) | If set, load feature lists from this Excel file first |

Examples:

```bash
# Windows PowerShell
$env:AUTO_CONFIRM="0"; python main_p.py

# bash
AUTO_CONFIRM=0 python main_p.py
```

## Data notes

- This repository includes **synthetic dummy data only**, with **anonymized feature names** (`Microbe_001`, `Clin_001`, …) so real taxon / clinical variable names remain private until paper publication.
- Do not commit real study data or the private name-mapping file (`private/feature_name_map.json`, gitignored).
- For local runs with your own data, replace `dummy_data.xlsx` using the same sheet name (`Merged`) and keep a `DH` column. Rename columns to match `src/shared_features.py`, or restore real names locally via your private mapping.
- Target definition: `DH < 18` → sarcopenia (0), `DH ≥ 18` → normal (1)

## License and Acknowledgements

This research code has been developed by the Functional Nutrition Microbiome Laboratory (기능성 영양 마이크로바이옴 연구실), including Minkyung Son, Subin Hwang, Hyunsook Kim and others. It is distributed under a **Non-Commercial Research License**. The Software may be used for non-commercial research, education, and academic purposes only. **Commercial use, sale, and commercial sublicensing are not permitted.** Patent rights are reserved by the copyright holders.

See [LICENSE](LICENSE) for the full license text. For commercial licensing inquiries, please use the contact information below.

## Contact

For questions about this repository, please contact Minkyung Son at [smkkms402@gmail.com](mailto:smkkms402@gmail.com).
