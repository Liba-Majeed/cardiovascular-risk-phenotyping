# PCA vs Autoencoder Clustering of Coronary Artery Disease Patients from Four Hospitals

Stability, hospital effects and a hidden label leak in the Kaggle Heart Failure Prediction dataset.

COMP6601 Programming for Data Science (Fall 2026), Project II · Sultan Qaboos University · Liba Majeed Shaikh

---

## What this study does

The Kaggle *Heart Failure Prediction* dataset (918 patients) combines four hospital cohorts from the UCI Heart Disease collection. The label `HeartDisease` indicates **coronary artery disease (CAD)**, not heart failure.

This repository compares **linear (PCA)** and **nonlinear (autoencoder)** compression of the same patient data, each followed by **k-Means** and **Agglomerative (Ward)** clustering, with the uncompressed data (**Raw**) as a baseline. Clusters are judged on three criteria fixed in advance:

1. **Stability:** mean adjusted Rand index (ARI) over 100 bootstrap resamples
2. **Clinical separation:** association with CAD (Cramér's V ≥ 0.3)
3. **Not hospital-driven:** weak association with hospital (Cramér's V < 0.3) **and** a CAD gap of ≥ 30 percentage points between clusters *within* Cleveland and *within* Hungary

Research questions:
- **RQ1:** Do PCA and autoencoder representations lead to different patient clusters?
- **RQ2:** Do the clusters reflect patients, or the hospital they came from?
- **RQ3:** Can hidden data problems in a public dataset mislead unsupervised clustering?

## Key findings

- **Data audit.** By matching every Kaggle row to the original UCI files, the hospital of each patient was reconstructed (Cleveland 303, Hungary 293, VA Long Beach 199, Switzerland 123). Missing values are concentrated by hospital: all Swiss cholesterol values are missing (recorded as 0 in the Kaggle file), and 307 ST_Slope values (33%) were missing, mostly in Hungary and VA.
- **Hidden label leak.** In the Kaggle file, 514 originally missing cells were filled in a way that encodes the diagnosis (for example, missing ST_Slope became *Flat* for every CAD patient and *Up* for every non-CAD patient). This study restores the original blanks and re-imputes them with KNN on features only, which removes the leak.
- **Stability.** k-Means pipelines were stable (mean ARI 0.93 to 0.96); Agglomerative pipelines were not (0.49 to 0.68).
- **Patients or hospitals?** PCA and Raw clusters were strongly linked to hospital (Cramér's V ≈ 0.41) in every analysis. Autoencoder + k-Means clusters were less hospital-driven (V 0.23) and met all three criteria, but separated CAD slightly less (V 0.42 vs 0.49) and depended on the random seed (one of five seeds produced clinically meaningless clusters).
- **The leak inflates results.** Running the same pipeline on Kaggle's filled values raised the autoencoder's CAD association from 0.42 to 0.60. The increase appeared only in hospitals with filled values, not in Cleveland (no missing values).

## Repository structure

```
data/
  raw/                 Original UCI files (processed.cleveland/hungarian/switzerland/va.data), never edited
  processed/           Files created by the notebooks (see below)
heart_disease.csv      Original Kaggle file (918 x 12), never edited
results/               Result tables written by 09_sensitivity
figures/               Figures 1-6 (PNG, 300 dpi), written by 10_figures
tables/                Tables 2-3 (CSV), written by 10_figures
01_ ... 10_*.ipynb     Analysis notebooks, numbered in run order
requirements.txt       Exact package versions
```

## How to reproduce

**Environment:** Python 3.13.0 (Windows, VS Code with Jupyter). Key packages: pandas 3.1.1, numpy 2.5.5, scikit-learn 1.9.1, scipy 1.18.1, torch 2.15.0, matplotlib 3.11.2.

```bash
git clone https://github.com/Liba-Majeed/cardiovascular-risk-phenotyping.git
cd cardiovascular-risk-phenotyping
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Then run the notebooks **in order** (Restart + Run All for each). Every notebook reads the files written by the ones before it.
**Quick option:** all intermediate files (`data/processed/`, `results/`) are included in the repository, so any notebook can also be run on its own. For example, `10_figures.ipynb` regenerates every figure and table in a few seconds without re-running the analysis.

| # | Notebook | What it does | Main outputs |
|---|---|---|---|
| 01 | `01_data_audit.ipynb` | Matches Kaggle rows to the UCI files; reconstructs the hospital column; restores original blanks; verifies the Kaggle label leak | `heart_with_source.csv`, `heart_restored_missing.csv` |
| 02 | `02_imputation.ipynb` | KNN imputation (k = 5) on features only, with checks | `heart_imputed.csv` |
| 03 | `03_pca.ipynb` | Builds the 18-column modelling table; PCA with 7 components (83.2% variance) | `X_model.csv`, `Z_pca.csv` |
| 04 | `04_autoencoder.ipynb` | Autoencoder 18-12-7-12-18; five seeds; seed 42 used for clustering | `Z_ae.csv`, `autoencoder_seed42.pt` |
| 05 | `05_clustering.ipynb` | k-Means and Agglomerative, k = 2-6, chosen by Silhouette on the shared feature space | `cluster_labels_k2.csv` |
| 06 | `06_evaluation.ipynb` | CAD and hospital association, within-hospital gaps, bootstrap stability | printed tables |
| 07 | `07_gower.ipynb` | Reference track: Gower distance + average-linkage clustering | printed tables |
| 08 | `08_cluster_profiles.ipynb` | Feature profiles per cluster (Kruskal-Wallis, chi-square, Benjamini-Hochberg) | printed tables |
| 09 | `09_sensitivity.ipynb` | Decision rules (written before any run); whole pipeline as one function, verified against the main results; all sensitivity analyses | `results/*.csv` |
| 10 | `10_figures.ipynb` | All figures and tables in the report | `figures/*.png`, `tables/*.csv` |

Notebook 09 takes about 10 minutes; the others take seconds to a minute.

### Figures and tables in the report

| Item | File | Made by |
|---|---|---|
| Fig. 1 Study pipeline | `figures/fig1_pipeline.png` | `10_figures.ipynb` |
| Fig. 2 Missing values by hospital | `figures/fig2_missing_by_hospital.png` | `10_figures.ipynb` |
| Fig. 3 Kaggle label leak in ST_Slope | `figures/fig3_kaggle_leak.png` | `10_figures.ipynb` |
| Fig. 4 Bootstrap stability | `figures/fig4_stability.png` | `10_figures.ipynb` (data from `09`) |
| Fig. 5 Hospital composition of the high-risk cluster | `figures/fig5_hospital_composition.png` | `10_figures.ipynb` |
| Fig. 6 Feature effect sizes | `figures/fig6_feature_effects.png` | `10_figures.ipynb` |
| Table 2 Main results | `tables/table2_main_results.csv` | `10_figures.ipynb` |
| Table 3 Sensitivity analyses | `tables/table3_sensitivity.csv` | `10_figures.ipynb` |

### Sensitivity analyses (notebook 09)

Each re-runs the whole pipeline from imputation onwards:
- **S1** without Switzerland (removed before imputation)
- **S2** without cholesterol
- **S3** with Kaggle's filled values (contain the label leak)
- **Five autoencoder seeds** (0, 1, 2, 3, 42)
- **PCA at 90% and 95%** variance (10 and 12 components)

## Leakage prevention

`HeartDisease` and the hospital (`source`) are removed before imputation, scaling, PCA, autoencoder training, clustering and the choice of k, and this is enforced with `assert` statements in every notebook. They are used only in the evaluation steps. The diagnosis was used once during data preparation, only to verify the hospital matching and to audit Kaggle's filled values.

## Reproducibility notes
- All random steps use fixed seeds (42 unless stated).
- Raw data files are never edited; every derived file is created by code.
- Autoencoder outputs can differ in the last decimal places between computers (floating-point arithmetic). In testing on a second machine, latent codes differed by at most 0.006 and the resulting clusters were identical (ARI = 1.0). KNN imputation can differ slightly between library versions when neighbour distances are tied, so use the exact versions in `requirements.txt`.

## Data sources and licences

- fedesoriano (2021). *Heart Failure Prediction Dataset*. Kaggle. https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction (licence: see the dataset page)
- Janosi, A., Steinbrunn, W., Pfisterer, M., Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X (CC BY 4.0)

## Use of AI tools

An AI assistant (Claude, Anthropic) was used for coding support and explanations. All code was run and checked by the author, with explicit checks at every step; all analysis decisions and interpretations are the author's.