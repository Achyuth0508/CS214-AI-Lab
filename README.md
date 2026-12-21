# CS214 Artificial Intelligence Laboratory

Lab work for CS214 (Artificial Intelligence Laboratory) at IIT Dharwad: classical machine learning, neural networks, regression, clustering and time-series forecasting in Python (scikit-learn, PyTorch, statsmodels).

## Repository structure

```
.
├── Lab04_Data_Preprocessing/          WDBC: train/validation/test split, standardisation, PCA
├── Lab05_KNN_and_Bayes/               K-NN, Gaussian Bayes classifier, Naive Bayes
├── Lab06_Logistic_Regression_and_SVM/ Logistic regression + SVM (linear/RBF/poly) on 3 data versions
├── Lab07_Neural_Networks/             PyTorch MLPs (1 and 2 hidden layers) for classification
├── Lab08_Single_Input_Regression/     CO prediction from one sensor: linear, polynomial, NN
├── Lab09_Multi_Input_Regression/      CO prediction from top-2 and all 12 features
├── Lab11_KMeans_and_KMedoids/         K-Means, K-Medoids, elbow method, purity (Iris)
├── Lab12_Hierarchical_and_DBSCAN/     Agglomerative clustering, dendrogram, DBSCAN (Iris)
├── TimeSeries_Autoregression/         Autocorrelation and AR(p) forecasting of COVID-19 cases
├── tests/                             Regression tests for the audited computations
├── AUDIT_REPORT.md                    Code-audit findings and corrections
├── requirements.txt
└── README.md
```

Each lab folder follows the same layout:

```
LabNN_Topic/
├── PartA_<Description>.ipynb   one notebook per assignment part, in order
├── PartB_<Description>.ipynb
├── LabNN_Question.pdf          assignment sheet (where available)
└── data/                       datasets read and written by the notebooks
```

### Notebook index

| Lab | Notebooks |
|---|---|
| 04 Data Preprocessing | `PartA_Train_Validation_Test_Split`, `PartB_Standardization`, `PartC_PCA_Analysis` |
| 05 KNN and Bayes | `PartA_KNN_Original_Data`, `PartB_Bayes_Classifier`, `PartC_Naive_Bayes`, `PartD_KNN_Standardized_Data`, `PartE_KNN_PCA2_Data` |
| 06 Logistic Regression and SVM | Parts A–D: original data · E–H: standardised · I–L: PCA (l=10), each as `LogReg`, `SVM_Linear`, `SVM_RBF`, `SVM_Polynomial` · `PartM_Accuracy_Summary` |
| 07 Neural Networks | `PartA_MLP_Standardized_Data`, `PartB_MLP_PCA10_Data`, `PartC_Accuracy_Summary` |
| 08 Single-Input Regression | `PartA_Linear_Regression`, `PartB_Polynomial_Regression`, `PartC_Neural_Network` |
| 09 Multi-Input Regression | Problem 1 (top-2 features): `P1_PartA_Linear_Regression_Top2`, `P1_PartB_Polynomial_Regression_Top2`, `P1_PartC_Neural_Network_Experiments_Top2`, `P1_Complete_Solution_Top2` · Problem 2 (all 12 features): `P2_Complete_Solution_All12` |
| 11 K-Means and K-Medoids | `KMeans_and_KMedoids_Clustering` |
| 12 Hierarchical and DBSCAN | `Hierarchical_and_DBSCAN_Clustering` |
| Time-series | `AR_Forecasting_COVID_Cases` |

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt   # CPU-only PyTorch: pip install torch --index-url https://download.pytorch.org/whl/cpu
jupyter notebook
```

Open each notebook from its own lab folder; data paths are relative (`data/...`).
Run the tests from the repository root: `python -m pytest tests -q`.

**Lab 11 note.** `KMedoids` comes from `scikit-learn-extra`, which fails to import with scikit-learn ≥ 1.6. Either install `scikit-learn<1.6`, or run this before importing it:

```python
import numpy as np, sklearn.utils.extmath as em
em.stable_cumsum = lambda a, axis=None, rtol=1e-05, atol=1e-08: np.cumsum(a, axis=axis, dtype=np.float64)
```

## Data

| Dataset | Used in | Status |
|---|---|---|
| `WDBC_*.csv`, `WDBC_Scaled_*.csv`, `WDBC_PCA10_*.csv` | Labs 5–7 | included (provided with the labs) |
| `AirQuality.csv` | Lab 9 | included |
| `Iris.csv` | Labs 11–12 | included (UCI Iris; reproduces the original results exactly) |
| `WisconsinDiagnosticBreastCancer (copy).csv` | Lab 4 Part A (Parts B, C use its output) | not included: place in `Lab04_Data_Preprocessing/data/` |
| `AirQuality.csv` (Lab 8 version, with `Date`, `Time`, `CO(GT)`) | Lab 8 | not included: place in `Lab08_Single_Input_Regression/data/` |
| `WDBC_PCA2_*.csv` | Lab 5 Part E | not included |
| `daily_covid_cases.csv` | Time-series | not included: place in `TimeSeries_Autoregression/data/` |

## Audit

The code was audited and genuine errors were corrected; each corrected cell has an **Audit note** above it. Details are in [AUDIT_REPORT.md](AUDIT_REPORT.md).
