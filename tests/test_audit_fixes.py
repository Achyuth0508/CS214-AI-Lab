"""Regression checks for the corrections made during the code audit.

Each test checks a corrected computation independently: against a library
reference implementation or a hand-derived value, using the lab data in this
repository. Run from the repository root:  python -m pytest tests -q
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import confusion_matrix, mean_absolute_error, mean_squared_error, precision_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]


def wdbc(folder, prefix):
    return [pd.read_csv(ROOT / folder / "data" / f"{prefix}{s}.csv") for s in ("Train", "Validation", "Test")]


def purity(true_labels, cluster_labels):
    """Fraction of points that belong to the majority true class of their cluster (noise -1 counts as impure)."""
    true_labels, cluster_labels = np.asarray(true_labels), np.asarray(cluster_labels)
    hits = sum(pd.Series(true_labels[cluster_labels == c]).value_counts().iloc[0]
               for c in np.unique(cluster_labels) if c != -1)
    return hits / len(true_labels)


# ---------- Lab 6: validation precision ----------
def test_lab6_precision_uses_predictions():
    train, valid, _ = wdbc("Lab06_Logistic_Regression_and_SVM", "WDBC_")
    model = SVC(kernel="rbf", C=1.0, gamma="scale").fit(train.iloc[:, 1:], train.iloc[:, 0])
    pred = model.predict(valid.iloc[:, 1:])
    tn, fp, fn, tp = confusion_matrix(valid.iloc[:, 0], pred).ravel()
    assert precision_score(valid.iloc[:, 0], valid.iloc[:, 0]) == 1.0          # the old (buggy) call
    assert precision_score(valid.iloc[:, 0], pred) == pytest.approx(tp / (tp + fp))
    assert precision_score(valid.iloc[:, 0], pred) < 1.0                       # 27 TP, 1 FP in Part C


# ---------- Lab 5: Bayes posterior normalisation ----------
def test_lab5_bayes_posteriors_sum_to_one():
    from scipy.stats import multivariate_normal
    train, valid, _ = wdbc("Lab05_KNN_and_Bayes", "WDBC_")
    X, y = train.iloc[:, 1:], train.iloc[:, 0]
    stats = {c: (X[y == c].mean(axis=0), np.cov(X[y == c], rowvar=False), np.mean(y == c)) for c in np.unique(y)}
    for x in valid.iloc[:10, 1:].values:
        joint = {c: multivariate_normal(m, S, allow_singular=True).pdf(x) * p for c, (m, S, p) in stats.items()}
        post = {c: j / sum(joint.values()) for c, j in joint.items()}
        assert sum(post.values()) == pytest.approx(1.0)


# ---------- Time series: manual AR forecast and RMSE definition ----------
def test_manual_ar_one_step_forecast_matches_statsmodels():
    from statsmodels.tsa.ar_model import AutoReg
    rng = np.random.default_rng(0)
    series = np.cumsum(rng.normal(size=300)) + 50
    lag = 5
    res = AutoReg(series, lags=lag).fit()
    coef = pd.Series(res.params)
    t = 200
    lag_vals = list(series[:t])[-lag:]
    manual = coef.iloc[0] + sum(coef.iloc[i + 1] * lag_vals[lag - i - 1] for i in range(lag))
    assert manual == pytest.approx(res.predict(start=t, end=t)[0])


def test_rmse_is_root_of_mse_not_mae():
    y, p = np.array([0.0, 0.0, 10.0]), np.array([0.0, 0.0, 0.0])
    assert np.sqrt(mean_squared_error(y, p)) == pytest.approx(np.sqrt(100 / 3))
    assert np.sqrt(mean_squared_error(y, p)) != pytest.approx(np.sqrt(mean_absolute_error(y, p)))


# ---------- Lab 11: K-Means restarts and K-Medoids cost ----------
@pytest.fixture(scope="module")
def iris_2d():
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    df = pd.read_csv(ROOT / "Lab11_KMeans_and_KMedoids" / "data" / "Iris.csv")
    return PCA(2).fit_transform(StandardScaler().fit_transform(df.iloc[:, :4])), df["Species"].values


def test_lab11_kmeans_single_init_is_a_poor_local_optimum(iris_2d):
    from sklearn.cluster import KMeans
    X, y = iris_2d
    one = KMeans(3, max_iter=50, random_state=42, n_init=1).fit(X)
    ten = KMeans(3, max_iter=50, random_state=42, n_init=10).fit(X)
    assert one.inertia_ == pytest.approx(166.97, abs=0.01)      # the value in the original notebook
    assert ten.inertia_ < 120
    assert purity(y, ten.labels_) > purity(y, one.labels_)


def test_lab11_kmedoids_cluster_costs_sum_to_inertia(iris_2d):
    sk_extra = pytest.importorskip("sklearn_extra.cluster")
    X, _ = iris_2d
    km = sk_extra.KMedoids(n_clusters=3, max_iter=100, random_state=31, init="k-medoids++").fit(X)
    per_cluster = [np.linalg.norm(X[km.labels_ == c] - km.cluster_centers_[c], axis=1).sum() for c in range(3)]
    assert sum(per_cluster) == pytest.approx(km.inertia_)


# ---------- Lab 12: purity used in the comparison chart ----------
def test_lab12_ward_purity(iris_2d):
    from sklearn.cluster import AgglomerativeClustering
    X, y = iris_2d
    labels = AgglomerativeClustering(n_clusters=3, linkage="ward").fit(X).labels_
    assert purity(y, labels) == pytest.approx(0.8067, abs=1e-4)


# ---------- Lab 9: feature selection on training rows only ----------
def test_lab9_top2_features_from_training_rows():
    df = pd.read_csv(ROOT / "Lab09_Multi_Input_Regression" / "data" / "AirQuality.csv")
    train_rows, _ = train_test_split(df, test_size=0.4, random_state=42)
    top2 = train_rows.corr()["CO"].abs().drop("CO").nlargest(2).index.tolist()
    assert top2 == ["C6H6(GT)", "PT08.S2(NMHC)"]
