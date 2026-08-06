"""
Intelligent dataset analysis: profile every column, detect likely target,
check class balance, and run a fast linear-separability probe.

Everything here is a deterministic statistic or a cheap model fit -
no LLM calls, so results are reproducible and explainable.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def profile_columns(df: pd.DataFrame) -> list:
    """Per-column stats: dtype, missing %, uniqueness, distribution summary."""
    profiles = []
    for col in df.columns:
        series = df[col]
        n_missing = int(series.isna().sum())
        n_unique = int(series.nunique(dropna=True))
        is_numeric = pd.api.types.is_numeric_dtype(series)

        entry = {
            "column": col,
            "dtype": "numeric" if is_numeric else "categorical",
            "missing_count": n_missing,
            "missing_pct": round(100 * n_missing / max(len(series), 1), 2),
            "unique_count": n_unique,
        }
        if is_numeric:
            desc = series.describe()
            entry.update({
                "min": _safe_round(desc.get("min")),
                "max": _safe_round(desc.get("max")),
                "mean": _safe_round(desc.get("mean")),
                "std": _safe_round(desc.get("std")),
            })
        else:
            top = series.value_counts(dropna=True).head(5)
            entry["top_categories"] = {str(k): int(v) for k, v in top.items()}
        profiles.append(entry)
    return profiles


def _safe_round(v, ndigits=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return round(float(v), ndigits)


def detect_target_column(df: pd.DataFrame, requested: str = None) -> str:
    """Picks the most likely target column if not explicitly chosen."""
    if requested and requested in df.columns:
        return requested
    if "target" in df.columns:
        return "target"
    # Heuristic: last column is the conventional target position
    return df.columns[-1]


def class_balance(df: pd.DataFrame, target_col: str) -> dict:
    counts = df[target_col].value_counts(dropna=True)
    total = int(counts.sum())
    return {
        "classes": {str(k): int(v) for k, v in counts.items()},
        "is_balanced": bool((counts.min() / counts.max()) > 0.5) if len(counts) > 1 else True,
        "n_classes": int(len(counts)),
        "total": total,
    }


def check_regression_curvature(X: np.ndarray, y: np.ndarray) -> dict:
    """
    Fast probe for regression targets: fit a plain linear regression and a
    degree-2 polynomial regression on the same (scaled) data, and compare R².
    A meaningfully better polynomial fit is the concrete signal behind
    recommending polynomial regression over plain linear regression - same
    'show your work' spirit as check_linear_separability.
    """
    if X.shape[0] < 10:
        return {"checked": False, "reason": "not enough data"}

    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import PolynomialFeatures
    from sklearn.pipeline import make_pipeline

    X_scaled = StandardScaler().fit_transform(X)
    try:
        lin = LinearRegression().fit(X_scaled, y)
        r2_linear = lin.score(X_scaled, y)

        # Degree-2 terms on more than a few features get large fast - cap it
        # so this stays a cheap probe rather than an expensive feature blowup.
        degree = 2 if X_scaled.shape[1] <= 6 else 1
        if degree == 1:
            return {"checked": True, "r2_linear": round(float(r2_linear), 3), "r2_polynomial": None, "looks_nonlinear": False, "reason": "too many features to probe polynomial terms cheaply"}

        poly = make_pipeline(PolynomialFeatures(degree=degree, include_bias=False), LinearRegression())
        poly.fit(X_scaled, y)
        r2_poly = poly.score(X_scaled, y)
    except Exception:
        return {"checked": False, "reason": "probe failed"}

    improvement = r2_poly - r2_linear
    return {
        "checked": True,
        "r2_linear": round(float(r2_linear), 3),
        "r2_polynomial": round(float(r2_poly), 3),
        "looks_nonlinear": bool(improvement > 0.05),
    }


CORRELATION_COLUMN_CAP = 60


def correlation_matrix(df: pd.DataFrame) -> dict:
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] < 2:
        return {}
    if numeric_df.shape[1] > CORRELATION_COLUMN_CAP:
        # A full pairwise matrix is O(columns^2) - fine for dozens of columns,
        # not for a dataset with hundreds of them. Cap it rather than let one
        # wide upload stall the whole profile endpoint.
        numeric_df = numeric_df.iloc[:, :CORRELATION_COLUMN_CAP]
    corr = numeric_df.corr().round(3)
    # A constant-value column produces NaN correlations; swap to None so the
    # response stays valid JSON (Python's json module emits literal NaN otherwise,
    # which is not valid JSON and breaks JSON.parse in the browser).
    corr = corr.astype(object).where(pd.notnull(corr), None)
    return corr.to_dict()


def check_linear_separability(X: np.ndarray, y: np.ndarray) -> dict:
    """
    Fast probe: reduce to 2 PCA components (or use raw features if already <=2),
    fit a plain logistic regression, and read off training accuracy.
    High accuracy => roughly linearly separable => simple models should work well.
    This is the 'why' behind the recommendation engine, not a black box.
    """
    if X.shape[0] < 10 or len(np.unique(y)) < 2:
        return {"checked": False, "reason": "not enough data or only one class"}

    X_scaled = StandardScaler().fit_transform(X)
    if X_scaled.shape[1] > 2:
        X_reduced = PCA(n_components=2, random_state=42).fit_transform(X_scaled)
    else:
        X_reduced = X_scaled

    try:
        clf = LogisticRegression(max_iter=500)
        clf.fit(X_reduced, y)
        acc = clf.score(X_reduced, y)
    except Exception:
        return {"checked": False, "reason": "probe failed"}

    return {
        "checked": True,
        "linear_probe_accuracy": round(float(acc), 3),
        "likely_linearly_separable": bool(acc > 0.85),
    }


def profile_dataset(df: pd.DataFrame, target_col: str = None) -> dict:
    """Top-level entry point: full profile used by the dashboard."""
    target_col = detect_target_column(df, target_col)
    feature_cols = [c for c in df.columns if c != target_col]

    result = {
        "n_rows": int(len(df)),
        "n_features": len(feature_cols),
        "target_column": target_col,
        "columns": profile_columns(df),
        "correlation": correlation_matrix(df),
    }

    # The separability/curvature probes are just quick diagnostic model fits -
    # they don't need to touch all 300,000 rows of an uploaded CSV to give a
    # useful answer, and doing so would make profiling noticeably slow. Cap
    # the probe sample size; actual preprocessing/training later still uses
    # every row.
    PROBE_SAMPLE_CAP = 20_000
    probe_df = df if len(df) <= PROBE_SAMPLE_CAP else df.sample(PROBE_SAMPLE_CAP, random_state=42)
    if len(df) > PROBE_SAMPLE_CAP:
        result["probe_sampled"] = f"Diagnostic checks below ran on a random sample of {PROBE_SAMPLE_CAP:,} of {len(df):,} rows for speed - preprocessing and training still use the full dataset."

    y_series = df[target_col].dropna()
    is_target_numeric = pd.api.types.is_numeric_dtype(y_series)
    looks_continuous = is_target_numeric and y_series.nunique() > max(20, 0.2 * len(y_series))

    numeric_feature_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()

    if not looks_continuous:
        result["class_balance"] = class_balance(df, target_col)
        if numeric_feature_cols:
            X = probe_df[numeric_feature_cols].fillna(probe_df[numeric_feature_cols].median()).values
            y = probe_df[target_col].values
            result["separability"] = check_linear_separability(X, y)
    else:
        if numeric_feature_cols:
            X = probe_df[numeric_feature_cols].fillna(probe_df[numeric_feature_cols].median()).values
            y = probe_df[target_col].values
            result["curvature"] = check_regression_curvature(X, y)

    return result