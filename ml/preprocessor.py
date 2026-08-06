"""
Data validation & preprocessing: clean, encode, scale, split.

Two modes:
  - manual: the caller supplies scaling / missing-value / encoding / split choices
  - auto:   auto_decide() inspects the data and picks all of those for you

Every step is logged in plain language so the dashboard can show exactly what
happened to the data - in auto mode this log is also how the frontend learns
what was chosen, so it can reflect those choices back in the UI controls.

All operations are vectorized pandas/numpy (no per-row Python loops), so this
comfortably scales to datasets with hundreds of thousands of rows/columns -
the only thing that changes at that scale is which scaler/encoder gets
picked, not how the data is walked.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, LabelEncoder
from sklearn.model_selection import train_test_split

# A one-hot column explosion is the classic way a "small" dataset becomes a
# huge one; if a manually-chosen one-hot column has more unique values than
# this, we fall back to label encoding for that column and say so.
ONEHOT_CARDINALITY_CAP = 50


def auto_decide(df: pd.DataFrame, target_col: str) -> dict:
    """Inspects the data and picks scaling / missing-value / encoding / split
    settings without any input from the user. Every decision comes with a
    one-line reason, in the same spirit as the algorithm recommender: no
    silent black-box choices."""
    feature_cols = [c for c in df.columns if c != target_col]
    numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in feature_cols if c not in numeric_cols]
    n_rows = len(df)

    reasons = {}

    # --- missing-value strategy ---
    total_missing = int(df[feature_cols].isna().sum().sum())
    if total_missing == 0:
        missing = "median"  # inert if nothing is missing, but keeps the pipeline uniform
        reasons["missing"] = "No missing values detected."
    else:
        # Median is robust to outliers and works for any numeric distribution shape;
        # categorical columns always use mode regardless of this setting (see preprocess()).
        missing = "median"
        reasons["missing"] = f"{total_missing} missing value(s) found - filling numeric columns with the median (robust to outliers), categorical columns with the mode."

    # --- scaling strategy: check how outlier-heavy the numeric columns are ---
    if not numeric_cols:
        scaling = "none"
        reasons["scaling"] = "No numeric feature columns to scale."
    else:
        outlier_fracs = []
        for c in numeric_cols:
            col = df[c].dropna()
            if len(col) < 4:
                continue
            q1, q3 = col.quantile(0.25), col.quantile(0.75)
            iqr = q3 - q1
            if iqr == 0:
                continue
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            outlier_fracs.append(float(((col < lo) | (col > hi)).mean()))
        avg_outlier_frac = float(np.mean(outlier_fracs)) if outlier_fracs else 0.0
        if avg_outlier_frac > 0.05:
            scaling = "robust"
            reasons["scaling"] = f"~{avg_outlier_frac*100:.1f}% of numeric values look like outliers (IQR rule) - using robust scaling (median/IQR) instead of mean/std."
        else:
            scaling = "standard"
            reasons["scaling"] = "Numeric columns look reasonably outlier-free - using standard scaling (zero mean, unit variance)."

    # --- encoding strategy: based on categorical cardinality ---
    if not cat_cols:
        encoding = "label"
        reasons["encoding"] = "No categorical feature columns to encode."
    else:
        max_card = max(int(df[c].nunique()) for c in cat_cols)
        if max_card <= 10:
            encoding = "onehot"
            reasons["encoding"] = f"Categorical columns have at most {max_card} unique values - one-hot encoding won't blow up the feature count."
        else:
            encoding = "label"
            reasons["encoding"] = f"A categorical column has {max_card} unique values - one-hot would explode the feature count, so using label encoding instead."

    # --- split ratio: scale the test fraction to dataset size ---
    if n_rows > 50_000:
        test_size = 0.1
        reasons["split"] = f"{n_rows:,} rows is plenty - a 10% test split still leaves a large, statistically solid holdout set while maximizing training data."
    elif n_rows < 200:
        test_size = 0.3
        reasons["split"] = f"Only {n_rows} rows - using a larger 30% test split so the holdout metrics aren't just noise from 1-2 samples."
    else:
        test_size = 0.2
        reasons["split"] = "A standard 80/20 train/test split fits this dataset size well."

    return {"scaling": scaling, "missing": missing, "encoding": encoding, "test_size": test_size, "reasons": reasons}


def preprocess(df: pd.DataFrame, target_col: str, mode: str = "manual",
               scaling: str = "standard", missing: str = "median",
               encoding: str = "label", test_size: float = 0.2, seed: int = 42):
    """
    mode: 'manual' uses the scaling/missing/encoding/test_size passed in as-is.
          'auto' ignores them and calls auto_decide() instead.

    Returns a dict with the split arrays, a human-readable log, and the
    *resolved* settings actually used (important in auto mode, where the
    frontend needs to know what was chosen to reflect it in the UI).
    """
    log = []
    resolved = {"scaling": scaling, "missing": missing, "encoding": encoding, "test_size": test_size}

    if mode == "auto":
        decision = auto_decide(df, target_col)
        resolved.update({k: decision[k] for k in ("scaling", "missing", "encoding", "test_size")})
        for reason in decision["reasons"].values():
            log.append(f"[auto] {reason}")

    scaling, missing, encoding, test_size = (
        resolved["scaling"], resolved["missing"], resolved["encoding"], resolved["test_size"]
    )

    work = df.copy()
    feature_cols = [c for c in work.columns if c != target_col]

    # 1. Missing value handling (vectorized - safe at any row count)
    for col in feature_cols:
        n_missing = int(work[col].isna().sum())
        if n_missing == 0:
            continue
        if pd.api.types.is_numeric_dtype(work[col]):
            if missing == "drop":
                continue  # handled by a single dropna below, not per-column
            fill_val = work[col].mean() if missing == "mean" else work[col].median()
            work[col] = work[col].fillna(fill_val)
            log.append(f"Filled {n_missing} missing value(s) in '{col}' with {missing} ({round(float(fill_val), 3)})")
        else:
            fill_val = work[col].mode().iloc[0] if not work[col].mode().empty else "unknown"
            work[col] = work[col].fillna(fill_val)
            log.append(f"Filled {n_missing} missing value(s) in categorical '{col}' with mode ('{fill_val}')")

    if missing == "drop":
        before = len(work)
        work = work.dropna(subset=feature_cols)
        dropped = before - len(work)
        if dropped:
            log.append(f"Dropped {dropped} row(s) with any missing feature value")

    target_missing = int(work[target_col].isna().sum())
    if target_missing:
        work = work.dropna(subset=[target_col])
        log.append(f"Dropped {target_missing} row(s) with missing target")

    # 2. Encode categorical features
    encoders = {}
    cat_feature_cols = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(work[c])]
    if encoding == "onehot" and cat_feature_cols:
        safe_cols, forced_label_cols = [], []
        for c in cat_feature_cols:
            (safe_cols if work[c].nunique() <= ONEHOT_CARDINALITY_CAP else forced_label_cols).append(c)
        if forced_label_cols:
            log.append(f"One-hot requested, but {', '.join(forced_label_cols)} have too many unique values - label-encoded those instead to avoid a feature-count explosion")
            for c in forced_label_cols:
                le = LabelEncoder()
                work[c] = le.fit_transform(work[c].astype(str))
        if safe_cols:
            before_cols = work.shape[1]
            work = pd.get_dummies(work, columns=safe_cols, prefix=safe_cols)
            feature_cols = [c for c in work.columns if c != target_col]
            log.append(f"One-hot encoded {', '.join(safe_cols)} ({work.shape[1] - before_cols} new columns)")
    else:
        for c in cat_feature_cols:
            le = LabelEncoder()
            work[c] = le.fit_transform(work[c].astype(str))
            log.append(f"Label-encoded categorical column '{c}' ({len(le.classes_)} categories)")

    # 3. Encode target if categorical (classification)
    target_encoder = None
    if not pd.api.types.is_numeric_dtype(work[target_col]):
        target_encoder = LabelEncoder()
        work[target_col] = target_encoder.fit_transform(work[target_col].astype(str))
        log.append(f"Label-encoded target column '{target_col}' -> classes {list(target_encoder.classes_)}")

    X = work[feature_cols].values.astype(float)
    y = work[target_col].values

    # 4. Scale
    scaler = None
    if scaling != "none":
        scaler_cls = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}.get(scaling, StandardScaler)
        scaler = scaler_cls()
        X = scaler.fit_transform(X)
        log.append(f"Scaled all numeric features using {scaling} scaling")
    else:
        log.append("Scaling skipped")

    # 5. Split
    stratify = y if len(np.unique(y)) > 1 and len(np.unique(y)) < len(y) * 0.5 else None
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=seed, stratify=stratify
        )
    except ValueError:
        log.append("Could not stratify the split (a class is too small) - used a plain random split instead")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=seed, stratify=None
        )
    log.append(f"Split into {len(X_train)} training rows / {len(X_test)} test rows ({int((1-test_size)*100)}/{int(test_size*100)})")

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_cols": feature_cols,
        "target_encoder_classes": list(target_encoder.classes_) if target_encoder else None,
        "log": log,
        "resolved": resolved,
    }