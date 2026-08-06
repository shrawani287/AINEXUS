"""
Problem Type Detection Engine.
Looks at the target column and decides: classification, regression, or clustering.
"""
import pandas as pd


def detect_problem_type(df: pd.DataFrame, target_col: str = None) -> dict:
    if target_col is None or target_col not in df.columns:
        return {
            "problem_type": "clustering",
            "reason": "No target column selected - treating as unsupervised clustering.",
        }

    y = df[target_col].dropna()
    is_numeric = pd.api.types.is_numeric_dtype(y)
    n_unique = y.nunique()

    if not is_numeric:
        kind = "binary_classification" if n_unique == 2 else "multiclass_classification"
        return {
            "problem_type": kind,
            "n_classes": int(n_unique),
            "reason": f"Target '{target_col}' is categorical with {n_unique} distinct values.",
        }

    # numeric target - decide classification vs regression by cardinality
    looks_continuous = n_unique > max(20, 0.2 * len(y))
    if looks_continuous:
        return {
            "problem_type": "regression",
            "reason": f"Target '{target_col}' is numeric with {n_unique} distinct values relative to {len(y)} rows - looks continuous.",
        }
    else:
        kind = "binary_classification" if n_unique == 2 else "multiclass_classification"
        return {
            "problem_type": kind,
            "n_classes": int(n_unique),
            "reason": f"Target '{target_col}' is numeric but only takes {n_unique} discrete values - treating as classification labels.",
        }
