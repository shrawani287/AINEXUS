"""
Algorithm Recommendation Engine.

Deterministic, rule-based scoring - every recommendation comes with the
specific signal that drove it, so nothing is a black box. No LLM call
is used or needed here; that's a deliberate choice (see project README).
"""
import numpy as np

CLASSIFICATION_ALGORITHMS = {
    "logistic_regression": {"label": "Logistic regression", "good_for": "linearly separable data, fast + interpretable"},
    "decision_tree": {"label": "Decision tree", "good_for": "non-linear boundaries, interpretable rules"},
    "knn": {"label": "k-nearest neighbours", "good_for": "small datasets, irregular boundaries"},
    "random_forest": {"label": "Random forest", "good_for": "non-linear boundaries, resists overfitting better than a single tree"},
    "neural_net": {"label": "Small neural network (MLP)", "good_for": "complex non-linear boundaries, needs more data"},
}

REGRESSION_ALGORITHMS = {
    "linear_regression": {"label": "Linear regression", "good_for": "roughly linear relationships, fast + interpretable"},
    "polynomial_regression": {"label": "Polynomial regression", "good_for": "curved, non-linear relationships in a single feature"},
    "decision_tree_reg": {"label": "Decision tree regressor", "good_for": "non-linear curves, interpretable splits"},
    "random_forest_reg": {"label": "Random forest regressor", "good_for": "non-linear surfaces, resists overfitting better than a single tree"},
    "neural_net_reg": {"label": "Small neural network (MLP regressor)", "good_for": "complex curves, flexible fit (watch for overfitting)"},
}

CLUSTERING_ALGORITHMS = {
    "kmeans": {"label": "K-Means", "good_for": "roughly round, evenly-sized groups when you're willing to choose k"},
    "dbscan": {"label": "DBSCAN", "good_for": "irregular-shaped clusters and noisy data - decides the number of clusters itself"},
}


def recommend_classification(profile: dict, n_samples: int) -> list:
    separability = profile.get("separability", {})
    is_separable = separability.get("likely_linearly_separable", False)
    probe_acc = separability.get("linear_probe_accuracy")
    balance = profile.get("class_balance", {})
    is_balanced = balance.get("is_balanced", True)

    scored = []

    score = 0.9 if is_separable else 0.35
    reason = (
        f"Linear probe reached {probe_acc*100:.0f}% accuracy - data looks close to linearly separable."
        if is_separable else
        f"Linear probe only reached {probe_acc*100:.0f}% accuracy - data isn't linearly separable, so a straight-line boundary will underfit."
        if probe_acc is not None else
        "No separability signal available; defaulting to a moderate score."
    )
    scored.append({"algorithm": "logistic_regression", **CLASSIFICATION_ALGORITHMS["logistic_regression"], "score": score, "reason": reason})

    score = 0.8 if not is_separable else 0.55
    reason = "Non-linear boundary detected - a single tree splits space with axis-aligned cuts, handling this reasonably, though it can overfit." if not is_separable else "Data looks fairly separable already, so a tree is a solid but not essential choice."
    scored.append({"algorithm": "decision_tree", **CLASSIFICATION_ALGORITHMS["decision_tree"], "score": score, "reason": reason})

    score = 0.75 if n_samples < 1000 else 0.4
    reason = f"With {n_samples} samples, distance-based lookup stays fast and can trace irregular boundaries." if n_samples < 1000 else f"With {n_samples} samples, kNN prediction gets slower and noisier - still usable but not ideal."
    scored.append({"algorithm": "knn", **CLASSIFICATION_ALGORITHMS["knn"], "score": score, "reason": reason})

    score = 0.9 if not is_separable and n_samples > 50 else 0.6
    reason = ("Non-linear boundary detected - an ensemble of trees handles this well and, unlike a single tree, averages away most of the overfitting risk."
               if not is_separable and n_samples > 50 else
               "Data looks fairly separable or the sample is small - an ensemble is solid but more power than strictly needed.")
    scored.append({"algorithm": "random_forest", **CLASSIFICATION_ALGORITHMS["random_forest"], "score": score, "reason": reason})

    score = 0.8 if not is_separable and n_samples > 100 else 0.5
    reason = "Non-linear structure plus enough samples to train a small net without immediately overfitting." if not is_separable and n_samples > 100 else "Either the boundary looks simple already or there isn't much data - a neural net is more power than needed."
    scored.append({"algorithm": "neural_net", **CLASSIFICATION_ALGORITHMS["neural_net"], "score": score, "reason": reason})

    if not is_balanced:
        for item in scored:
            item["reason"] += " Note: classes are imbalanced - check precision/recall per class, not just accuracy."

    return sorted(scored, key=lambda x: x["score"], reverse=True)


def recommend_regression(profile: dict, n_samples: int) -> list:
    curvature = profile.get("curvature", {})
    looks_nonlinear = curvature.get("looks_nonlinear", False)
    r2_linear = curvature.get("r2_linear")
    r2_poly = curvature.get("r2_polynomial")

    scored = []

    if r2_linear is not None:
        score = 0.5 if looks_nonlinear else 0.85
        reason = (
            f"A plain linear fit already reaches R\u00b2={r2_linear} - a good, simple baseline."
            if not looks_nonlinear else
            f"A linear fit only reaches R\u00b2={r2_linear} while a degree-2 fit reaches R\u00b2={r2_poly} - the relationship is curved, not straight."
        )
    else:
        score, reason = 0.7, "Good default baseline - start here and check the residuals before reaching for something more complex."
    scored.append({"algorithm": "linear_regression", **REGRESSION_ALGORITHMS["linear_regression"], "score": score, "reason": reason})

    if r2_poly is not None:
        score = 0.9 if looks_nonlinear else 0.45
        reason = (
            f"Degree-2 terms lift R\u00b2 from {r2_linear} to {r2_poly} - a real curve, not sampling noise."
            if looks_nonlinear else
            f"Degree-2 terms barely help (R\u00b2 {r2_linear} \u2192 {r2_poly}) - the extra complexity isn't buying you anything here."
        )
    else:
        score, reason = 0.55, "Captures curved relationships in a single feature; probe skipped (too many features to test cheaply)."
    scored.append({"algorithm": "polynomial_regression", **REGRESSION_ALGORITHMS["polynomial_regression"], "score": score, "reason": reason})

    score = 0.75
    reason = "Captures non-linear curves and interactions without needing feature engineering."
    scored.append({"algorithm": "decision_tree_reg", **REGRESSION_ALGORITHMS["decision_tree_reg"], "score": score, "reason": reason})

    score = 0.8 if looks_nonlinear else 0.6
    reason = ("An ensemble of trees handles this non-linear surface well and generalizes better than any single tree."
               if looks_nonlinear else
               "Solid general-purpose choice even though the relationship looks fairly linear - more robust than a single tree.")
    scored.append({"algorithm": "random_forest_reg", **REGRESSION_ALGORITHMS["random_forest_reg"], "score": score, "reason": reason})

    score = 0.65 if n_samples > 80 else 0.4
    reason = (
        f"With {n_samples} samples there's enough signal to fit a flexible curve - great for demonstrating overfitting by cranking up model complexity."
        if n_samples > 80 else
        f"Only {n_samples} samples - a flexible model will likely overfit quickly (which is itself a good teaching moment)."
    )
    scored.append({"algorithm": "neural_net_reg", **REGRESSION_ALGORITHMS["neural_net_reg"], "score": score, "reason": reason})

    return sorted(scored, key=lambda x: x["score"], reverse=True)


def _quick_clustering_probe(X: np.ndarray) -> dict:
    """A real (cheap) probe, not a coin flip: fit both algorithms on a
    (possibly subsampled) view of the data and compare how cleanly each
    separates it, using silhouette score and DBSCAN's own noise fraction
    as the concrete signals behind the recommendation."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans, DBSCAN
    from sklearn.neighbors import NearestNeighbors
    from sklearn.metrics import silhouette_score

    out = {"checked": False}
    if X.shape[0] < 20:
        return out

    Xs = StandardScaler().fit_transform(X)
    try:
        k = min(4, max(2, X.shape[0] // 20))
        km = KMeans(n_clusters=k, n_init=5, random_state=42).fit(Xs)
        if len(set(km.labels_)) > 1:
            out["kmeans_silhouette"] = round(float(silhouette_score(Xs, km.labels_)), 3)
    except Exception:
        pass

    try:
        k_neighbors = 5
        nn = NearestNeighbors(n_neighbors=k_neighbors).fit(Xs)
        dists, _ = nn.kneighbors(Xs)
        eps = float(np.median(dists[:, -1])) or 0.5
        db = DBSCAN(eps=eps, min_samples=k_neighbors).fit(Xs)
        labels = db.labels_
        noise_frac = float(np.mean(labels == -1))
        n_found = len(set(labels)) - (1 if -1 in labels else 0)
        out["dbscan_noise_frac"] = round(noise_frac, 3)
        out["dbscan_n_clusters_found"] = n_found
        mask = labels != -1
        if n_found > 1 and mask.sum() > 1 and len(set(labels[mask])) > 1:
            out["dbscan_silhouette"] = round(float(silhouette_score(Xs[mask], labels[mask])), 3)
    except Exception:
        pass

    out["checked"] = "kmeans_silhouette" in out or "dbscan_silhouette" in out
    return out


def recommend_clustering(X: np.ndarray = None) -> list:
    probe = _quick_clustering_probe(X) if X is not None else {"checked": False}

    km_sil = probe.get("kmeans_silhouette")
    db_sil = probe.get("dbscan_silhouette")
    noise_frac = probe.get("dbscan_noise_frac")

    if probe.get("checked"):
        km_score = 0.85 if (km_sil or 0) >= (db_sil or 0) else 0.55
        km_reason = f"K-Means silhouette score {km_sil} on a quick probe - clusters look reasonably round and even-sized." if km_sil is not None else "Silhouette probe inconclusive for K-Means on this data."

        if db_sil is not None and (db_sil >= (km_sil or 0)):
            db_score = 0.85
            db_reason = f"DBSCAN silhouette score {db_sil} - as good or better than K-Means, and it found the cluster count itself (noise: {noise_frac*100:.0f}% of points)."
        elif noise_frac is not None and noise_frac > 0.3:
            db_score = 0.7
            db_reason = f"DBSCAN flagged {noise_frac*100:.0f}% of points as noise/outliers - worth a look even though K-Means scored higher on the core groups."
        else:
            db_score = 0.5
            db_reason = "Probe suggests the data is fairly well-behaved for K-Means; DBSCAN is still a fine alternative if you expect outliers."
    else:
        km_score, km_reason = 0.75, "Good default when groups are expected to be roughly round and evenly sized and you're willing to pick k."
        db_score, db_reason = 0.65, "Good alternative if clusters may be irregular-shaped or contain noise - decides the cluster count itself instead of asking for k."

    scored = [
        {"algorithm": "kmeans", **CLUSTERING_ALGORITHMS["kmeans"], "score": km_score, "reason": km_reason},
        {"algorithm": "dbscan", **CLUSTERING_ALGORITHMS["dbscan"], "score": db_score, "reason": db_reason},
    ]
    return sorted(scored, key=lambda x: x["score"], reverse=True)


def recommend(problem_type: str, profile: dict, n_samples: int, X: np.ndarray = None) -> list:
    if problem_type == "regression":
        return recommend_regression(profile, n_samples)
    if problem_type in ("binary_classification", "multiclass_classification"):
        return recommend_classification(profile, n_samples)
    if problem_type == "clustering":
        return recommend_clustering(X)
    return []