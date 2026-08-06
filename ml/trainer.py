"""
Training engine. Runs *real* scikit-learn training, streamed to the browser
via `emit_fn(event, payload)` after every visible step.

How "watch every sample train" actually works at scale
--------------------------------------------------------
For datasets in the low hundreds of rows (every synthetic dataset this
platform generates), samples are genuinely fed one at a time. But a browser
cannot render, and a person cannot watch, 100,000 individual animation
frames - and a socket flooded with that many events would just fall over.

So every training loop below computes a STRIDE = how many samples get
absorbed per visible step, sized so the total number of frames stays in a
fixed, watchable range regardless of dataset size:

    stride = max(1, n_samples // TARGET_FRAMES)

Small dataset (n <= TARGET_FRAMES): stride = 1 -> literally one sample per
frame. Large upload (n in the lakhs): stride grows proportionally, so you
still watch ~150-300 frames of the model absorbing the data in even chunks,
rather than either freezing the browser or waiting through 100,000 events.
The model is always trained on every row either way - only the *visual
granularity* adapts.

Algorithms are grouped by how they actually learn, and the visualization
matches that instead of forcing one fake universal animation:
  - SGD-based (logistic/linear/polynomial regression, MLP): a real
    partial_fit gradient step on each batch - genuine online learning.
  - kNN: no real "training" exists - memorizing the data *is* the model, so
    growing the visible reference set batch by batch is an honest picture
    of what's happening, not a simulation of something else.
  - Decision tree: refit on the data revealed so far, batch by batch, so you
    watch the split boundary firm up as more data arrives.
  - Random forest: two phases - first the data streams in (small forest,
    refit per batch), then once all data is visible, trees are added one at
    a time via warm_start - the ensemble's real incremental structure.
  - K-Means: unchanged - genuine Lloyd's-algorithm iterations.
  - DBSCAN: a from-scratch BFS region-growing implementation (not a single
    black-box sklearn call), so the reveal is DBSCAN's actual neighborhood
    expansion, point by point, not a stand-in animation.
"""
import time
import warnings
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import SGDClassifier, SGDRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.cluster import KMeans
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import accuracy_score, log_loss, mean_squared_error, r2_score

warnings.filterwarnings("ignore", category=ConvergenceWarning)

STREAM_TARGET_FRAMES = 180   # cheap partial_fit steps - fine-grained
REFIT_TARGET_FRAMES = 30     # expensive refit-per-step algorithms - coarser


def _stride(n_samples, target_frames):
    return max(1, n_samples // target_frames)


_METRIC_SAMPLE_CAP = 3000


def _metric_view(X, y, rng, cap=_METRIC_SAMPLE_CAP):
    """A capped random view of (X, y) for computing LIVE per-step metrics.
    The model always trains on every row; only the repeated accuracy/loss
    readout during the animation is estimated from a bounded sample so a
    150,000-row dataset doesn't mean 150,000 predictions at every single one
    of ~200 emitted frames. The final metrics reported at training_complete
    are recomputed once on the full data, so the number you walk away with
    is exact - only the live numbers ticking by mid-animation are estimates."""
    n = len(X)
    if n <= cap:
        return X, y
    idx = rng.choice(n, cap, replace=False)
    return X[idx], y[idx]


def compute_boundary_grid(predict_fn, X, resolution=50):
    """Only meaningful for 2D feature space - used for the live decision-boundary plot."""
    if X.shape[1] != 2:
        return None
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, resolution),
        np.linspace(y_min, y_max, resolution),
    )
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])
    Z = predict_fn(grid_points).reshape(xx.shape)
    return {"x": xx[0].tolist(), "y": yy[:, 0].tolist(), "z": Z.tolist()}


def _current_batch_payload(X, idx):
    """The samples just fed to the model this step, for the 'currently training'
    highlight marker - capped small since it's only a visual flourish."""
    idx = idx[:200]
    payload = {"indices": idx.tolist()}
    if X.shape[1] >= 2:
        payload["x"] = X[idx, 0].tolist()
        payload["y"] = X[idx, 1].tolist()
    elif X.shape[1] == 1:
        payload["x"] = X[idx, 0].tolist()
    return payload


def _ensure_all_classes(X, y, batch_idx, classes, rng):
    """MLPClassifier.partial_fit rejects any batch after the first that doesn't
    contain every class seen so far - a real sklearn constraint, not a bug in
    our loop. Pad small/unlucky batches with one extra sample per missing
    class so training never breaks, while the *visualized* current_batch
    still reflects the original, unpadded batch."""
    present = set(np.unique(y[batch_idx]).tolist())
    missing = [c for c in classes if c not in present]
    if not missing:
        return batch_idx
    extra = []
    for c in missing:
        candidates = np.where(y == c)[0]
        if len(candidates):
            extra.append(rng.choice(candidates))
    return np.concatenate([batch_idx, np.array(extra, dtype=batch_idx.dtype)]) if extra else batch_idx


def _emit_progress(emit_fn, epoch, total_epochs, metrics, boundary=None, curve=None, current_batch=None):
    payload = {"epoch": epoch, "total_epochs": total_epochs, "metrics": metrics}
    if boundary is not None:
        payload["boundary"] = boundary
    if curve is not None:
        payload["curve"] = curve
    if current_batch is not None:
        payload["current_batch"] = current_batch
    emit_fn("training_progress", payload)


# =========================================================================
# CLASSIFICATION
# =========================================================================

def train_classifier(algorithm, split, params, emit_fn, should_stop_fn=None):
    X_train, y_train = split["X_train"], split["y_train"]
    X_test, y_test = split["X_test"], split["y_test"]
    classes = np.unique(np.concatenate([y_train, y_test]))
    epochs = max(1, min(int(params.get("epochs", 40)), 500))
    lr = max(1e-5, min(float(params.get("learning_rate", 0.05)), 5.0))
    n = len(X_train)
    rng = np.random.default_rng(42)
    history = []
    model = None

    # Fixed capped views for LIVE metric reads during the animation loop -
    # see _metric_view's docstring. Recomputed exactly once at the end.
    X_train_eval, y_train_eval = _metric_view(X_train, y_train, rng)
    X_test_eval, y_test_eval = _metric_view(X_test, y_test, rng)

    if algorithm == "logistic_regression":
        model = SGDClassifier(loss="log_loss", learning_rate="constant", eta0=lr, random_state=42)
        stride = _stride(n, STREAM_TARGET_FRAMES)
        step = 0
        for epoch in range(1, epochs + 1):
            if should_stop_fn and should_stop_fn():
                break
            perm = rng.permutation(n)
            for start in range(0, n, stride):
                if should_stop_fn and should_stop_fn():
                    break
                batch_idx = perm[start:start + stride]
                model.partial_fit(X_train[batch_idx], y_train[batch_idx], classes=classes)
                step += 1
                train_loss = log_loss(y_train_eval, model.predict_proba(X_train_eval), labels=classes)
                test_acc = accuracy_score(y_test_eval, model.predict(X_test_eval))
                train_acc = accuracy_score(y_train_eval, model.predict(X_train_eval))
                metrics = {"train_loss": round(float(train_loss), 4), "train_accuracy": round(float(train_acc), 4), "test_accuracy": round(float(test_acc), 4)}
                history.append(metrics)
                boundary = compute_boundary_grid(model.predict, X_train)
                _emit_progress(emit_fn, epoch, epochs, metrics, boundary, current_batch=_current_batch_payload(X_train, batch_idx))
                time.sleep(0.02)

    elif algorithm == "neural_net":
        hidden = tuple(params.get("hidden_layers", [8, 8]))
        model = MLPClassifier(hidden_layer_sizes=hidden, learning_rate_init=lr, max_iter=1, warm_start=True, random_state=42)
        stride = _stride(n, STREAM_TARGET_FRAMES)
        for epoch in range(1, epochs + 1):
            if should_stop_fn and should_stop_fn():
                break
            perm = rng.permutation(n)
            for start in range(0, n, stride):
                if should_stop_fn and should_stop_fn():
                    break
                batch_idx = perm[start:start + stride]
                fit_idx = _ensure_all_classes(X_train, y_train, batch_idx, classes, rng)
                model.partial_fit(X_train[fit_idx], y_train[fit_idx], classes=classes)
                train_loss = log_loss(y_train_eval, model.predict_proba(X_train_eval), labels=classes)
                test_acc = accuracy_score(y_test_eval, model.predict(X_test_eval))
                train_acc = accuracy_score(y_train_eval, model.predict(X_train_eval))
                metrics = {"train_loss": round(float(train_loss), 4), "train_accuracy": round(float(train_acc), 4), "test_accuracy": round(float(test_acc), 4)}
                history.append(metrics)
                boundary = compute_boundary_grid(model.predict, X_train)
                _emit_progress(emit_fn, epoch, epochs, metrics, boundary, current_batch=_current_batch_payload(X_train, batch_idx))
                time.sleep(0.02)

    elif algorithm == "knn":
        k_target = max(1, min(int(params.get("n_neighbors", 5)), n))
        stride = _stride(n, REFIT_TARGET_FRAMES)
        perm = rng.permutation(n)
        revealed = []
        checkpoints = list(range(stride, n + stride, stride))
        for step, upto in enumerate(checkpoints, start=1):
            if should_stop_fn and should_stop_fn():
                break
            revealed = perm[:min(upto, n)]
            k_now = min(k_target, len(revealed))
            model = KNeighborsClassifier(n_neighbors=k_now)
            model.fit(X_train[revealed], y_train[revealed])
            Xr_eval, yr_eval = _metric_view(X_train[revealed], y_train[revealed], rng)
            test_acc = accuracy_score(y_test_eval, model.predict(X_test_eval))
            train_acc = accuracy_score(yr_eval, model.predict(Xr_eval))
            metrics = {"train_accuracy": round(float(train_acc), 4), "test_accuracy": round(float(test_acc), 4), "samples_seen": int(len(revealed)), "k": k_now}
            history.append(metrics)
            boundary = compute_boundary_grid(model.predict, X_train[revealed]) if len(revealed) >= k_now else None
            new_idx = perm[max(0, upto - stride):upto]
            _emit_progress(emit_fn, step, len(checkpoints), metrics, boundary, current_batch=_current_batch_payload(X_train, new_idx))
            time.sleep(0.05)

    elif algorithm == "decision_tree":
        max_depth = max(1, min(int(params.get("max_depth", 6)), 30))
        stride = _stride(n, REFIT_TARGET_FRAMES)
        perm = rng.permutation(n)
        checkpoints = list(range(stride, n + stride, stride))
        for step, upto in enumerate(checkpoints, start=1):
            if should_stop_fn and should_stop_fn():
                break
            revealed = perm[:min(upto, n)]
            model = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
            model.fit(X_train[revealed], y_train[revealed])
            Xr_eval, yr_eval = _metric_view(X_train[revealed], y_train[revealed], rng)
            test_acc = accuracy_score(y_test_eval, model.predict(X_test_eval))
            train_acc = accuracy_score(yr_eval, model.predict(Xr_eval))
            metrics = {"train_accuracy": round(float(train_acc), 4), "test_accuracy": round(float(test_acc), 4), "samples_seen": int(len(revealed))}
            history.append(metrics)
            boundary = compute_boundary_grid(model.predict, X_train[revealed])
            new_idx = perm[max(0, upto - stride):upto]
            _emit_progress(emit_fn, step, len(checkpoints), metrics, boundary, current_batch=_current_batch_payload(X_train, new_idx))
            time.sleep(0.05)

    elif algorithm == "random_forest":
        target_trees = max(2, min(int(params.get("n_estimators", 40)), 200))
        stride = _stride(n, REFIT_TARGET_FRAMES)
        perm = rng.permutation(n)
        reveal_checkpoints = list(range(stride, n + stride, stride))
        step = 0
        # Phase 1: stream the data in with a small warm forest, so you watch it absorb rows.
        for upto in reveal_checkpoints:
            if should_stop_fn and should_stop_fn():
                break
            step += 1
            revealed = perm[:min(upto, n)]
            model = RandomForestClassifier(n_estimators=8, random_state=42, warm_start=False)
            model.fit(X_train[revealed], y_train[revealed])
            Xr_eval, yr_eval = _metric_view(X_train[revealed], y_train[revealed], rng)
            test_acc = accuracy_score(y_test_eval, model.predict(X_test_eval))
            train_acc = accuracy_score(yr_eval, model.predict(Xr_eval))
            metrics = {"train_accuracy": round(float(train_acc), 4), "test_accuracy": round(float(test_acc), 4), "samples_seen": int(len(revealed)), "n_trees": 8, "phase": "absorbing data"}
            history.append(metrics)
            boundary = compute_boundary_grid(model.predict, X_train[revealed])
            new_idx = perm[max(0, upto - stride):upto]
            _emit_progress(emit_fn, step, len(reveal_checkpoints) + target_trees, metrics, boundary, current_batch=_current_batch_payload(X_train, new_idx))
            time.sleep(0.05)
        # Phase 2: all data visible now - grow the ensemble one tree at a time.
        model = RandomForestClassifier(n_estimators=1, warm_start=True, random_state=42)
        for n_trees in range(1, target_trees + 1):
            if should_stop_fn and should_stop_fn():
                break
            step += 1
            model.n_estimators = n_trees
            model.fit(X_train, y_train)
            test_acc = accuracy_score(y_test_eval, model.predict(X_test_eval))
            train_acc = accuracy_score(y_train_eval, model.predict(X_train_eval))
            metrics = {"train_accuracy": round(float(train_acc), 4), "test_accuracy": round(float(test_acc), 4), "n_trees": n_trees, "phase": "growing the forest"}
            history.append(metrics)
            boundary = compute_boundary_grid(model.predict, X_train)
            _emit_progress(emit_fn, step, len(reveal_checkpoints) + target_trees, metrics, boundary)
            time.sleep(0.05)

    else:
        raise ValueError(f"Unknown classification algorithm: {algorithm}")

    if history and model is not None:
        try:
            exact = dict(history[-1])
            exact["test_accuracy"] = round(float(accuracy_score(y_test, model.predict(X_test))), 4)
            exact["train_accuracy"] = round(float(accuracy_score(y_train, model.predict(X_train))), 4)
            if "train_loss" in exact:
                exact["train_loss"] = round(float(log_loss(y_train, model.predict_proba(X_train), labels=classes)), 4)
            history[-1] = exact
        except Exception:
            pass  # live estimate stands if the exact recompute fails for any reason

    return {"history": history, "final_metrics": history[-1] if history else {}}


# =========================================================================
# REGRESSION
# =========================================================================

def train_regressor(algorithm, split, params, emit_fn, should_stop_fn=None):
    X_train, y_train = split["X_train"], split["y_train"]
    X_test, y_test = split["X_test"], split["y_test"]
    epochs = max(1, min(int(params.get("epochs", 40)), 500))
    lr = max(1e-6, min(float(params.get("learning_rate", 0.01)), 5.0))
    n = len(X_train)
    rng = np.random.default_rng(42)
    history = []
    model = None
    # Which (possibly-transformed) arrays the final exact recompute should use -
    # set inside whichever branch runs, since polynomial_regression predicts in
    # a transformed feature space.
    final_X_train, final_X_test = X_train, X_test

    def curve_for(predict_fn, feature_transform=None):
        if X_train.shape[1] != 1:
            return None
        x_min, x_max = X_train[:, 0].min(), X_train[:, 0].max()
        xs = np.linspace(x_min, x_max, 100).reshape(-1, 1)
        xs_t = feature_transform.transform(xs) if feature_transform is not None else xs
        return {"x": xs.ravel().tolist(), "y": predict_fn(xs_t).tolist()}

    if algorithm in ("linear_regression", "polynomial_regression"):
        poly = None
        Xt_train, Xt_test = X_train, X_test
        if algorithm == "polynomial_regression":
            degree = 2 if X_train.shape[1] <= 3 else 1  # cap blowup on wide data
            poly = PolynomialFeatures(degree=degree, include_bias=False)
            Xt_train = poly.fit_transform(X_train)
            Xt_test = poly.transform(X_test)
        final_X_train, final_X_test = Xt_train, Xt_test

        Xt_train_eval, y_train_eval = _metric_view(Xt_train, y_train, rng)
        Xt_test_eval, y_test_eval = _metric_view(Xt_test, y_test, rng)

        model = SGDRegressor(learning_rate="constant", eta0=lr, random_state=42)
        stride = _stride(n, STREAM_TARGET_FRAMES)
        for epoch in range(1, epochs + 1):
            if should_stop_fn and should_stop_fn():
                break
            perm = rng.permutation(n)
            for start in range(0, n, stride):
                if should_stop_fn and should_stop_fn():
                    break
                batch_idx = perm[start:start + stride]
                model.partial_fit(Xt_train[batch_idx], y_train[batch_idx])
                train_mse = mean_squared_error(y_train_eval, model.predict(Xt_train_eval))
                test_mse = mean_squared_error(y_test_eval, model.predict(Xt_test_eval))
                metrics = {"train_loss": round(float(train_mse), 4), "test_loss": round(float(test_mse), 4)}
                history.append(metrics)
                curve = curve_for(model.predict, poly)
                _emit_progress(emit_fn, epoch, epochs, metrics, curve=curve, current_batch=_current_batch_payload(X_train, batch_idx))
                time.sleep(0.02)

    elif algorithm == "neural_net_reg":
        hidden = tuple(params.get("hidden_layers", [16, 16]))
        model = MLPRegressor(hidden_layer_sizes=hidden, learning_rate_init=lr, max_iter=1, warm_start=True, random_state=42)
        stride = _stride(n, STREAM_TARGET_FRAMES)
        X_train_eval, y_train_eval = _metric_view(X_train, y_train, rng)
        X_test_eval, y_test_eval = _metric_view(X_test, y_test, rng)
        for epoch in range(1, epochs + 1):
            if should_stop_fn and should_stop_fn():
                break
            perm = rng.permutation(n)
            for start in range(0, n, stride):
                if should_stop_fn and should_stop_fn():
                    break
                batch_idx = perm[start:start + stride]
                model.partial_fit(X_train[batch_idx], y_train[batch_idx])
                train_mse = mean_squared_error(y_train_eval, model.predict(X_train_eval))
                test_mse = mean_squared_error(y_test_eval, model.predict(X_test_eval))
                metrics = {"train_loss": round(float(train_mse), 4), "test_loss": round(float(test_mse), 4)}
                history.append(metrics)
                curve = curve_for(model.predict)
                _emit_progress(emit_fn, epoch, epochs, metrics, curve=curve, current_batch=_current_batch_payload(X_train, batch_idx))
                time.sleep(0.02)

    elif algorithm == "decision_tree_reg":
        max_depth = max(1, min(int(params.get("max_depth", 6)), 30))
        stride = _stride(n, REFIT_TARGET_FRAMES)
        perm = rng.permutation(n)
        checkpoints = list(range(stride, n + stride, stride))
        X_test_eval, y_test_eval = _metric_view(X_test, y_test, rng)
        for step, upto in enumerate(checkpoints, start=1):
            if should_stop_fn and should_stop_fn():
                break
            revealed = perm[:min(upto, n)]
            model = DecisionTreeRegressor(max_depth=max_depth, random_state=42)
            model.fit(X_train[revealed], y_train[revealed])
            Xr_eval, yr_eval = _metric_view(X_train[revealed], y_train[revealed], rng)
            train_mse = mean_squared_error(yr_eval, model.predict(Xr_eval))
            test_mse = mean_squared_error(y_test_eval, model.predict(X_test_eval))
            metrics = {"train_loss": round(float(train_mse), 4), "test_loss": round(float(test_mse), 4), "samples_seen": int(len(revealed))}
            history.append(metrics)
            curve = curve_for(model.predict)
            new_idx = perm[max(0, upto - stride):upto]
            _emit_progress(emit_fn, step, len(checkpoints), metrics, curve=curve, current_batch=_current_batch_payload(X_train, new_idx))
            time.sleep(0.05)

    elif algorithm == "random_forest_reg":
        target_trees = max(2, min(int(params.get("n_estimators", 40)), 200))
        stride = _stride(n, REFIT_TARGET_FRAMES)
        perm = rng.permutation(n)
        reveal_checkpoints = list(range(stride, n + stride, stride))
        step = 0
        X_test_eval, y_test_eval = _metric_view(X_test, y_test, rng)
        X_train_eval, y_train_eval = _metric_view(X_train, y_train, rng)
        for upto in reveal_checkpoints:
            if should_stop_fn and should_stop_fn():
                break
            step += 1
            revealed = perm[:min(upto, n)]
            model = RandomForestRegressor(n_estimators=8, random_state=42)
            model.fit(X_train[revealed], y_train[revealed])
            Xr_eval, yr_eval = _metric_view(X_train[revealed], y_train[revealed], rng)
            train_mse = mean_squared_error(yr_eval, model.predict(Xr_eval))
            test_mse = mean_squared_error(y_test_eval, model.predict(X_test_eval))
            metrics = {"train_loss": round(float(train_mse), 4), "test_loss": round(float(test_mse), 4), "samples_seen": int(len(revealed)), "phase": "absorbing data"}
            history.append(metrics)
            curve = curve_for(model.predict)
            new_idx = perm[max(0, upto - stride):upto]
            _emit_progress(emit_fn, step, len(reveal_checkpoints) + target_trees, metrics, curve=curve, current_batch=_current_batch_payload(X_train, new_idx))
            time.sleep(0.05)
        model = RandomForestRegressor(n_estimators=1, warm_start=True, random_state=42)
        for n_trees in range(1, target_trees + 1):
            if should_stop_fn and should_stop_fn():
                break
            step += 1
            model.n_estimators = n_trees
            model.fit(X_train, y_train)
            train_mse = mean_squared_error(y_train_eval, model.predict(X_train_eval))
            test_mse = mean_squared_error(y_test_eval, model.predict(X_test_eval))
            metrics = {"train_loss": round(float(train_mse), 4), "test_loss": round(float(test_mse), 4), "n_trees": n_trees, "phase": "growing the forest"}
            history.append(metrics)
            curve = curve_for(model.predict)
            _emit_progress(emit_fn, step, len(reveal_checkpoints) + target_trees, metrics, curve=curve)
            time.sleep(0.05)

    else:
        raise ValueError(f"Unknown regression algorithm: {algorithm}")

    if history and model is not None:
        try:
            exact = dict(history[-1])
            exact["train_loss"] = round(float(mean_squared_error(y_train, model.predict(final_X_train))), 4)
            exact["test_loss"] = round(float(mean_squared_error(y_test, model.predict(final_X_test))), 4)
            history[-1] = exact
        except Exception:
            pass

    return {"history": history, "final_metrics": history[-1] if history else {}}


# =========================================================================
# CLUSTERING
# =========================================================================

_DISPLAY_POINT_CAP = 3000


def train_kmeans(split, params, emit_fn, should_stop_fn=None):
    """Lloyd's algorithm, run manually one iteration at a time for live centroid movement."""
    X = np.vstack([split["X_train"], split["X_test"]])
    k = max(1, min(int(params.get("n_clusters", 3)), len(X)))
    iterations = max(1, int(params.get("iterations", 15)))

    centroids = X[np.random.default_rng(42).choice(len(X), k, replace=False)]
    history = []
    y_col = X[:, 1] if X.shape[1] > 1 else np.zeros(len(X))

    # Clustering always runs on every point; only the repeated per-frame
    # scatter payload is capped, since re-sending 150,000 (x, y) pairs on
    # every one of ~15 iterations would be a needless multi-megabyte payload.
    display_idx = (np.random.default_rng(0).choice(len(X), _DISPLAY_POINT_CAP, replace=False)
                   if len(X) > _DISPLAY_POINT_CAP else np.arange(len(X)))

    for it in range(1, iterations + 1):
        if should_stop_fn and should_stop_fn():
            break
        model = KMeans(n_clusters=k, init=centroids, n_init=1, max_iter=1, random_state=42)
        labels = model.fit_predict(X)
        new_centroids = model.cluster_centers_
        shift = float(np.linalg.norm(new_centroids - centroids))
        centroids = new_centroids
        metrics = {"inertia": round(float(model.inertia_), 4), "centroid_shift": round(shift, 5)}
        history.append(metrics)
        centroid_y = centroids[:, 1] if centroids.shape[1] > 1 else np.zeros(len(centroids))
        emit_fn("training_progress", {
            "epoch": it, "total_epochs": iterations, "metrics": metrics,
            "clusters": {
                "labels": labels[display_idx].tolist(),
                "centroids": np.column_stack([centroids[:, 0], centroid_y]).tolist(),
                "x": X[display_idx, 0].tolist(), "y": y_col[display_idx].tolist(),
            },
        })
        time.sleep(0.1)
        if shift < 1e-4:
            break

    return {"history": history, "final_metrics": history[-1] if history else {}}


def _dbscan_manual(X, eps, min_samples):
    """A from-scratch DBSCAN so the training visualization shows the
    algorithm's real neighborhood-expansion mechanics (BFS from core points),
    not a stand-in animation of something else. Yields one event per point
    label decision: (kind, point_index, labels_snapshot)."""
    n = len(X)
    UNVISITED, NOISE = -2, -1
    labels = np.full(n, UNVISITED)
    nn = NearestNeighbors(radius=eps).fit(X)
    neighborhoods = nn.radius_neighbors(X, return_distance=False)

    cluster_id = 0
    for i in range(n):
        if labels[i] != UNVISITED:
            continue
        neighbors = neighborhoods[i]
        if len(neighbors) < min_samples:
            labels[i] = NOISE
            yield ("noise", i, labels)
            continue

        labels[i] = cluster_id
        yield ("core", i, labels)
        seed_queue = list(neighbors)
        j = 0
        while j < len(seed_queue):
            q = seed_queue[j]
            j += 1
            if labels[q] == NOISE:
                labels[q] = cluster_id
                yield ("border", q, labels)
                continue
            if labels[q] != UNVISITED:
                continue
            labels[q] = cluster_id
            yield ("expand", q, labels)
            q_neighbors = neighborhoods[q]
            if len(q_neighbors) >= min_samples:
                seed_queue.extend([qq for qq in q_neighbors if labels[qq] == UNVISITED])
        cluster_id += 1


def train_dbscan(split, params, emit_fn, should_stop_fn=None):
    X = np.vstack([split["X_train"], split["X_test"]])
    n = len(X)
    from sklearn.preprocessing import StandardScaler
    Xs = StandardScaler().fit_transform(X)

    min_samples = max(2, min(int(params.get("min_samples", 5)), n))
    eps_param = params.get("eps")
    if eps_param:
        eps = float(eps_param)
    else:
        k = min(min_samples, n - 1)
        nn = NearestNeighbors(n_neighbors=k).fit(Xs)
        dists, _ = nn.kneighbors(Xs)
        eps = float(np.median(dists[:, -1])) or 0.5

    stride = _stride(n, REFIT_TARGET_FRAMES)
    y_col = X[:, 1] if X.shape[1] > 1 else np.zeros(n)
    history = []
    step = 0
    since_last_emit = 0
    total_steps_estimate = max(1, n // stride)
    display_idx = (np.random.default_rng(0).choice(n, _DISPLAY_POINT_CAP, replace=False)
                   if n > _DISPLAY_POINT_CAP else np.arange(n))

    for kind, point_idx, labels in _dbscan_manual(Xs, eps, min_samples):
        since_last_emit += 1
        if since_last_emit < stride:
            continue
        since_last_emit = 0
        if should_stop_fn and should_stop_fn():
            break
        step += 1
        n_labeled = int(np.sum(labels != -2))
        n_clusters_found = len(set(labels.tolist()) - {-2, -1})
        noise_frac = float(np.mean(labels == -1))
        metrics = {"points_labeled": n_labeled, "clusters_found": n_clusters_found, "noise_fraction": round(noise_frac, 4)}
        history.append(metrics)
        display_labels = np.where(labels == -2, -1, labels)  # unvisited points shown as noise-colored until reached
        emit_fn("training_progress", {
            "epoch": step, "total_epochs": total_steps_estimate, "metrics": metrics,
            "clusters": {
                "labels": display_labels[display_idx].tolist(),
                "centroids": [],
                "x": X[display_idx, 0].tolist(), "y": y_col[display_idx].tolist(),
            },
        })
        time.sleep(0.03)

    return {"history": history, "final_metrics": history[-1] if history else {}}


def run_training(problem_type, algorithm, split, params, emit_fn, should_stop_fn=None):
    if problem_type == "clustering":
        if algorithm == "dbscan":
            return train_dbscan(split, params, emit_fn, should_stop_fn)
        return train_kmeans(split, params, emit_fn, should_stop_fn)
    if problem_type == "regression":
        return train_regressor(algorithm, split, params, emit_fn, should_stop_fn)
    return train_classifier(algorithm, split, params, emit_fn, should_stop_fn)