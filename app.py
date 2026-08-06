"""
Inside the Algorithm - Flask backend.

Endpoints handle dataset upload/generation, profiling, and preprocessing.
Training itself is driven over Socket.IO so the browser gets a live
epoch-by-epoch stream instead of waiting for one big HTTP response.
"""
import os
import io
import math
import uuid
import threading

import pandas as pd
import numpy as np
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_socketio import SocketIO

from ml import data_generator, profiler, preprocessor, problem_detector, recommender, trainer, tutor

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-secret-change-me")
app.config["MAX_CONTENT_LENGTH"] = 300 * 1024 * 1024  # 300MB - lakhs-of-rows CSVs are real numbers, not huge byte counts
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading", max_http_buffer_size=50 * 1024 * 1024)

# Re-sending every row on every animation frame doesn't scale past a few
# thousand points - training always uses the full dataset; only the
# repeated scatter-plot payload sent to the browser is capped.
DISPLAY_POINT_CAP = 3000

# In-memory store - fine for a single-user hackathon demo.
# Each entry: {df, target_col, split, problem_type, stop_event, last_run, is_training}
DATASETS = {}


def _dataset_or_404(dataset_id):
    if dataset_id not in DATASETS:
        return None
    return DATASETS[dataset_id]


def _sanitize(obj):
    """Recursively replace NaN/Infinity with None - Python's json module happily
    emits the literal tokens NaN/Infinity, but that isn't valid JSON and the
    browser's JSON.parse will throw on it (e.g. a constant-value column
    makes pandas .corr() produce NaN, or an uploaded CSV has missing cells)."""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    return obj


def _safe_json_body():
    """request.get_json(force=True) raises on malformed JSON - wrap it so
    routes can return a clean 400 instead of a raw 500 stack trace."""
    try:
        return request.get_json(force=True) or {}, None
    except Exception:
        return None, ("Request body must be valid JSON", 400)


def _problem_type_for_task(task, df, target_col):
    """When the task was explicitly chosen (generated datasets), we don't need
    to guess the problem type from the data - the task tells us directly.
    'neural-network' datasets are still classification-shaped underneath."""
    if task == "clustering":
        return "clustering"
    if task == "regression":
        return "regression"
    n_classes = int(df[target_col].nunique())
    return "binary_classification" if n_classes <= 2 else "multiclass_classification"


# ---------- pages ----------
#
# The whole app is a single page (templates/index.html) that swaps between
# Home / Dataset / Training views client-side (see static/js/app.js) - the
# routes below just make sure a direct link or a page refresh on any of
# those "virtual" URLs still lands on that same page instead of a 404.

@app.route("/")
@app.route("/index.html")
@app.route("/dataset")
@app.route("/dataset.html")
@app.route("/training")
@app.route("/training.html")
def index():
    return render_template("index.html")


# templates/index.html links its assets as /css/... and /js/... (not
# /static/css/...), so mirror those paths straight to the static folder.
@app.route("/css/<path:filename>")
def serve_css(filename):
    return send_from_directory(os.path.join(app.static_folder, "css"), filename)


@app.route("/js/<path:filename>")
def serve_js(filename):
    return send_from_directory(os.path.join(app.static_folder, "js"), filename)


@app.route("/api/tasks", methods=["GET"])
def list_tasks():
    """The exact task -> variant structure the frontend's dropdowns are built from."""
    return jsonify(data_generator.list_tasks())


# ---------- dataset generation / upload ----------

@app.route("/api/dataset/generate", methods=["POST"])
def generate_dataset():
    body, err = _safe_json_body()
    if err:
        return jsonify({"error": err[0]}), err[1]

    task = body.get("task", "classification")
    variant = str(body.get("variant", body.get("value", "2")))
    try:
        n_samples = int(body.get("n_samples", 300))
        noise = float(body.get("noise", 0.2))
        seed = int(body.get("seed", 42))
    except (TypeError, ValueError):
        return jsonify({"error": "n_samples, noise, and seed must be numbers"}), 400

    # Clamp to sane ranges so a bad request can't hang the server or crash sklearn.
    # Synthetic generation is cheap, so we allow genuinely large ("lakhs of rows")
    # synthetic datasets too, to exercise the same at-scale path as big uploads.
    n_samples = max(20, min(n_samples, 200_000))
    noise = max(0.0, min(noise, 5.0))

    try:
        df = data_generator.generate(task, variant, n_samples=n_samples, noise=noise, seed=seed)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    dataset_id = str(uuid.uuid4())
    problem_type = _problem_type_for_task(task, df, "target")
    DATASETS[dataset_id] = {
        "df": df, "target_col": "target", "split": None, "problem_type": problem_type,
        "task": task, "stop_event": threading.Event(), "last_run": None, "is_training": False,
    }

    return jsonify(_sanitize({
        "dataset_id": dataset_id,
        "n_rows": len(df),
        "columns": list(df.columns),
        "preview": df.head(10).to_dict(orient="records"),
        "task": task,
        "problem_type": problem_type,
    }))


@app.route("/api/dataset/upload", methods=["POST"])
def upload_dataset():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["file"]
    if not file.filename or not file.filename.lower().endswith(".csv"):
        return jsonify({"error": "Please upload a .csv file"}), 400
    try:
        df = pd.read_csv(io.BytesIO(file.read()), low_memory=False)
    except Exception as e:
        return jsonify({"error": f"Could not parse CSV: {e}"}), 400

    if len(df) == 0 or len(df.columns) < 2:
        return jsonify({"error": "Dataset needs at least 2 columns and 1 row"}), 400

    dataset_id = str(uuid.uuid4())
    DATASETS[dataset_id] = {
        "df": df, "target_col": None, "split": None, "problem_type": None,
        "task": None, "stop_event": threading.Event(), "last_run": None, "is_training": False,
    }

    return jsonify(_sanitize({
        "dataset_id": dataset_id,
        "n_rows": len(df),
        "columns": list(df.columns),
        "preview": df.head(10).to_dict(orient="records"),
    }))


# ---------- profiling ----------

@app.route("/api/dataset/<dataset_id>/profile", methods=["GET"])
def profile_dataset(dataset_id):
    entry = _dataset_or_404(dataset_id)
    if entry is None:
        return jsonify({"error": "Unknown dataset_id"}), 404

    task = entry.get("task")  # set only for generated datasets; None for uploads

    if task:
        # The task was explicitly chosen up front when the dataset was generated -
        # no need to guess problem type or target column.
        target_col = entry.get("target_col", "target")
    else:
        target_col = request.args.get("target_col") or entry.get("target_col")
        target_col = profiler.detect_target_column(entry["df"], target_col)
        entry["target_col"] = target_col

    try:
        profile = profiler.profile_dataset(entry["df"], target_col)
    except Exception as e:
        return jsonify({"error": f"Could not analyze dataset: {e}"}), 400

    if task == "clustering":
        problem_info = {"problem_type": "clustering", "reason": "Task explicitly selected as 'clustering'."}
    elif task:
        problem_info = {"problem_type": entry["problem_type"], "reason": f"Task explicitly selected as '{task}'."}
    else:
        problem_info = problem_detector.detect_problem_type(entry["df"], target_col)

    entry["problem_type"] = problem_info["problem_type"]

    try:
        if problem_info["problem_type"] == "clustering":
            feature_cols = [c for c in entry["df"].columns if c != target_col]
            numeric_cols = entry["df"][feature_cols].select_dtypes(include=["number"]).columns.tolist()
            probe_df = entry["df"] if len(entry["df"]) <= 5000 else entry["df"].sample(5000, random_state=42)
            X = probe_df[numeric_cols].fillna(probe_df[numeric_cols].median()).values if numeric_cols else None
            recs = recommender.recommend("clustering", profile, profile["n_rows"], X=X)
        elif task == "neural-network":
            # This task is specifically about watching an MLP train on a hand-picked
            # non-linear pattern - the algorithm choice itself isn't the point here,
            # so we don't offer the full classification pool, just the one algorithm.
            recs = [{
                "algorithm": "neural_net", "label": "Small neural network (MLP)",
                "good_for": "the non-linear pattern this dataset was built to showcase",
                "score": 1.0, "reason": "This module is specifically about watching a neural network learn a non-linear boundary - that's the one algorithm on offer here.",
            }]
        else:
            recs = recommender.recommend(problem_info["problem_type"], profile, profile["n_rows"])
    except Exception as e:
        return jsonify({"error": f"Could not generate recommendations: {e}"}), 400

    return jsonify(_sanitize({"profile": profile, "problem": problem_info, "recommendations": recs, "task": task}))


# ---------- preprocessing ----------

@app.route("/api/dataset/<dataset_id>/preprocess", methods=["POST"])
def preprocess_dataset(dataset_id):
    entry = _dataset_or_404(dataset_id)
    if entry is None:
        return jsonify({"error": "Unknown dataset_id"}), 404

    body, err = _safe_json_body()
    if err:
        return jsonify({"error": err[0]}), err[1]

    mode = body.get("mode", "manual")
    if mode not in ("manual", "auto"):
        return jsonify({"error": "mode must be 'manual' or 'auto'"}), 400

    target_col = body.get("target_col") or entry.get("target_col")
    target_col = profiler.detect_target_column(entry["df"], target_col)

    scaling = body.get("scaling", "standard")
    missing = body.get("missing", "median")
    encoding = body.get("encoding", "label")
    try:
        test_size = float(body.get("test_size", 0.2))
    except (TypeError, ValueError):
        return jsonify({"error": "test_size must be a number"}), 400
    if mode == "manual" and not (0.05 <= test_size <= 0.9):
        return jsonify({"error": "test_size must be between 0.05 and 0.9"}), 400
    if scaling not in ("standard", "minmax", "robust", "none"):
        return jsonify({"error": "scaling must be one of: standard, minmax, robust, none"}), 400
    if missing not in ("mean", "median", "mode", "drop"):
        return jsonify({"error": "missing must be one of: mean, median, mode, drop"}), 400
    if encoding not in ("label", "onehot"):
        return jsonify({"error": "encoding must be one of: label, onehot"}), 400

    try:
        split = preprocessor.preprocess(
            entry["df"], target_col, mode=mode,
            scaling=scaling, missing=missing, encoding=encoding, test_size=test_size,
        )
    except Exception as e:
        return jsonify({"error": f"Preprocessing failed: {e}"}), 400

    entry["split"] = split
    entry["target_col"] = target_col

    plot_points = None
    X_train, y_train = split["X_train"], split["y_train"]
    display_idx = (np.random.default_rng(0).choice(len(X_train), DISPLAY_POINT_CAP, replace=False)
                   if len(X_train) > DISPLAY_POINT_CAP else np.arange(len(X_train)))
    if X_train.shape[1] == 2:
        plot_points = {"kind": "2d", "x": X_train[display_idx, 0].tolist(), "y": X_train[display_idx, 1].tolist(), "labels": y_train[display_idx].tolist()}
    elif X_train.shape[1] == 1:
        plot_points = {"kind": "1d", "x": X_train[display_idx, 0].tolist(), "y": y_train[display_idx].tolist()}

    return jsonify(_sanitize({
        "log": split["log"],
        "n_train": len(split["X_train"]),
        "n_test": len(split["X_test"]),
        "feature_cols": split["feature_cols"],
        "plot_points": plot_points,
        "resolved": split["resolved"],
        "displayed_points": int(len(display_idx)),
    }))


# ---------- AI tutor ----------

@app.route("/api/tutor/explain", methods=["POST"])
def tutor_explain():
    body, err = _safe_json_body()
    if err:
        return jsonify({"error": err[0]}), err[1]
    dataset_id = body.get("dataset_id")
    question = (body.get("question") or "What happened in this run?")[:500]

    entry = _dataset_or_404(dataset_id)
    if entry is None or not entry.get("last_run"):
        return jsonify({"answer": "No completed training run yet for this dataset - train a model first, then ask me about it."})

    answer = tutor.explain_run(entry["last_run"], question)
    return jsonify({"answer": answer})


# ---------- training over Socket.IO ----------

VALID_ALGORITHMS = {
    "binary_classification": {"logistic_regression", "decision_tree", "knn", "random_forest", "neural_net"},
    "multiclass_classification": {"logistic_regression", "decision_tree", "knn", "random_forest", "neural_net"},
    "regression": {"linear_regression", "polynomial_regression", "decision_tree_reg", "random_forest_reg", "neural_net_reg"},
    "clustering": {"kmeans", "dbscan"},
}


@socketio.on("start_training")
def handle_start_training(data):
    data = data or {}
    dataset_id = data.get("dataset_id")
    algorithm = data.get("algorithm")
    params = data.get("params", {}) or {}

    entry = _dataset_or_404(dataset_id)
    if entry is None:
        socketio.emit("training_error", {"error": "Unknown dataset_id"})
        return
    if entry.get("split") is None:
        socketio.emit("training_error", {"dataset_id": dataset_id, "error": "Dataset hasn't been preprocessed yet"})
        return
    if entry.get("is_training"):
        socketio.emit("training_error", {"dataset_id": dataset_id, "error": "A training run is already in progress for this dataset"})
        return

    problem_type = entry["problem_type"]
    if entry.get("task") == "neural-network" and algorithm != "neural_net":
        socketio.emit("training_error", {"dataset_id": dataset_id, "error": "This dataset is a neural-network task - only the 'neural_net' algorithm applies"})
        return
    if algorithm not in VALID_ALGORITHMS.get(problem_type, set()):
        socketio.emit("training_error", {"dataset_id": dataset_id, "error": f"'{algorithm}' isn't a valid algorithm for {problem_type}"})
        return

    entry["stop_event"].clear()
    entry["is_training"] = True

    def emit_fn(event, payload):
        socketio.emit(event, {"dataset_id": dataset_id, **payload})
        socketio.sleep(0)  # yield so the message actually flushes to the client

    def should_stop():
        return entry["stop_event"].is_set()

    def run():
        try:
            result = trainer.run_training(problem_type, algorithm, entry["split"], params, emit_fn, should_stop)
            result["algorithm"] = algorithm
            result["problem_type"] = problem_type
            entry["last_run"] = result
            socketio.emit("training_complete", {"dataset_id": dataset_id, "final_metrics": result["final_metrics"]})
        except Exception as e:
            socketio.emit("training_error", {"dataset_id": dataset_id, "error": str(e)})
        finally:
            entry["is_training"] = False

    socketio.start_background_task(run)


@socketio.on("stop_training")
def handle_stop_training(data):
    dataset_id = (data or {}).get("dataset_id")
    entry = _dataset_or_404(dataset_id)
    if entry is not None:
        entry["stop_event"].set()


if __name__ == "__main__":
    socketio.run(
        app,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=os.environ.get("FLASK_DEBUG", "0") == "1",
        allow_unsafe_werkzeug=True,
    )