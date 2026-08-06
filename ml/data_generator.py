import numpy as np
import pandas as pd


def _rng(seed):
    return np.random.default_rng(seed)

# classification

def make_moons_pattern(n_samples=300, noise=0.2, seed=42):
    from sklearn.datasets import make_moons
    return make_moons(n_samples=n_samples, noise=noise, random_state=seed)


def make_classification_pattern(n_features, n_samples=300, noise=0.2, seed=42,
                                 n_classes=2, n_clusters_per_class=1):
    
    from sklearn.datasets import make_classification
    flip_y = float(np.clip(noise * 0.15, 0.0, 0.25))
    class_sep = float(np.clip(1.8 - noise, 0.4, 1.8))
    X, y = make_classification(
        n_samples=n_samples, n_features=n_features, n_informative=n_features,
        n_redundant=0, n_repeated=0, n_classes=n_classes,
        n_clusters_per_class=n_clusters_per_class, class_sep=class_sep,
        flip_y=flip_y, random_state=seed,
    )
    return X, y

# regression

def make_linear_1f(n_samples=150, noise=3.0, seed=42):
    r = _rng(seed)
    x = r.uniform(-5, 5, n_samples)
    slope, intercept = 3.2, 1.5
    y = slope * x + intercept + r.normal(0, noise, n_samples)
    return x.reshape(-1, 1), y


def make_polynomial_1f(n_samples=150, noise=3.0, seed=42):
    r = _rng(seed)
    x = np.sort(r.uniform(-4, 4, n_samples))
    y_true = 0.4 * x ** 3 - 2.0 * x ** 2 + x
    y = y_true + r.normal(0, noise, n_samples)
    return x.reshape(-1, 1), y


def make_surface_3f(n_samples=200, noise=3.0, seed=42):
    r = _rng(seed)
    X = r.uniform(-3, 3, size=(n_samples, 3))
    y = (2.0 * X[:, 0] + 1.4 * X[:, 1] ** 2 - 1.1 * X[:, 0] * X[:, 2]
         + r.normal(0, noise, n_samples))
    return X, y

# clustering (unsupervised - the 'target' is a ground-truth label kept only

def make_clusters_nd(n_features, n_samples=300, noise=1.0, seed=42, centers=4):
    from sklearn.datasets import make_blobs
    return make_blobs(n_samples=n_samples, centers=centers, n_features=n_features,
                       cluster_std=noise, random_state=seed)

# neural network (classification-shaped, non-linear patterns)

def make_spirals(n_samples=300, noise=0.2, seed=42):

    r = _rng(seed)
    n = n_samples // 2
    theta = np.sqrt(r.random(n)) * 3 * np.pi

    def spiral(delta_theta):
        x = (theta + delta_theta) * np.cos(theta) * 0.5
        y = (theta + delta_theta) * np.sin(theta) * 0.5
        x += r.normal(0, noise, n)
        y += r.normal(0, noise, n)
        return x, y

    x1, y1 = spiral(0)
    x2, y2 = spiral(np.pi)
    X = np.vstack([np.column_stack([x1, y1]), np.column_stack([x2, y2])])
    y = np.array([0] * n + [1] * n)
    return X, y


def make_xor_nd(n_features, n_samples=300, noise=0.3, seed=42):
    
    r = _rng(seed)
    n_pairs = max(1, n_features // 2)
    bits = r.integers(0, 2, size=(n_samples, n_pairs))
    feats = []
    for p in range(n_pairs):
        sign = np.where(bits[:, p] == 0, -1.0, 1.0)
        feats.append(r.normal(sign, noise, n_samples))
        feats.append(r.normal(sign, noise, n_samples))
    X = np.column_stack(feats)[:, :n_features]
    label = np.bitwise_xor.reduce(bits, axis=1)
    return X, label

# registry: (task, variant value) -> {label, n_features, generator}

def _gen_classification(variant, n_samples, noise, seed):
    if variant == "2":
        return make_moons_pattern(n_samples, noise, seed)
    if variant == "3":
        return make_classification_pattern(3, n_samples, noise, seed, n_classes=2, n_clusters_per_class=1)
    if variant == "4":
        return make_classification_pattern(4, n_samples, noise, seed, n_classes=3, n_clusters_per_class=2)
    raise ValueError(f"Unknown classification variant '{variant}'")


def _gen_regression(variant, n_samples, noise, seed):
    if variant == "1":
        return make_linear_1f(n_samples, noise, seed)
    if variant == "2":
        return make_polynomial_1f(n_samples, noise, seed)
    if variant == "3":
        return make_surface_3f(n_samples, noise, seed)
    raise ValueError(f"Unknown regression variant '{variant}'")


def _gen_clustering(variant, n_samples, noise, seed):
    if variant == "3":
        return make_clusters_nd(3, n_samples, noise, seed)
    if variant == "4":
        return make_clusters_nd(4, n_samples, noise, seed)
    raise ValueError(f"Unknown clustering variant '{variant}'")


def _gen_neural_network(variant, n_samples, noise, seed):
    if variant == "2":
        return make_spirals(n_samples, noise, seed)
    if variant == "4":
        return make_xor_nd(4, n_samples, noise, seed)
    if variant == "8":
        return make_xor_nd(8, n_samples, noise, seed)
    raise ValueError(f"Unknown neural-network variant '{variant}'")


TASK_DATASETS = {
    "classification": {
        "2": "2 Features (Moons Pattern)",
        "3": "3 Features (3D Space Pattern)",
        "4": "4 Features (Multi-Cluster Pattern)",
    },
    "regression": {
        "1": "1 Feature (Linear Slope)",
        "2": "1 Feature (Polynomial Non-Linear Curve)",
        "3": "3 Features (Multivariate Surface)",
    },
    "clustering": {
        "3": "3 Features (3D Clusters)",
        "4": "4 Features (4D Clusters)",
    },
    "neural-network": {
        "2": "2 Features (Interleaved Spirals)",
        "4": "4 Features (XOR Non-Linear Manifold)",
        "8": "8 Features (Deep Multi-Dimensional Mesh)",
    },
}

_TASK_GENERATORS = {
    "classification": _gen_classification,
    "regression": _gen_regression,
    "clustering": _gen_clustering,
    "neural-network": _gen_neural_network,
}


def list_tasks():
    
    return {
        task: [{"value": v, "label": label} for v, label in variants.items()]
        for task, variants in TASK_DATASETS.items()
    }

def generate(task, variant, n_samples=300, noise=0.2, seed=42):
    
    if task not in _TASK_GENERATORS:
        raise ValueError(f"Unknown task '{task}'. Options: {list(_TASK_GENERATORS)}")
    if variant not in TASK_DATASETS[task]:
        raise ValueError(f"Unknown variant '{variant}' for task '{task}'. Options: {list(TASK_DATASETS[task])}")

    X, y = _TASK_GENERATORS[task](variant, n_samples, noise, seed)
    n_features = X.shape[1]
    cols = [f"feature_{i + 1}" for i in range(n_features)]
    df = pd.DataFrame(X, columns=cols)
    df["target"] = y
    return df