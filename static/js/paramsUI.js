// ===================================================================
// INSIDE THE ALGORITHM - Hyperparameter Form Builder
// -------------------------------------------------------------------
// Renders the "Training Parameters" hyperparameter controls for whichever
// algorithm is selected, and reads them back out in the exact shape
// ml/trainer.py's run_training(..., params) expects (see trainer.py's
// params.get("epochs"), params.get("learning_rate"), etc.).
// ===================================================================

const PARAM_DEFS = {
  // ---- classification ----
  logistic_regression: [
    { key: "epochs", label: "Epochs", min: 10, max: 300, step: 10, default: 60 },
    { key: "learning_rate", label: "Learning Rate", min: 0.001, max: 1, step: 0.001, default: 0.05 },
  ],
  decision_tree: [
    { key: "max_depth", label: "Max Depth", min: 1, max: 20, step: 1, default: 6 },
  ],
  knn: [
    { key: "n_neighbors", label: "K Neighbors", min: 1, max: 20, step: 1, default: 5 },
  ],
  random_forest: [
    { key: "n_estimators", label: "Number of Trees", min: 5, max: 150, step: 5, default: 40 },
  ],
  neural_net: [
    { key: "epochs", label: "Epochs", min: 10, max: 300, step: 10, default: 60 },
    { key: "learning_rate", label: "Learning Rate", min: 0.001, max: 1, step: 0.001, default: 0.05 },
    { key: "hidden_layer_1", label: "Hidden Layer 1 Size", min: 2, max: 64, step: 2, default: 8 },
    { key: "hidden_layer_2", label: "Hidden Layer 2 Size (0 = single layer)", min: 0, max: 64, step: 2, default: 8 },
  ],

  // ---- regression ----
  linear_regression: [
    { key: "epochs", label: "Epochs", min: 10, max: 300, step: 10, default: 60 },
    { key: "learning_rate", label: "Learning Rate", min: 0.0001, max: 1, step: 0.0001, default: 0.01 },
  ],
  polynomial_regression: [
    { key: "epochs", label: "Epochs", min: 10, max: 300, step: 10, default: 60 },
    { key: "learning_rate", label: "Learning Rate", min: 0.0001, max: 1, step: 0.0001, default: 0.01 },
  ],
  decision_tree_reg: [
    { key: "max_depth", label: "Max Depth", min: 1, max: 20, step: 1, default: 6 },
  ],
  random_forest_reg: [
    { key: "n_estimators", label: "Number of Trees", min: 5, max: 150, step: 5, default: 40 },
  ],
  neural_net_reg: [
    { key: "epochs", label: "Epochs", min: 10, max: 300, step: 10, default: 60 },
    { key: "learning_rate", label: "Learning Rate", min: 0.0001, max: 1, step: 0.0001, default: 0.01 },
    { key: "hidden_layer_1", label: "Hidden Layer 1 Size", min: 2, max: 64, step: 2, default: 16 },
    { key: "hidden_layer_2", label: "Hidden Layer 2 Size (0 = single layer)", min: 0, max: 64, step: 2, default: 16 },
  ],

  // ---- clustering ----
  kmeans: [
    { key: "n_clusters", label: "Number of Clusters (K)", min: 1, max: 10, step: 1, default: 3 },
    { key: "iterations", label: "Max Iterations", min: 1, max: 50, step: 1, default: 15 },
  ],
  dbscan: [
    { key: "min_samples", label: "Min Samples", min: 2, max: 20, step: 1, default: 5 },
    { key: "eps", label: "Epsilon (blank = auto-estimate)", optionalNumber: true, default: null },
  ],
};

export const ALGORITHM_LABELS = {
  logistic_regression: "Logistic Regression",
  decision_tree: "Decision Tree",
  knn: "k-Nearest Neighbours",
  random_forest: "Random Forest",
  neural_net: "Small Neural Network (MLP)",
  linear_regression: "Linear Regression",
  polynomial_regression: "Polynomial Regression",
  decision_tree_reg: "Decision Tree Regressor",
  random_forest_reg: "Random Forest Regressor",
  neural_net_reg: "Small Neural Network (MLP Regressor)",
  kmeans: "K-Means",
  dbscan: "DBSCAN",
};

export function algorithmLabel(key) {
  return ALGORITHM_LABELS[key] || key;
}

export function renderAlgorithmParamsUI(container, algorithmKey) {
  if (!container) return;
  const defs = PARAM_DEFS[algorithmKey] || [];

  const rows = defs
    .map((def) => {
      if (def.optionalNumber) {
        return `
          <div>
            <label class="block text-slate-300 font-mono mb-1 font-semibold text-[11px]">${def.label}</label>
            <input type="number" step="0.01" id="param_${def.key}" placeholder="auto"
              class="w-full bg-slate-800 border border-slate-700 rounded-xl px-2.5 py-1.5 text-slate-200 font-mono text-xs focus:ring-2 focus:ring-cyan-500 focus:outline-none" />
          </div>`;
      }
      return `
        <div>
          <div class="flex justify-between text-slate-300 font-mono mb-1 text-[11px]">
            <span>${def.label}</span>
            <span id="paramVal_${def.key}" class="text-cyan-400 font-bold">${def.default}</span>
          </div>
          <input type="range" id="param_${def.key}" min="${def.min}" max="${def.max}" step="${def.step}" value="${def.default}"
            class="w-full accent-cyan-400 cursor-pointer" />
        </div>`;
    })
    .join("");

  container.innerHTML = `
    <div class="text-xs font-bold text-cyan-400 uppercase tracking-wider mb-2">
      ${algorithmLabel(algorithmKey)} Hyperparameters
    </div>
    ${rows || '<p class="text-[11px] text-slate-500">This algorithm has no tunable hyperparameters here.</p>'}
  `;

  container.querySelectorAll('input[type="range"]').forEach((input) => {
    const valSpan = container.querySelector(`#paramVal_${input.id.replace("param_", "")}`);
    input.addEventListener("input", () => {
      if (valSpan) valSpan.textContent = input.value;
    });
  });
}

/** Reads the current form values back into the {epochs, learning_rate, ...}
 * shape ml/trainer.py expects, folding the two hidden-layer sliders into a
 * single hidden_layers array. */
export function getAlgorithmParamsFromUI(container, algorithmKey) {
  if (!container) return {};
  const defs = PARAM_DEFS[algorithmKey] || [];
  const params = {};
  let hidden1 = null;
  let hidden2 = null;

  defs.forEach((def) => {
    const el = container.querySelector(`#param_${def.key}`);
    if (!el) return;

    if (def.key === "hidden_layer_1") {
      hidden1 = parseInt(el.value, 10);
      return;
    }
    if (def.key === "hidden_layer_2") {
      hidden2 = parseInt(el.value, 10);
      return;
    }
    if (def.optionalNumber) {
      if (el.value !== "") params[def.key] = parseFloat(el.value);
      return;
    }
    const num = parseFloat(el.value);
    params[def.key] = Number.isNaN(num) ? el.value : num;
  });

  if (hidden1 !== null) {
    params.hidden_layers = hidden2 ? [hidden1, hidden2] : [hidden1];
  }

  return params;
}
