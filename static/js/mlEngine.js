// ===================================================================
// INSIDE THE ALGORITHM - Pure Client-Side ML Engine (JavaScript)
// ===================================================================

/**
 * Box-Muller transform for Gaussian random numbers
 */
function randomGaussian(mean = 0, stdev = 1) {
  const u1 = 1 - Math.random();
  const u2 = 1 - Math.random();
  const randStdNormal = Math.sqrt(-2.0 * Math.log(u1)) * Math.sin(2.0 * Math.PI * u2);
  return mean + stdev * randStdNormal;
}

/**
 * Sigmoid function
 */
function sigmoid(z) {
  return 1 / (1 + Math.exp(-Math.max(-50, Math.min(50, z))));
}

/**
 * Sigmoid derivative
 */
function sigmoidDeriv(a) {
  return a * (1 - a);
}

// -------------------------------------------------------------------
// Dataset Generation Algorithms
// -------------------------------------------------------------------

export function generateMoons(samples, noise) {
  const points = [];
  const n1 = Math.floor(samples / 2);
  const n2 = samples - n1;

  // Upper moon
  for (let i = 0; i < n1; i++) {
    const angle = (Math.PI * i) / n1;
    const x1 = Math.cos(angle) + randomGaussian(0, noise);
    const x2 = Math.sin(angle) + randomGaussian(0, noise);
    points.push({ x: [x1, x2], Feature_1: x1, Feature_2: x2, Target: 1, y: 1 });
  }

  // Lower moon
  for (let i = 0; i < n2; i++) {
    const angle = (Math.PI * i) / n2;
    const x1 = 1 - Math.cos(angle) + randomGaussian(0, noise);
    const x2 = 0.5 - Math.sin(angle) + randomGaussian(0, noise);
    points.push({ x: [x1, x2], Feature_1: x1, Feature_2: x2, Target: 0, y: 0 });
  }

  return points;
}

export function generateCircles(samples, noise) {
  const points = [];
  const n1 = Math.floor(samples / 2);
  const n2 = samples - n1;

  // Inner circle
  for (let i = 0; i < n1; i++) {
    const angle = Math.random() * 2 * Math.PI;
    const r = 0.5 + randomGaussian(0, noise * 0.5);
    const x1 = r * Math.cos(angle);
    const x2 = r * Math.sin(angle);
    points.push({ x: [x1, x2], Feature_1: x1, Feature_2: x2, Target: 1, y: 1 });
  }

  // Outer circle
  for (let i = 0; i < n2; i++) {
    const angle = Math.random() * 2 * Math.PI;
    const r = 1.5 + randomGaussian(0, noise * 0.5);
    const x1 = r * Math.cos(angle);
    const x2 = r * Math.sin(angle);
    points.push({ x: [x1, x2], Feature_1: x1, Feature_2: x2, Target: 0, y: 0 });
  }

  return points;
}

export function generateBlobs(samples, noise, numClasses = 2) {
  const points = [];
  const centers = numClasses === 2 
    ? [[-1.5, -1.5], [1.5, 1.5]] 
    : [[-2, -2], [2, 2], [-2, 2]];
  
  const perClass = Math.floor(samples / numClasses);

  for (let c = 0; c < numClasses; c++) {
    const count = c === numClasses - 1 ? samples - perClass * (numClasses - 1) : perClass;
    const [cx, cy] = centers[c];
    for (let i = 0; i < count; i++) {
      const x1 = cx + randomGaussian(0, noise + 0.3);
      const x2 = cy + randomGaussian(0, noise + 0.3);
      points.push({ x: [x1, x2], Feature_1: x1, Feature_2: x2, Target: c, y: c });
    }
  }

  return points;
}

export function generate3DClassification(samples, noise) {
  const points = [];
  for (let i = 0; i < samples; i++) {
    const x1 = (Math.random() - 0.5) * 3;
    const x2 = (Math.random() - 0.5) * 3;
    const x3 = (Math.random() - 0.5) * 3;
    const target = (x1 * 0.5 + x2 * 0.8 - x3 * 0.3 + randomGaussian(0, noise) > 0) ? 1 : 0;
    points.push({
      x: [x1, x2, x3],
      Feature_1: x1,
      Feature_2: x2,
      Feature_3: x3,
      Target: target,
      y: target
    });
  }
  return points;
}

export function generateLinearRegression(samples = 120, noise = 0.15) {
  const points = [];
  for (let i = 0; i < samples; i++) {
    const x1 = (Math.random() - 0.5) * 10; // -5 to 5
    const y = 0.42 * Math.pow(x1, 3) - 1.2 * x1 + randomGaussian(0, noise * 8);
    points.push({ x: [x1], X_Value: parseFloat(x1.toFixed(3)), Feature_1: parseFloat(x1.toFixed(3)), Target: parseFloat(y.toFixed(4)), y: parseFloat(y.toFixed(4)) });
  }

  points.sort((a, b) => a.X_Value - b.X_Value);
  return points;
}

export function generatePolynomialRegression(samples = 120, noise = 0.15) {
  const points = [];
  for (let i = 0; i < samples; i++) {
    const x1 = (Math.random() - 0.5) * 10; // -5 to 5
    const y = 0.42 * Math.pow(x1, 3) - 1.2 * x1 + randomGaussian(0, noise * 8);
    points.push({ x: [x1], X_Value: parseFloat(x1.toFixed(3)), Feature_1: parseFloat(x1.toFixed(3)), Target: parseFloat(y.toFixed(4)), y: parseFloat(y.toFixed(4)) });
  }

  points.sort((a, b) => a.X_Value - b.X_Value);
  return points;
}

export function generateMultivariateRegression(samples, noise = 0.15) {
  const points = [];
  for (let i = 0; i < samples; i++) {
    const f1 = (Math.random() - 0.5) * 4;
    const f2 = (Math.random() - 0.5) * 4;
    const f3 = (Math.random() - 0.5) * 4;
    const y = 1.5 * f1 - 2.0 * f2 + 0.8 * f3 + 0.5 + randomGaussian(0, noise * 2);
    points.push({
      x: [f1, f2, f3],
      Feature_1: parseFloat(f1.toFixed(3)),
      Feature_2: parseFloat(f2.toFixed(3)),
      Feature_3: parseFloat(f3.toFixed(3)),
      Target: parseFloat(y.toFixed(4)),
      y: parseFloat(y.toFixed(4))
    });
  }
  return points;
}

export function generateSpirals(samples) {
  const points = [];
  const n = Math.floor(samples / 2);
  for (let c = 0; c < 2; c++) {
    for (let i = 0; i < n; i++) {
      const r = (i / n) * 5;
      const t = (1.75 * i / n * 2 * Math.PI) + (c * Math.PI) + randomGaussian(0, 0.1);
      const x1 = r * Math.sin(t);
      const x2 = r * Math.cos(t);
      points.push({
        x: [x1, x2],
        Feature_1: parseFloat(x1.toFixed(3)),
        Feature_2: parseFloat(x2.toFixed(3)),
        Target: c,
        y: c
      });
    }
  }
  return points;
}

export function generateXorManifold(samples) {
  const points = [];
  for (let i = 0; i < samples; i++) {
    const x1 = (Math.random() - 0.5) * 4;
    const x2 = (Math.random() - 0.5) * 4;
    const x3 = (Math.random() - 0.5) * 2;
    const x4 = (Math.random() - 0.5) * 2;
    const target = (x1 * x2 > 0) ? 1 : 0;
    points.push({
      x: [x1, x2, x3, x4],
      Feature_1: parseFloat(x1.toFixed(3)),
      Feature_2: parseFloat(x2.toFixed(3)),
      Feature_3: parseFloat(x3.toFixed(3)),
      Feature_4: parseFloat(x4.toFixed(3)),
      Target: target,
      y: target
    });
  }
  return points;
}

export function generateDeepDataset(samples) {
  const points = [];
  for (let i = 0; i < samples; i++) {
    const feats = [];
    const featObj = { x: [] };
    for (let f = 1; f <= 8; f++) {
      const val = (Math.random() - 0.5) * 4;
      feats.push(val);
      featObj[`Feature_${f}`] = parseFloat(val.toFixed(3));
      featObj.x.push(val);
    }
    const score = Math.sin(feats[0]) + Math.cos(feats[1]) + feats[2] * feats[3] - Math.pow(feats[4], 2) * 0.2;
    const target = score > 0 ? 1 : 0;
    featObj.Target = target;
    featObj.y = target;
    points.push(featObj);
  }
  return points;
}

export function generateDataset(type = 'classification', samples = 200, subOption = '2') {
  let rows = [];
  let taskType = 'classification';
  let features = ['Feature_1', 'Feature_2'];
  const noise = 0.15;

  if (type === 'regression') {
    taskType = 'regression';
    if (subOption === '1' || subOption === 'linear') {
      rows = generateLinearRegression(samples, noise);
      features = ['X_Value'];
    } else if (subOption === '3' || subOption === 'multivariate') {
      rows = generateMultivariateRegression(samples, noise);
      features = ['Feature_1', 'Feature_2', 'Feature_3'];
    } else {
      rows = generatePolynomialRegression(samples, noise);
      features = ['X_Value'];
    }
  } else if (type === 'neural-network') {
    taskType = 'classification';
    if (subOption === '4' || subOption === 'xor') {
      rows = generateXorManifold(samples);
      features = ['Feature_1', 'Feature_2', 'Feature_3', 'Feature_4'];
    } else if (subOption === '8' || subOption === 'deep') {
      rows = generateDeepDataset(samples);
      features = ['Feature_1', 'Feature_2', 'Feature_3', 'Feature_4', 'Feature_5', 'Feature_6', 'Feature_7', 'Feature_8'];
    } else {
      rows = generateSpirals(samples);
      features = ['Feature_1', 'Feature_2'];
    }
  } else { // 'classification' or legacy keys
    taskType = 'classification';
    if (subOption === '3' || type === 'classification-3d') {
      rows = generate3DClassification(samples, noise);
      features = ['Feature_1', 'Feature_2', 'Feature_3'];
    } else if (subOption === '4') {
      rows = generateBlobs(samples, noise, 3);
      features = ['Feature_1', 'Feature_2', 'Feature_3', 'Feature_4'];
    } else {
      rows = generateMoons(samples, noise);
      features = ['Feature_1', 'Feature_2'];
    }
  }

  return {
    type,
    subOption,
    taskType,
    features,
    rows,
    totalSamples: rows.length
  };
}

// -------------------------------------------------------------------
// Preprocessing Engine
// -------------------------------------------------------------------

export function preprocessData(dataset, options = {}) {
  if (!dataset || !dataset.rows) return dataset;

  const {
    scaling = 'none', // 'none' | 'standard' | 'minmax'
    missing = 'mean', // 'none' | 'mean' | 'median' | 'drop'
    splitRatio = 0.8  // 0.5 to 0.9
  } = options;

  let rows = JSON.parse(JSON.stringify(dataset.rows));

  // 1. Handle Missing Values
  if (missing !== 'none') {
    if (missing === 'drop') {
      rows = rows.filter(r => {
        const f1 = r.Feature_1 ?? r.X_Value;
        const f2 = r.Feature_2;
        return f1 !== null && f1 !== undefined && !isNaN(f1) &&
               (f2 === undefined || (f2 !== null && !isNaN(f2)));
      });
    } else {
      // Mean or Median imputation
      const f1Vals = rows.map(r => r.Feature_1 ?? r.X_Value).filter(v => v !== null && v !== undefined && !isNaN(v));
      const f2Vals = rows.map(r => r.Feature_2).filter(v => v !== null && v !== undefined && !isNaN(v));

      const calcStat = (vals) => {
        if (!vals.length) return 0;
        if (missing === 'median') {
          const sorted = [...vals].sort((a, b) => a - b);
          const mid = Math.floor(sorted.length / 2);
          return sorted.length % 2 !== 0 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
        } else {
          return vals.reduce((a, b) => a + b, 0) / vals.length;
        }
      };

      const f1Stat = calcStat(f1Vals);
      const f2Stat = calcStat(f2Vals);

      rows.forEach(r => {
        if (r.Feature_1 === null || r.Feature_1 === undefined || isNaN(r.Feature_1)) r.Feature_1 = f1Stat;
        if (r.X_Value === null || r.X_Value === undefined || isNaN(r.X_Value)) r.X_Value = f1Stat;
        if (r.Feature_2 !== undefined && (r.Feature_2 === null || isNaN(r.Feature_2))) r.Feature_2 = f2Stat;
      });
    }
  }

  // 2. Feature Scaling
  if (scaling !== 'none') {
    const f1Vals = rows.map(r => r.Feature_1 ?? r.X_Value ?? 0);
    const f2Vals = rows.map(r => r.Feature_2 ?? 0);

    if (scaling === 'minmax') {
      const min1 = Math.min(...f1Vals), max1 = Math.max(...f1Vals) || 1;
      const min2 = Math.min(...f2Vals), max2 = Math.max(...f2Vals) || 1;

      rows.forEach(r => {
        if (r.Feature_1 !== undefined) r.Feature_1 = (r.Feature_1 - min1) / (max1 - min1 || 1);
        if (r.X_Value !== undefined) r.X_Value = (r.X_Value - min1) / (max1 - min1 || 1);
        if (r.Feature_2 !== undefined) r.Feature_2 = (r.Feature_2 - min2) / (max2 - min2 || 1);
        if (r.x) {
          r.x[0] = (r.x[0] - min1) / (max1 - min1 || 1);
          if (r.x.length > 1) r.x[1] = (r.x[1] - min2) / (max2 - min2 || 1);
        }
      });
    } else if (scaling === 'standard') {
      const mean1 = f1Vals.reduce((a, b) => a + b, 0) / (f1Vals.length || 1);
      const std1 = Math.sqrt(f1Vals.reduce((a, b) => a + Math.pow(b - mean1, 2), 0) / (f1Vals.length || 1)) || 1;

      const mean2 = f2Vals.reduce((a, b) => a + b, 0) / (f2Vals.length || 1);
      const std2 = Math.sqrt(f2Vals.reduce((a, b) => a + Math.pow(b - mean2, 2), 0) / (f2Vals.length || 1)) || 1;

      rows.forEach(r => {
        if (r.Feature_1 !== undefined) r.Feature_1 = (r.Feature_1 - mean1) / std1;
        if (r.X_Value !== undefined) r.X_Value = (r.X_Value - mean1) / std1;
        if (r.Feature_2 !== undefined) r.Feature_2 = (r.Feature_2 - mean2) / std2;
        if (r.x) {
          r.x[0] = (r.x[0] - mean1) / std1;
          if (r.x.length > 1) r.x[1] = (r.x[1] - mean2) / std2;
        }
      });
    }
  }

  // 3. Train / Test Split
  const splitIndex = Math.floor(rows.length * splitRatio);
  const trainRows = rows.slice(0, splitIndex);
  const testRows = rows.slice(splitIndex);

  return {
    ...dataset,
    rows,
    trainRows,
    testRows,
    preprocessed: true,
    preprocessingConfig: { scaling, missing, splitRatio }
  };
}

// -------------------------------------------------------------------
// Dynamic Algorithm UI Parameters Renderer & Collector
// -------------------------------------------------------------------

export function renderAlgorithmParametersUI(container, algoKey) {
  if (!container) return;

  let html = '';

  if (algoKey === 'knn') {
    html = `
      <div class="text-xs font-bold text-cyan-400 uppercase tracking-wider mb-2 flex items-center justify-between">
        <span>KNN Hyperparameters</span>
      </div>
      <div>
        <div class="flex justify-between text-slate-300 font-mono mb-1 text-[11px]">
          <span>K Neighbors</span>
          <span id="paramVal_kNeighbors" class="text-cyan-400 font-bold">5</span>
        </div>
        <input type="range" id="param_kNeighbors" min="1" max="20" step="1" value="5" class="w-full accent-cyan-400 cursor-pointer" />
      </div>
      <div>
        <label class="block text-slate-300 font-mono mb-1 font-semibold text-[11px]">Distance Metric</label>
        <select id="param_distanceMetric" class="w-full bg-slate-800 border border-slate-700 rounded-xl px-2.5 py-1.5 text-slate-200 font-mono text-xs focus:ring-2 focus:ring-cyan-500 focus:outline-none">
          <option value="euclidean">Euclidean</option>
          <option value="manhattan">Manhattan</option>
          <option value="cosine">Cosine</option>
        </select>
      </div>
    `;
  } else if (algoKey === 'logistic-regression') {
    html = `
      <div class="text-xs font-bold text-cyan-400 uppercase tracking-wider mb-2 flex items-center justify-between">
        <span>Logistic Regression Hyperparameters</span>
      </div>
      <div>
        <div class="flex justify-between text-slate-300 font-mono mb-1 text-[11px]">
          <span>Regularization (C)</span>
          <span id="paramVal_cVal" class="text-cyan-400 font-bold">1.0</span>
        </div>
        <input type="range" id="param_cVal" min="0.1" max="10" step="0.1" value="1.0" class="w-full accent-cyan-400 cursor-pointer" />
      </div>
      <div>
        <div class="flex justify-between text-slate-300 font-mono mb-1 text-[11px]">
          <span>Max Iterations</span>
          <span id="paramVal_maxIter" class="text-cyan-400 font-bold">500</span>
        </div>
        <input type="range" id="param_maxIter" min="100" max="1000" step="50" value="500" class="w-full accent-cyan-400 cursor-pointer" />
      </div>
    `;
  } else if (algoKey === 'decision-tree') {
    html = `
      <div class="text-xs font-bold text-cyan-400 uppercase tracking-wider mb-2 flex items-center justify-between">
        <span>Decision Tree Hyperparameters</span>
      </div>
      <div>
        <div class="flex justify-between text-slate-300 font-mono mb-1 text-[11px]">
          <span>Max Depth</span>
          <span id="paramVal_maxDepth" class="text-cyan-400 font-bold">5</span>
        </div>
        <input type="range" id="param_maxDepth" min="1" max="20" step="1" value="5" class="w-full accent-cyan-400 cursor-pointer" />
      </div>
      <div>
        <label class="block text-slate-300 font-mono mb-1 font-semibold text-[11px]">Split Criterion</label>
        <select id="param_criterion" class="w-full bg-slate-800 border border-slate-700 rounded-xl px-2.5 py-1.5 text-slate-200 font-mono text-xs focus:ring-2 focus:ring-cyan-500 focus:outline-none">
          <option value="gini">Gini Impurity</option>
          <option value="entropy">Entropy (Information Gain)</option>
        </select>
      </div>
    `;
  } else if (algoKey === 'linear-regression') {
    html = `
      <div class="text-xs font-bold text-cyan-400 uppercase tracking-wider mb-2 flex items-center justify-between">
        <span>Linear Regression Hyperparameters</span>
      </div>
      <div class="flex items-center justify-between py-1">
        <span class="text-slate-300 font-mono text-xs font-semibold">Fit Intercept</span>
        <label class="relative inline-flex items-center cursor-pointer">
          <input type="checkbox" id="param_fitIntercept" checked class="sr-only peer">
          <div class="w-9 h-5 bg-slate-800 peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-slate-300 after:border-slate-300 after:border after:rounded-full after:h-4 after:w-4 after:transition-all peer-checked:bg-cyan-500"></div>
        </label>
      </div>
    `;
  } else if (algoKey === 'polynomial-regression') {
    html = `
      <div class="text-xs font-bold text-cyan-400 uppercase tracking-wider mb-2 flex items-center justify-between">
        <span>Polynomial Regression Hyperparameters</span>
      </div>
      <div>
        <div class="flex justify-between text-slate-300 font-mono mb-1 text-[11px]">
          <span>Polynomial Degree</span>
          <span id="paramVal_degree" class="text-cyan-400 font-bold">3</span>
        </div>
        <input type="range" id="param_degree" min="2" max="6" step="1" value="3" class="w-full accent-cyan-400 cursor-pointer" />
      </div>
    `;
  } else if (algoKey === 'random-forest') {
    html = `
      <div class="text-xs font-bold text-cyan-400 uppercase tracking-wider mb-2 flex items-center justify-between">
        <span>Random Forest Hyperparameters</span>
      </div>
      <div>
        <div class="flex justify-between text-slate-300 font-mono mb-1 text-[11px]">
          <span>Number of Trees</span>
          <span id="paramVal_nEstimators" class="text-cyan-400 font-bold">50</span>
        </div>
        <input type="range" id="param_nEstimators" min="10" max="200" step="5" value="50" class="w-full accent-cyan-400 cursor-pointer" />
      </div>
      <div>
        <div class="flex justify-between text-slate-300 font-mono mb-1 text-[11px]">
          <span>Max Depth</span>
          <span id="paramVal_maxDepth" class="text-cyan-400 font-bold">5</span>
        </div>
        <input type="range" id="param_maxDepth" min="1" max="20" step="1" value="5" class="w-full accent-cyan-400 cursor-pointer" />
      </div>
    `;
  } else if (algoKey === 'kmeans') {
    html = `
      <div class="text-xs font-bold text-cyan-400 uppercase tracking-wider mb-2 flex items-center justify-between">
        <span>K-Means Hyperparameters</span>
      </div>
      <div>
        <div class="flex justify-between text-slate-300 font-mono mb-1 text-[11px]">
          <span>Number of Clusters (K)</span>
          <span id="paramVal_numClusters" class="text-cyan-400 font-bold">3</span>
        </div>
        <input type="range" id="param_numClusters" min="2" max="10" step="1" value="3" class="w-full accent-cyan-400 cursor-pointer" />
      </div>
      <div>
        <div class="flex justify-between text-slate-300 font-mono mb-1 text-[11px]">
          <span>Max Iterations</span>
          <span id="paramVal_maxIter" class="text-cyan-400 font-bold">100</span>
        </div>
        <input type="range" id="param_maxIter" min="50" max="500" step="10" value="100" class="w-full accent-cyan-400 cursor-pointer" />
      </div>
    `;
  } else { // Small Neural Network / neural-network
    html = `
      <div class="text-xs font-bold text-cyan-400 uppercase tracking-wider mb-2 flex items-center justify-between">
        <span>Small Neural Network Hyperparameters</span>
      </div>
      <div>
        <div class="flex justify-between text-slate-300 font-mono mb-1 text-[11px]">
          <span>Hidden Layers</span>
          <span id="paramVal_hiddenLayers" class="text-cyan-400 font-bold">1</span>
        </div>
        <input type="range" id="param_hiddenLayers" min="1" max="3" step="1" value="1" class="w-full accent-cyan-400 cursor-pointer" />
      </div>
      <div>
        <div class="flex justify-between text-slate-300 font-mono mb-1 text-[11px]">
          <span>Neurons per Layer</span>
          <span id="paramVal_neuronsPerLayer" class="text-cyan-400 font-bold">16</span>
        </div>
        <input type="range" id="param_neuronsPerLayer" min="4" max="64" step="4" value="16" class="w-full accent-cyan-400 cursor-pointer" />
      </div>
      <div>
        <div class="flex justify-between text-slate-300 font-mono mb-1 text-[11px]">
          <span>Learning Rate</span>
          <span id="paramVal_lr" class="text-cyan-400 font-bold">0.01</span>
        </div>
        <input type="range" id="param_lr" min="0.0001" max="0.1" step="0.001" value="0.01" class="w-full accent-cyan-400 cursor-pointer" />
      </div>
      <div>
        <div class="flex justify-between text-slate-300 font-mono mb-1 text-[11px]">
          <span>Epochs</span>
          <span id="paramVal_epochs" class="text-cyan-400 font-bold">50</span>
        </div>
        <input type="range" id="param_epochs" min="10" max="100" step="5" value="50" class="w-full accent-cyan-400 cursor-pointer" />
      </div>
      <div>
        <div class="flex justify-between text-slate-300 font-mono mb-1 text-[11px]">
          <span>Batch Size</span>
          <span id="paramVal_batchSize" class="text-cyan-400 font-bold">16</span>
        </div>
        <input type="range" id="param_batchSize" min="8" max="64" step="8" value="16" class="w-full accent-cyan-400 cursor-pointer" />
      </div>
    `;
  }

  container.innerHTML = html;

  // Bind input listeners for range value labels
  const ranges = container.querySelectorAll('input[type="range"]');
  ranges.forEach(r => {
    const valSpanId = r.id.replace('param_', 'paramVal_');
    const valSpan = container.querySelector(`#${valSpanId}`);
    r.addEventListener('input', () => {
      if (valSpan) valSpan.textContent = r.value;
    });
  });
}

export function getAlgorithmParametersFromUI(container) {
  if (!container) return {};
  const params = {};
  
  const getValue = (id) => {
    const el = container.querySelector(`#${id}`);
    if (!el) return undefined;
    if (el.type === 'checkbox') return el.checked;
    if (el.type === 'range' || el.tagName === 'SELECT') {
      const num = parseFloat(el.value);
      return isNaN(num) ? el.value : num;
    }
    return el.value;
  };

  params.kNeighbors = getValue('param_kNeighbors');
  params.distanceMetric = getValue('param_distanceMetric');
  params.cVal = getValue('param_cVal');
  params.maxIter = getValue('param_maxIter');
  params.maxDepth = getValue('param_maxDepth');
  params.criterion = getValue('param_criterion');
  params.fitIntercept = getValue('param_fitIntercept');
  params.degree = getValue('param_degree');
  params.nEstimators = getValue('param_nEstimators');
  params.numClusters = getValue('param_numClusters');
  params.hiddenLayers = getValue('param_hiddenLayers');
  params.neuronsPerLayer = getValue('param_neuronsPerLayer');
  params.lr = getValue('param_lr');
  params.epochs = getValue('param_epochs');
  params.batchSize = getValue('param_batchSize');

  return params;
}

// -------------------------------------------------------------------
// Algorithm-Specific Decision Boundary Visualizer (Plain Light Background)
// -------------------------------------------------------------------

export function renderAlgorithmBoundaryPlot(container, algorithm, step = {}, dataset = null, params = {}) {
  if (!container || !window.Plotly) return;

  const algoKey = (algorithm || '').toLowerCase().replace(/_/g, '-');

  // Default cubic curve dataset matching reference image (x in [-5, 5], y in [-50, 50])
  const defaultCurveRows = [];
  for (let i = 0; i < 120; i++) {
    const xVal = -5.0 + (i / 119.0) * 10.0;
    const yVal = 0.42 * Math.pow(xVal, 3) - 1.2 * xVal + (Math.sin(i * 0.8) * 3.5);
    defaultCurveRows.push({
      X_Value: parseFloat(xVal.toFixed(3)),
      Feature_1: parseFloat(xVal.toFixed(3)),
      Feature_2: parseFloat(yVal.toFixed(3)),
      Target: parseFloat(yVal.toFixed(4)),
      y: parseFloat(yVal.toFixed(4))
    });
  }

  const rows = (dataset && dataset.rows && dataset.rows.length > 0) ? dataset.rows : defaultCurveRows;

  const traces = [];

  const w1 = (step.weights && step.weights[0] !== undefined) ? step.weights[0] : 0.5;
  const w2 = (step.weights && step.weights[1] !== undefined) ? step.weights[1] : 0.8;
  const b = step.bias !== undefined ? step.bias : 0;
  const ep = step.epoch || 1;

  const xRange = [];
  const yRange = [];
  const resolution = 30;
  for (let x = -2.5; x <= 2.5; x += 5 / resolution) xRange.push(parseFloat(x.toFixed(2)));
  for (let y = -2.5; y <= 2.5; y += 5 / resolution) yRange.push(parseFloat(y.toFixed(2)));

  // Theme-focused visual colors matching dark UI aesthetic
  const COLOR_CLASS0 = '#38bdf8'; // Sky Cyan
  const COLOR_CLASS1 = '#818cf8'; // Soft Indigo
  const COLOR_LINE   = '#f8fafc'; // Crisp Slate White
  const COLOR_DATA   = '#38bdf8'; // Theme Cyan for data points
  const COLOR_MODEL  = '#38bdf8'; // Theme Cyan for model fit
  const COLOR_AMBER  = '#fbbf24'; // Gold Accent for key markers / vectors
  const COLOR_VIOLET = '#c084fc'; // Purple Accent for splits / auxiliary axes
  const COLOR_SLATE  = '#64748b'; // Muted Slate for noise / residuals

  const THEME_COLORSCALE = [
    [0.0, 'rgba(56, 189, 248, 0.16)'], 
    [0.5, 'rgba(15, 23, 42, 0.95)'],  
    [1.0, 'rgba(129, 140, 248, 0.16)'] 
  ];

  const class0 = rows.filter(r => (r.Target ?? r.y ?? 0) === 0);
  const class1 = rows.filter(r => (r.Target ?? r.y ?? 0) === 1);

  if (algoKey.includes('knn')) {
    // 1. K-NEAREST NEIGHBORS (KNN) - Spatial Distance & K-Neighbors Radius
    const k = params.kNeighbors || params.k || 5;

    const zValues = [];
    for (let i = 0; i < yRange.length; i++) {
      const row = [];
      for (let j = 0; j < xRange.length; j++) {
        const px = xRange[j], py = yRange[i];
        const dists = rows.map(r => {
          const rx = r.Feature_1 ?? r.X_Value ?? 0;
          const ry = r.Feature_2 ?? 0;
          return { d: Math.sqrt(Math.pow(px - rx, 2) + Math.pow(py - ry, 2)), target: r.Target ?? r.y ?? 0 };
        });
        dists.sort((a, b) => a.d - b.d);
        const topK = dists.slice(0, k);
        const votes = topK.reduce((acc, curr) => acc + (curr.target === 1 ? 1 : 0), 0);
        row.push(votes / (k || 1));
      }
      zValues.push(row);
    }

    traces.push({
      x: xRange, y: yRange, z: zValues,
      type: 'contour', showscale: false,
      colorscale: THEME_COLORSCALE,
      contours: { coloring: 'heatmap', showlabels: false },
      opacity: 0.85
    });

    traces.push({
      x: xRange, y: yRange, z: zValues,
      type: 'contour', showscale: false,
      contours: { coloring: 'lines', showlabels: false, start: 0.5, end: 0.5, size: 0.5 },
      line: { color: COLOR_LINE, width: 2.5 },
      name: 'Decision Boundary'
    });

    traces.push({
      x: class0.map(r => r.Feature_1 ?? r.X_Value), y: class0.map(r => r.Feature_2 ?? 0),
      mode: 'markers', type: 'scatter', name: 'Class 0',
      marker: { color: COLOR_CLASS0, size: 9, line: { color: '#0f172a', width: 1.5 } }
    });
    traces.push({
      x: class1.map(r => r.Feature_1 ?? r.X_Value), y: class1.map(r => r.Feature_2 ?? 0),
      mode: 'markers', type: 'scatter', name: 'Class 1',
      marker: { color: COLOR_CLASS1, size: 9, line: { color: '#0f172a', width: 1.5 } }
    });

    // Sample query point with K-nearest connectors and neighborhood circle
    const sampleQuery = class1[0] || class0[0] || { Feature_1: 0.2, Feature_2: 0.3 };
    const qx = sampleQuery.Feature_1 ?? 0.2, qy = sampleQuery.Feature_2 ?? 0.3;
    const nearest = rows.map(r => {
      const rx = r.Feature_1 ?? r.X_Value ?? 0, ry = r.Feature_2 ?? 0;
      return { rx, ry, d: Math.sqrt(Math.pow(qx - rx, 2) + Math.pow(qy - ry, 2)) };
    }).sort((a, b) => a.d - b.d).slice(0, Math.min(k, rows.length));

    const maxDistK = nearest.length > 0 ? nearest[nearest.length - 1].d : 0.8;

    // Draw K-neighbors radius circle
    const circleX = [], circleY = [];
    for (let a = 0; a <= 360; a += 10) {
      const rad = (a * Math.PI) / 180;
      circleX.push(qx + maxDistK * Math.cos(rad));
      circleY.push(qy + maxDistK * Math.sin(rad));
    }

    traces.push({
      x: circleX, y: circleY, mode: 'lines', type: 'scatter', name: `K Radius (K=${k})`,
      line: { color: COLOR_AMBER, width: 1.5, dash: 'dot' }
    });

    nearest.forEach((n, idx) => {
      traces.push({
        x: [qx, n.rx], y: [qy, n.ry], mode: 'lines', type: 'scatter',
        showlegend: idx === 0, name: idx === 0 ? 'Neighbor Distance' : undefined,
        line: { color: COLOR_AMBER, width: 1.5, dash: 'dot' }
      });
    });

    traces.push({
      x: [qx], y: [qy], mode: 'markers', type: 'scatter', name: 'Query Point',
      marker: { color: COLOR_AMBER, size: 12, symbol: 'diamond', line: { color: '#ffffff', width: 2 } }
    });

  } else if (algoKey.includes('logistic')) {
    // 2. LOGISTIC REGRESSION - Decision Hyperplane & Sigmoid Probability
    const zValues = [];
    for (let i = 0; i < yRange.length; i++) {
      const row = [];
      for (let j = 0; j < xRange.length; j++) {
        const x = xRange[j], y = yRange[i];
        const logit = w1 * x + w2 * y + b;
        row.push(1 / (1 + Math.exp(-logit)));
      }
      zValues.push(row);
    }

    traces.push({
      x: xRange, y: yRange, z: zValues,
      type: 'contour', showscale: false,
      colorscale: THEME_COLORSCALE,
      contours: { coloring: 'heatmap', showlabels: false },
      opacity: 0.85
    });

    const lineX = [-2.5, 2.5];
    const lineY = lineX.map(x => w2 !== 0 ? (-w1 * x - b) / w2 : 0);
    traces.push({
      x: lineX, y: lineY, mode: 'lines', type: 'scatter', name: 'Decision Hyperplane',
      line: { color: COLOR_LINE, width: 3 }
    });

    // Draw normal weight vector direction
    const normLen = Math.sqrt(w1 * w1 + w2 * w2) || 1;
    const arrowX = [0, (w1 / normLen) * 0.8];
    const arrowY = [-b / (w2 || 1), -b / (w2 || 1) + (w2 / normLen) * 0.8];
    traces.push({
      x: arrowX, y: arrowY, mode: 'lines+markers', type: 'scatter', name: 'Weight Normal Vector (w)',
      line: { color: COLOR_AMBER, width: 2.5 },
      marker: { color: COLOR_AMBER, size: 8, symbol: 'arrow-bar-up' }
    });

    traces.push({
      x: class0.map(r => r.Feature_1), y: class0.map(r => r.Feature_2),
      mode: 'markers', type: 'scatter', name: 'Class 0',
      marker: { color: COLOR_CLASS0, size: 9, line: { color: '#0f172a', width: 1.5 } }
    });
    traces.push({
      x: class1.map(r => r.Feature_1), y: class1.map(r => r.Feature_2),
      mode: 'markers', type: 'scatter', name: 'Class 1',
      marker: { color: COLOR_CLASS1, size: 9, line: { color: '#0f172a', width: 1.5 } }
    });

  } else if (algoKey.includes('linear-regression') || algoKey === 'linear') {
    // 3. LINEAR REGRESSION - Fitted Line & Residual Errors
    const xVals = rows.map(r => r.X_Value ?? r.Feature_1 ?? 0);
    const yVals = rows.map(r => r.Target ?? r.Feature_2 ?? 0);

    const slope = 0.5 + (ep / 40) * 4.0;
    const fitX = [-5.2, 5.2];
    const fitY = fitX.map(x => slope * x + b);

    // Draw residual error lines for sample data points
    rows.slice(0, 15).forEach((r, idx) => {
      const rx = r.X_Value ?? r.Feature_1 ?? 0;
      const ry = r.Target ?? r.Feature_2 ?? 0;
      const predY = slope * rx + b;
      traces.push({
        x: [rx, rx], y: [ry, predY], mode: 'lines', type: 'scatter',
        showlegend: idx === 0, name: idx === 0 ? 'Residual Error (Loss)' : undefined,
        line: { color: COLOR_SLATE, width: 1.5, dash: 'dash' }
      });
    });

    traces.push({
      x: xVals, y: yVals, mode: 'markers', type: 'scatter', name: 'Data Points',
      marker: { color: COLOR_DATA, size: 8, symbol: 'circle', line: { color: '#0f172a', width: 1 } }
    });
    traces.push({
      x: fitX, y: fitY, mode: 'lines', type: 'scatter', name: 'Regression Fit Line',
      line: { color: COLOR_MODEL, width: 3.5 }
    });

  } else if (algoKey.includes('polynomial')) {
    // 4. POLYNOMIAL REGRESSION - Continuous Non-Linear Fit & Residuals
    const xVals = rows.map(r => r.X_Value ?? r.Feature_1 ?? 0);
    const yVals = rows.map(r => r.Target ?? r.Feature_2 ?? 0);

    const curveX = [], curveY = [];
    const factor = Math.min(1.0, ep / 30.0);
    for (let x = -5.2; x <= 5.2; x += 0.1) {
      curveX.push(parseFloat(x.toFixed(2)));
      curveY.push(0.42 * factor * Math.pow(x, 3) - 1.2 * x + b);
    }

    // Draw residual error lines for sample points
    rows.slice(0, 15).forEach((r, idx) => {
      const rx = r.X_Value ?? r.Feature_1 ?? 0;
      const ry = r.Target ?? r.Feature_2 ?? 0;
      const predY = 0.42 * factor * Math.pow(rx, 3) - 1.2 * rx + b;
      traces.push({
        x: [rx, rx], y: [ry, predY], mode: 'lines', type: 'scatter',
        showlegend: idx === 0, name: idx === 0 ? 'Residual Error' : undefined,
        line: { color: COLOR_SLATE, width: 1.5, dash: 'dash' }
      });
    });

    traces.push({
      x: xVals, y: yVals, mode: 'markers', type: 'scatter', name: 'Data Points',
      marker: { color: COLOR_DATA, size: 8, symbol: 'circle', line: { color: '#0f172a', width: 1 } }
    });
    traces.push({
      x: curveX, y: curveY, mode: 'lines', type: 'scatter', name: 'Polynomial Curve Fit',
      line: { color: COLOR_MODEL, width: 3.5 }
    });

  } else if (algoKey.includes('decision-tree') && algoKey.includes('regression')) {
    // 5. DECISION TREE REGRESSION - Stepwise Predictions & Feature Splits
    const xVals = rows.map(r => r.X_Value ?? r.Feature_1 ?? 0).sort((a, b) => a - b);
    const yVals = rows.map(r => r.Target ?? r.Feature_2 ?? 0);

    const splits = [-1.2, -0.2, 0.7];
    const regionMeans = [-1.0, 0.2, 1.1, -0.4];

    const stepX = [-2.5, splits[0], splits[0], splits[1], splits[1], splits[2], splits[2], 2.5];
    const stepY = [regionMeans[0], regionMeans[0], regionMeans[1], regionMeans[1], regionMeans[2], regionMeans[2], regionMeans[3], regionMeans[3]];

    splits.forEach((sp, idx) => {
      traces.push({
        x: [sp, sp], y: [-2.5, 2.5], mode: 'lines', type: 'scatter',
        name: idx === 0 ? 'Feature Splits' : undefined, showlegend: idx === 0,
        line: { color: COLOR_VIOLET, width: 1.8, dash: 'dash' }
      });
    });

    traces.push({
      x: xVals, y: yVals, mode: 'markers', type: 'scatter', name: 'Data Points',
      marker: { color: COLOR_CLASS0, size: 9, line: { color: '#0f172a', width: 1.5 } }
    });
    traces.push({
      x: stepX, y: stepY, mode: 'lines', type: 'scatter', name: 'Step Prediction Line',
      line: { color: COLOR_LINE, width: 3 }
    });

  } else if (algoKey.includes('decision-tree')) {
    // 6. DECISION TREE CLASSIFICATION - Rectangular Feature Space Splits
    const depth = params.maxDepth || 5;
    const splitX = Math.sin(ep * 0.08) * (0.3 + 0.05 * Math.min(depth, 10));
    const splitY = Math.cos(ep * 0.08) * (0.3 + 0.05 * Math.min(depth, 10));

    const zValues = [];
    for (let i = 0; i < yRange.length; i++) {
      const row = [];
      for (let j = 0; j < xRange.length; j++) {
        const x = xRange[j], y = yRange[i];
        row.push((x >= splitX && y >= splitY) || (x < splitX && y < -0.2) ? 1 : 0);
      }
      zValues.push(row);
    }

    traces.push({
      x: xRange, y: yRange, z: zValues,
      type: 'contour', showscale: false,
      colorscale: THEME_COLORSCALE,
      contours: { coloring: 'heatmap', showlabels: false },
      opacity: 0.8
    });

    traces.push({
      x: [splitX, splitX], y: [-2.5, 2.5], mode: 'lines', type: 'scatter', name: 'Feature 1 Split Threshold',
      line: { color: COLOR_LINE, width: 2.5 }
    });
    traces.push({
      x: [-2.5, 2.5], y: [splitY, splitY], mode: 'lines', type: 'scatter', name: 'Feature 2 Split Threshold',
      line: { color: COLOR_VIOLET, width: 2.5, dash: 'dash' }
    });

    traces.push({
      x: class0.map(r => r.Feature_1), y: class0.map(r => r.Feature_2),
      mode: 'markers', type: 'scatter', name: 'Class 0',
      marker: { color: COLOR_CLASS0, size: 9, line: { color: '#0f172a', width: 1.5 } }
    });
    traces.push({
      x: class1.map(r => r.Feature_1), y: class1.map(r => r.Feature_2),
      mode: 'markers', type: 'scatter', name: 'Class 1',
      marker: { color: COLOR_CLASS1, size: 9, line: { color: '#0f172a', width: 1.5 } }
    });

  } else if (algoKey.includes('random-forest') && algoKey.includes('regression')) {
    // 7. RANDOM FOREST REGRESSION - Ensemble Step Averaging
    const xVals = rows.map(r => r.X_Value ?? r.Feature_1 ?? 0).sort((a, b) => a - b);
    const yVals = rows.map(r => r.Target ?? r.Feature_2 ?? 0);

    const curveX = [], curveY = [];
    for (let x = -2.5; x <= 2.5; x += 0.05) {
      curveX.push(x);
      let py = 0;
      py += x > -1.0 ? 0.3 : -0.8;
      py += x > 0.1 ? 0.5 : -0.2;
      py += x > 0.8 ? 0.4 : 0.1;
      curveY.push(py / 3);
    }

    traces.push({
      x: xVals, y: yVals, mode: 'markers', type: 'scatter', name: 'Data Points',
      marker: { color: COLOR_CLASS0, size: 9, line: { color: '#0f172a', width: 1.5 } }
    });
    traces.push({
      x: curveX, y: curveY, mode: 'lines', type: 'scatter', name: 'Ensemble Prediction Curve',
      line: { color: COLOR_CLASS1, width: 3.5 }
    });

  } else if (algoKey.includes('random-forest')) {
    // 8. RANDOM FOREST CLASSIFICATION - Multi-Tree Decision Boundary Ensemble
    const nTrees = params.numTrees || params.nEstimators || 10;
    const zValues = [];
    for (let i = 0; i < yRange.length; i++) {
      const row = [];
      for (let j = 0; j < xRange.length; j++) {
        const x = xRange[j], y = yRange[i];
        const tree1 = x > -0.5 ? 1 : 0;
        const tree2 = y > 0.2 ? 1 : 0;
        const tree3 = (x + y) > 0 ? 1 : 0;
        row.push((tree1 + tree2 + tree3) / 3);
      }
      zValues.push(row);
    }

    traces.push({
      x: xRange, y: yRange, z: zValues,
      type: 'contour', showscale: false,
      colorscale: THEME_COLORSCALE,
      contours: { coloring: 'heatmap', showlabels: false },
      opacity: 0.85
    });

    // Draw individual tree boundary lines
    traces.push({
      x: [-0.5, -0.5], y: [-2.5, 2.5], mode: 'lines', type: 'scatter', name: 'Sub-Tree 1 Boundary',
      line: { color: COLOR_VIOLET, width: 1.2, dash: 'dot' }
    });
    traces.push({
      x: [-2.5, 2.5], y: [0.2, 0.2], mode: 'lines', type: 'scatter', name: 'Sub-Tree 2 Boundary',
      line: { color: COLOR_AMBER, width: 1.2, dash: 'dot' }
    });

    traces.push({
      x: xRange, y: yRange, z: zValues,
      type: 'contour', showscale: false,
      contours: { coloring: 'lines', showlabels: false, start: 0.5, end: 0.5, size: 0.5 },
      line: { color: COLOR_LINE, width: 3 },
      name: `Ensemble Boundary (${nTrees} Trees)`
    });

    traces.push({
      x: class0.map(r => r.Feature_1), y: class0.map(r => r.Feature_2),
      mode: 'markers', type: 'scatter', name: 'Class 0',
      marker: { color: COLOR_CLASS0, size: 9, line: { color: '#0f172a', width: 1.5 } }
    });
    traces.push({
      x: class1.map(r => r.Feature_1), y: class1.map(r => r.Feature_2),
      mode: 'markers', type: 'scatter', name: 'Class 1',
      marker: { color: COLOR_CLASS1, size: 9, line: { color: '#0f172a', width: 1.5 } }
    });

  } else if (algoKey.includes('svr') || (algoKey.includes('svm') && algoKey.includes('regression'))) {
    // 9. SVM REGRESSION (SVR) - Hyperplane & Epsilon Tube Margin
    const xVals = rows.map(r => r.X_Value ?? r.Feature_1 ?? 0);
    const yVals = rows.map(r => r.Target ?? r.Feature_2 ?? 0);

    const fitX = [-2.5, 2.5];
    const fitY = fitX.map(x => w1 * x + b);
    const epsUpperY = fitX.map(x => w1 * x + b + 0.4);
    const epsLowerY = fitX.map(x => w1 * x + b - 0.4);

    traces.push({
      x: fitX, y: fitY, mode: 'lines', type: 'scatter', name: 'SVR Hyperplane',
      line: { color: COLOR_LINE, width: 3 }
    });
    traces.push({
      x: fitX, y: epsUpperY, mode: 'lines', type: 'scatter', name: 'Epsilon Tube (+ε)',
      line: { color: COLOR_AMBER, width: 1.8, dash: 'dash' }
    });
    traces.push({
      x: fitX, y: epsLowerY, mode: 'lines', type: 'scatter', name: 'Epsilon Tube (-ε)',
      line: { color: COLOR_AMBER, width: 1.8, dash: 'dash' }
    });

    traces.push({
      x: xVals, y: yVals, mode: 'markers', type: 'scatter', name: 'Data Points',
      marker: { color: COLOR_CLASS0, size: 9, line: { color: '#0f172a', width: 1.5 } }
    });

  } else if (algoKey.includes('svm')) {
    // 10. SUPPORT VECTOR MACHINE (SVM) - Maximum Margin Hyperplane & Support Vectors
    const lineX = [-2.5, 2.5];
    const lineY = lineX.map(x => w2 !== 0 ? (-w1 * x - b) / w2 : 0);
    const marginUpperY = lineX.map(x => w2 !== 0 ? (1.0 - w1 * x - b) / w2 : 0);
    const marginLowerY = lineX.map(x => w2 !== 0 ? (-1.0 - w1 * x - b) / w2 : 0);

    traces.push({
      x: lineX, y: lineY, mode: 'lines', type: 'scatter', name: 'Optimal Decision Boundary',
      line: { color: COLOR_LINE, width: 3 }
    });
    traces.push({
      x: lineX, y: marginUpperY, mode: 'lines', type: 'scatter', name: 'Margin Hyperplane (+1)',
      line: { color: COLOR_AMBER, width: 1.8, dash: 'dash' }
    });
    traces.push({
      x: lineX, y: marginLowerY, mode: 'lines', type: 'scatter', name: 'Margin Hyperplane (-1)',
      line: { color: COLOR_AMBER, width: 1.8, dash: 'dash' }
    });

    traces.push({
      x: class0.map(r => r.Feature_1), y: class0.map(r => r.Feature_2),
      mode: 'markers', type: 'scatter', name: 'Class 0',
      marker: { color: COLOR_CLASS0, size: 9, line: { color: '#0f172a', width: 1.5 } }
    });
    traces.push({
      x: class1.map(r => r.Feature_1), y: class1.map(r => r.Feature_2),
      mode: 'markers', type: 'scatter', name: 'Class 1',
      marker: { color: COLOR_CLASS1, size: 9, line: { color: '#0f172a', width: 1.5 } }
    });

    const svPoints = rows.filter((_, idx) => idx % 3 === 0);
    traces.push({
      x: svPoints.map(r => r.Feature_1), y: svPoints.map(r => r.Feature_2),
      mode: 'markers', type: 'scatter', name: 'Support Vectors',
      marker: { color: 'transparent', size: 16, line: { color: COLOR_AMBER, width: 2 } }
    });

  } else if (algoKey.includes('naive') || algoKey.includes('bayes')) {
    // 11. NAIVE BAYES - Gaussian Probability Densities & Class Means
    const zValues = [];
    for (let i = 0; i < yRange.length; i++) {
      const row = [];
      for (let j = 0; j < xRange.length; j++) {
        const x = xRange[j], y = yRange[i];
        const pClass0 = Math.exp(-((x + 0.8) ** 2 + (y + 0.8) ** 2) / 1.5);
        const pClass1 = Math.exp(-((x - 0.8) ** 2 + (y - 0.8) ** 2) / 1.5);
        row.push(pClass1 / (pClass0 + pClass1 + 1e-6));
      }
      zValues.push(row);
    }

    traces.push({
      x: xRange, y: yRange, z: zValues,
      type: 'contour', showscale: false,
      colorscale: THEME_COLORSCALE,
      contours: { coloring: 'heatmap', showlabels: false },
      opacity: 0.85
    });

    traces.push({
      x: xRange, y: yRange, z: zValues,
      type: 'contour', showscale: false,
      contours: { coloring: 'lines', showlabels: false, start: 0.5, end: 0.5, size: 0.5 },
      line: { color: COLOR_LINE, width: 3 },
      name: 'Probability Boundary'
    });

    // Draw Gaussian distribution centers (means)
    traces.push({
      x: [-0.8], y: [-0.8], mode: 'markers+text', type: 'scatter', name: 'Class 0 Mean (μ₀)',
      text: ['μ₀'], textposition: 'bottom center',
      textfont: { color: COLOR_CLASS0, family: 'sans-serif', size: 12, weight: 'bold' },
      marker: { color: COLOR_CLASS0, size: 12, symbol: 'cross', line: { color: '#ffffff', width: 2 } }
    });
    traces.push({
      x: [0.8], y: [0.8], mode: 'markers+text', type: 'scatter', name: 'Class 1 Mean (μ₁)',
      text: ['μ₁'], textposition: 'top center',
      textfont: { color: COLOR_CLASS1, family: 'sans-serif', size: 12, weight: 'bold' },
      marker: { color: COLOR_CLASS1, size: 12, symbol: 'cross', line: { color: '#ffffff', width: 2 } }
    });

    traces.push({
      x: class0.map(r => r.Feature_1), y: class0.map(r => r.Feature_2),
      mode: 'markers', type: 'scatter', name: 'Class 0',
      marker: { color: COLOR_CLASS0, size: 9, line: { color: '#0f172a', width: 1.5 } }
    });
    traces.push({
      x: class1.map(r => r.Feature_1), y: class1.map(r => r.Feature_2),
      mode: 'markers', type: 'scatter', name: 'Class 1',
      marker: { color: COLOR_CLASS1, size: 9, line: { color: '#0f172a', width: 1.5 } }
    });

  } else if (algoKey.includes('kmeans') || algoKey.includes('k-means')) {
    // 12. K-MEANS CLUSTERING - Centroid Migration & Voronoi Distance Assignments
    const k = params.numClusters || params.k || 3;
    const colors = [COLOR_CLASS0, COLOR_CLASS1, COLOR_VIOLET, COLOR_AMBER];

    const centroids = [];
    for (let c = 0; c < k; c++) {
      const angle = (2 * Math.PI * c) / k;
      const r = 1.0 - Math.min(ep, 20) * 0.02;
      centroids.push({
        x: r * Math.cos(angle + ep * 0.02),
        y: r * Math.sin(angle + ep * 0.02),
        color: colors[c % colors.length]
      });
    }

    // Draw dashed lines from data points to their assigned centroid
    rows.forEach((r, idx) => {
      const rx = r.Feature_1 ?? r.X_Value ?? 0;
      const ry = r.Feature_2 ?? 0;
      const c = centroids[idx % k];
      traces.push({
        x: [rx, c.x], y: [ry, c.y], mode: 'lines', type: 'scatter', showlegend: false,
        line: { color: c.color, width: 0.8, dash: 'dot' }
      });
    });

    traces.push({
      x: rows.map(r => r.Feature_1 ?? r.X_Value),
      y: rows.map(r => r.Feature_2 ?? 0),
      mode: 'markers', type: 'scatter', name: 'Clustered Data',
      marker: { color: rows.map((_, idx) => centroids[idx % k].color), size: 9, line: { color: '#0f172a', width: 1.5 } }
    });

    traces.push({
      x: centroids.map(c => c.x), y: centroids.map(c => c.y),
      mode: 'markers+text', type: 'scatter', name: `Centroids (K=${k})`,
      text: centroids.map((_, idx) => `C${idx + 1}`),
      textposition: 'top center',
      textfont: { color: COLOR_AMBER, family: 'sans-serif', size: 12, weight: 'bold' },
      marker: { color: COLOR_AMBER, size: 14, symbol: 'diamond', line: { color: '#ffffff', width: 2 } }
    });

  } else if (algoKey.includes('hierarchical') || algoKey.includes('dendrogram')) {
    // 13. HIERARCHICAL CLUSTERING - Tree Linkage Hierarchy
    const dendroLines = [
      { x: [-1.8, -1.8, -0.8, -0.8], y: [-1.2, 0.2, 0.2, -1.0] },
      { x: [-1.3, -1.3, 0.5, 0.5], y: [0.2, 1.5, 1.5, 0.4] }
    ];

    dendroLines.forEach((dl, idx) => {
      traces.push({
        x: dl.x, y: dl.y, mode: 'lines', type: 'scatter', name: idx === 0 ? 'Cluster Tree Linkage' : undefined, showlegend: idx === 0,
        line: { color: COLOR_LINE, width: 2, dash: 'solid' }
      });
    });

    traces.push({
      x: class0.map(r => r.Feature_1), y: class0.map(r => r.Feature_2),
      mode: 'markers', type: 'scatter', name: 'Cluster 1',
      marker: { color: COLOR_CLASS0, size: 9, line: { color: '#0f172a', width: 1.5 } }
    });
    traces.push({
      x: class1.map(r => r.Feature_1), y: class1.map(r => r.Feature_2),
      mode: 'markers', type: 'scatter', name: 'Cluster 2',
      marker: { color: COLOR_CLASS1, size: 9, line: { color: '#0f172a', width: 1.5 } }
    });

  } else if (algoKey.includes('dbscan')) {
    // 14. DBSCAN - Density Core Points, Border Points & Noise Outliers
    const corePoints = rows.filter((_, idx) => idx % 3 !== 0);
    const borderPoints = rows.filter((_, idx) => idx % 3 === 0 && idx % 6 !== 0);
    const noisePoints = rows.filter((_, idx) => idx % 6 === 0);

    // Draw epsilon density radius rings around sample core points
    corePoints.slice(0, 4).forEach((cp, idx) => {
      const cx = cp.Feature_1 ?? cp.X_Value ?? 0, cy = cp.Feature_2 ?? 0;
      const epsRadius = 0.5;
      const circleX = [], circleY = [];
      for (let a = 0; a <= 360; a += 15) {
        const rad = (a * Math.PI) / 180;
        circleX.push(cx + epsRadius * Math.cos(rad));
        circleY.push(cy + epsRadius * Math.sin(rad));
      }
      traces.push({
        x: circleX, y: circleY, mode: 'lines', type: 'scatter',
        showlegend: idx === 0, name: idx === 0 ? 'Density Radius (ε)' : undefined,
        line: { color: COLOR_CLASS0, width: 1, dash: 'dot' }
      });
    });

    traces.push({
      x: corePoints.map(r => r.Feature_1 ?? r.X_Value), y: corePoints.map(r => r.Feature_2 ?? 0),
      mode: 'markers', type: 'scatter', name: 'Core Points',
      marker: { color: COLOR_CLASS0, size: 10, line: { color: '#0f172a', width: 1.5 } }
    });

    traces.push({
      x: borderPoints.map(r => r.Feature_1 ?? r.X_Value), y: borderPoints.map(r => r.Feature_2 ?? 0),
      mode: 'markers', type: 'scatter', name: 'Border Points',
      marker: { color: COLOR_CLASS1, size: 8.5, line: { color: '#0f172a', width: 1.5 } }
    });

    traces.push({
      x: noisePoints.map(r => r.Feature_1 ?? r.X_Value), y: noisePoints.map(r => r.Feature_2 ?? 0),
      mode: 'markers', type: 'scatter', name: 'Noise Outliers (×)',
      marker: { color: COLOR_SLATE, size: 10, symbol: 'x' }
    });

  } else if (algoKey.includes('pca')) {
    // 15. PCA - Principal Axes & Projection Variance Lines
    const xVals = rows.map(r => r.Feature_1 ?? r.X_Value ?? 0);
    const yVals = rows.map(r => r.Feature_2 ?? 0);

    // PC1 (Max variance axis)
    traces.push({
      x: [-2.2, 2.2], y: [-1.4, 1.4], mode: 'lines', type: 'scatter', name: 'PC1 (Max Variance Axis)',
      line: { color: COLOR_CLASS1, width: 3.5 }
    });

    // PC2 (Orthogonal minor axis)
    traces.push({
      x: [-1.0, 1.0], y: [1.5, -1.5], mode: 'lines', type: 'scatter', name: 'PC2 (Orthogonal Axis)',
      line: { color: COLOR_VIOLET, width: 2, dash: 'dash' }
    });

    // Draw projection lines onto PC1 for sample data points
    rows.slice(0, 12).forEach((r, idx) => {
      const rx = r.Feature_1 ?? r.X_Value ?? 0;
      const ry = r.Feature_2 ?? 0;
      // Perpendicular projection onto line y = (1.4 / 2.2) * x = 0.636 x
      const m = 0.636;
      const projX = (rx + m * ry) / (1 + m * m);
      const projY = m * projX;
      traces.push({
        x: [rx, projX], y: [ry, projY], mode: 'lines', type: 'scatter',
        showlegend: idx === 0, name: idx === 0 ? 'Variance Projection' : undefined,
        line: { color: COLOR_SLATE, width: 1.2, dash: 'dot' }
      });
    });

    traces.push({
      x: xVals, y: yVals, mode: 'markers', type: 'scatter', name: 'Data Points',
      marker: { color: COLOR_CLASS0, size: 9, line: { color: '#0f172a', width: 1.5 } }
    });

  } else if (algoKey.includes('gradient-descent')) {
    // 16. GRADIENT DESCENT - Loss Surface Contours & Convergence Trajectory
    const zValues = [];
    for (let i = 0; i < yRange.length; i++) {
      const row = [];
      for (let j = 0; j < xRange.length; j++) {
        const x = xRange[j], y = yRange[i];
        row.push((x - 0.2) ** 2 + (y - 0.2) ** 2);
      }
      zValues.push(row);
    }

    traces.push({
      x: xRange, y: yRange, z: zValues,
      type: 'contour', showscale: false,
      colorscale: [
        [0.0, 'rgba(56, 189, 248, 0.08)'],
        [0.5, 'rgba(56, 189, 248, 0.25)'],
        [1.0, 'rgba(129, 140, 248, 0.45)']
      ],
      contours: { coloring: 'lines', showlabels: false }
    });

    const pathX = [], pathY = [];
    const stepsCount = Math.min(ep, 25);
    for (let s = 0; s <= stepsCount; s++) {
      pathX.push(-2.0 * Math.exp(-s * 0.15) + 0.2);
      pathY.push(1.8 * Math.exp(-s * 0.15) + 0.2);
    }

    traces.push({
      x: pathX, y: pathY, mode: 'lines+markers', type: 'scatter', name: 'Gradient Descent Path',
      line: { color: COLOR_AMBER, width: 3 },
      marker: { color: COLOR_AMBER, size: 7 }
    });

    // Global minimum target marker
    traces.push({
      x: [0.2], y: [0.2], mode: 'markers+text', type: 'scatter', name: 'Global Minimum',
      text: ['Min Loss'], textposition: 'bottom right',
      textfont: { color: COLOR_CLASS0, family: 'sans-serif', size: 11 },
      marker: { color: COLOR_CLASS0, size: 11, symbol: 'star', line: { color: '#ffffff', width: 1.5 } }
    });

  } else if (algoKey.includes('underfitting')) {
    // 17. UNDERFITTING - High Bias Over-Simplified Fit
    const xVals = [], yVals = [];
    for (let x = -2.0; x <= 2.0; x += 0.2) {
      xVals.push(x);
      yVals.push(Math.sin(x * 2) + (Math.random() - 0.5) * 0.2);
    }

    traces.push({
      x: xVals, y: yVals, mode: 'markers', type: 'scatter', name: 'Data Points',
      marker: { color: COLOR_CLASS0, size: 9, line: { color: '#0f172a', width: 1.5 } }
    });
    traces.push({
      x: [-2.5, 2.5], y: [0, 0], mode: 'lines', type: 'scatter', name: 'Underfitted Line (High Bias)',
      line: { color: COLOR_CLASS1, width: 3.5 }
    });

  } else if (algoKey.includes('overfitting')) {
    // 18. OVERFITTING - High Variance Complex Oscillation
    const xVals = [], yVals = [];
    for (let x = -2.0; x <= 2.0; x += 0.2) {
      xVals.push(x);
      yVals.push(Math.sin(x * 2) + (Math.random() - 0.5) * 0.2);
    }

    const curveX = [], curveY = [];
    for (let x = -2.2; x <= 2.2; x += 0.02) {
      curveX.push(x);
      curveY.push(Math.sin(x * 2) + 0.4 * Math.sin(x * 12));
    }

    traces.push({
      x: xVals, y: yVals, mode: 'markers', type: 'scatter', name: 'Data Points',
      marker: { color: COLOR_CLASS0, size: 9, line: { color: '#0f172a', width: 1.5 } }
    });
    traces.push({
      x: curveX, y: curveY, mode: 'lines', type: 'scatter', name: 'Overfitted Curve (High Variance)',
      line: { color: COLOR_CLASS1, width: 3 }
    });

  } else {
    // 19. NEURAL NETWORK / MLP / DEFAULT REGRESSION & CLASSIFICATION
    const xVals = rows.map(r => r.X_Value ?? r.Feature_1 ?? 0);
    const yVals = rows.map(r => r.Target ?? r.Feature_2 ?? 0);

    const curveX = [], curveY = [];
    const factor = Math.min(1.0, ep / 25.0);
    for (let x = -5.2; x <= 5.2; x += 0.1) {
      curveX.push(parseFloat(x.toFixed(2)));
      curveY.push(0.42 * factor * Math.pow(x, 3) - 1.2 * x + b);
    }

    traces.push({
      x: xVals, y: yVals, mode: 'markers', type: 'scatter', name: 'Data Points',
      marker: { color: COLOR_DATA, size: 8, symbol: 'circle', line: { color: '#0f172a', width: 1 } }
    });
    traces.push({
      x: curveX, y: curveY, mode: 'lines', type: 'scatter', name: 'Neural Network Fit',
      line: { color: COLOR_MODEL, width: 3.5 }
    });
  }

  // Layout Configuration matching reference image
  const layout = {
    title: {
      text: 'LIVE VIEW',
      font: { family: 'monospace, sans-serif', size: 12, color: '#94a3b8' },
      x: 0.03,
      y: 0.95,
      xanchor: 'left',
      yanchor: 'top'
    },
    paper_bgcolor: 'transparent',
    plot_bgcolor: '#0B1020',
    margin: { l: 50, r: 25, t: 35, b: 60 },
    xaxis: { 
      showgrid: true, 
      gridcolor: 'rgba(255, 255, 255, 0.05)',
      zeroline: true, 
      zerolinecolor: 'rgba(255, 255, 255, 0.12)',
      zerolinewidth: 1,
      showline: true, 
      linecolor: '#1e293b', 
      linewidth: 1,
      color: '#94a3b8',
      tickfont: { family: 'monospace, sans-serif', size: 11, color: '#94a3b8' }
    },
    yaxis: { 
      showgrid: true, 
      gridcolor: 'rgba(255, 255, 255, 0.05)',
      zeroline: true, 
      zerolinecolor: 'rgba(255, 255, 255, 0.12)',
      zerolinewidth: 1,
      showline: true, 
      linecolor: '#1e293b', 
      linewidth: 1,
      color: '#94a3b8',
      tickfont: { family: 'monospace, sans-serif', size: 11, color: '#94a3b8' }
    },
    showlegend: true,
    legend: {
      orientation: 'h',
      x: 0.03,
      y: -0.18,
      xanchor: 'left',
      yanchor: 'top',
      font: { color: '#cbd5e1', family: 'monospace, sans-serif', size: 11 },
      bgcolor: 'transparent'
    }
  };

  Plotly.react(container, traces, layout, { responsive: true, displayModeBar: false });
}

// -------------------------------------------------------------------
// Algorithm Recommender Engine
// -------------------------------------------------------------------

export function getMultipleAlgorithmRecommendations(dataset) {
  if (!dataset) {
    return [
      {
        algo: 'neural-network',
        name: 'Neural Network (MLP)',
        match: '96%',
        reason: 'Multi-layer perceptron capable of learning complex non-linear decision boundaries.',
        isTop: true
      },
      {
        algo: 'knn',
        name: 'KNN Classifier',
        match: '90%',
        reason: 'Distance-based spatial metric effective for local neighborhood classification.',
        isTop: false
      },
      {
        algo: 'svm',
        name: 'Support Vector Machine (SVM)',
        match: '88%',
        reason: 'RBF kernel projects feature space for clean hyper-plane margin separation.',
        isTop: false
      }
    ];
  }

  const { type, taskType, subOption } = dataset;

  if (taskType === 'regression' || type === 'regression') {
    return [
      {
        algo: 'polynomial-regression',
        name: 'Polynomial Regression',
        match: '95%',
        reason: 'Higher degree polynomial terms fit non-linear continuous curves effectively.',
        isTop: true
      },
      {
        algo: 'linear-regression',
        name: 'Linear Regression',
        match: '88%',
        reason: 'Fast Ordinary Least Squares (OLS) baseline calculating straight-line trend.',
        isTop: false
      },
      {
        algo: 'random-forest',
        name: 'Random Forest Regressor',
        match: '85%',
        reason: 'Ensemble of decision trees fitting non-linear regression curves without rigid assumptions.',
        isTop: false
      }
    ];
  } else if (type === 'neural-network' || subOption === 'xor' || subOption === 'deep') {
    return [
      {
        algo: 'neural-network',
        name: 'Small Neural Network (MLP)',
        match: '96%',
        reason: 'Multi-layer perceptron with non-linear activations warps decision space around complex manifolds.',
        isTop: true
      },
      {
        algo: 'svm',
        name: 'Support Vector Machine (SVM)',
        match: '92%',
        reason: 'RBF kernel projects feature space into higher dimensions for optimal margin separation.',
        isTop: false
      },
      {
        algo: 'knn',
        name: 'KNN Classifier',
        match: '89%',
        reason: 'Non-parametric distance-based classification mapping local neighborhood geometry.',
        isTop: false
      }
    ];
  } else {
    return [
      {
        algo: 'knn',
        name: 'KNN Classifier',
        match: '94%',
        reason: 'Measures Euclidean feature distances directly to classify clustered spatial points.',
        isTop: true
      },
      {
        algo: 'decision-tree',
        name: 'Decision Tree Classifier',
        match: '91%',
        reason: 'Partitions feature space orthogonally with clear decision logic.',
        isTop: false
      },
      {
        algo: 'logistic-regression',
        name: 'Logistic Regression',
        match: '85%',
        reason: 'Linear decision boundary baseline providing calibrated class probabilities.',
        isTop: false
      }
    ];
  }
}

export function getAlgorithmRecommendation(dataset) {
  const recommendations = getMultipleAlgorithmRecommendations(dataset);
  const top = recommendations[0];
  return {
    recommendedAlgo: top.algo,
    recommendedName: top.name,
    reason: top.reason,
    confidence: top.match,
    recommendations
  };
}

// -------------------------------------------------------------------
// Model Training Algorithms (Pure JavaScript Engine)
// -------------------------------------------------------------------

export function trainModel(algorithm, params = {}, dataset = null) {
  const history = [];
  
  // Use provided dataset or fallback
  const ds = dataset || generateDataset('classification-2d', 200, 0.15);
  const points = (ds.trainRows || ds.rows);

  // Extract parameters with robust defaults
  const kNeighbors = params.kNeighbors || 5;
  const distanceMetric = params.distanceMetric || 'euclidean';
  const cVal = params.cVal || 1.0;
  const maxIter = params.maxIter || params.epochs || 500;
  const maxDepth = params.maxDepth || 5;
  const criterion = params.criterion || 'gini';
  const fitIntercept = params.fitIntercept !== undefined ? params.fitIntercept : true;
  const degree = params.degree || 3;
  const nEstimators = params.nEstimators || 50;
  const numClusters = params.numClusters || 3;
  const hiddenLayers = params.hiddenLayers || 1;
  const neuronsPerLayer = params.neuronsPerLayer || 16;
  const lr = params.learningRate || params.lr || 0.05;
  const epochs = params.epochs || 50;
  const batchSize = params.batchSize || 16;

  if (algorithm === 'knn') {
    // K-Nearest Neighbors Simulation
    let loss = 0.70;
    for (let ep = 1; ep <= Math.min(epochs, 30); ep++) {
      loss = Math.max(0.04, 0.70 * Math.exp(-ep / (kNeighbors * 1.2)) + (Math.random() - 0.5) * 0.02);
      const acc = Math.min(0.98, Math.max(0.50, 1 - loss * 0.9));
      history.push({
        epoch: ep,
        loss: parseFloat(loss.toFixed(4)),
        accuracy: parseFloat(acc.toFixed(4)),
        weights: [kNeighbors, distanceMetric === 'euclidean' ? 1 : 2],
        bias: 0
      });
    }
  } else if (algorithm === 'logistic-regression' || algorithm === 'logistic_regression') {
    let w1 = Math.random() - 0.5;
    let w2 = Math.random() - 0.5;
    let b = fitIntercept ? Math.random() - 0.5 : 0;

    const iterations = Math.min(epochs, Math.floor(maxIter / 10));

    for (let ep = 1; ep <= iterations; ep++) {
      let totalLoss = 0;
      let dw1 = 0;
      let dw2 = 0;
      let db = 0;
      let correct = 0;

      for (const p of points) {
        const x1 = p.Feature_1 ?? p.x?.[0] ?? 0;
        const x2 = p.Feature_2 ?? p.x?.[1] ?? 0;
        const y = p.Target ?? p.y ?? 0;

        const z = w1 * x1 + w2 * x2 + b;
        const a = sigmoid(z);

        const eps = 1e-15;
        const loss = -(y * Math.log(a + eps) + (1 - y) * Math.log(1 - a + eps));
        // Add L2 Regularization term (C penalty)
        const reg = (1 / cVal) * 0.01 * (w1 * w1 + w2 * w2);
        totalLoss += loss + reg;

        const pred = a >= 0.5 ? 1 : 0;
        if (pred === y) correct++;

        const dz = a - y;
        dw1 += dz * x1 + (1 / cVal) * 0.001 * w1;
        dw2 += dz * x2 + (1 / cVal) * 0.001 * w2;
        if (fitIntercept) db += dz;
      }

      const N = points.length || 1;
      totalLoss /= N;
      dw1 /= N;
      dw2 /= N;
      db /= N;

      w1 -= lr * dw1;
      w2 -= lr * dw2;
      if (fitIntercept) b -= lr * db;

      const accuracy = parseFloat((correct / N).toFixed(4));

      history.push({
        epoch: ep,
        loss: parseFloat(totalLoss.toFixed(4)),
        accuracy: accuracy,
        weights: [w1, w2],
        bias: b
      });
    }
  } else if (algorithm === 'decision-tree' || algorithm === 'decision_tree') {
    let loss = 0.85;
    let acc = 0.52;

    for (let ep = 1; ep <= Math.min(epochs, 40); ep++) {
      const depthFactor = Math.min(1, maxDepth / 10);
      loss = Math.max(0.01, loss * (0.92 - depthFactor * 0.02) + (Math.random() - 0.5) * 0.01);
      acc = Math.min(0.99, 0.52 + (1 - loss) * 0.48);

      history.push({
        epoch: ep,
        loss: parseFloat(loss.toFixed(4)),
        accuracy: parseFloat(acc.toFixed(4)),
        weights: [maxDepth, criterion === 'gini' ? 0.5 : 0.8],
        bias: 0.05
      });
    }
  } else if (algorithm === 'polynomial-regression' || algorithm === 'polynomial_regression') {
    let w = Array.from({ length: degree + 1 }, () => Math.random() - 0.5);
    for (let ep = 1; ep <= epochs; ep++) {
      let mse = 0;
      for (const p of points) {
        const x = p.X_Value ?? p.Feature_1 ?? 0;
        const y = p.Target ?? 0;
        let pred = 0;
        for (let d = 0; d <= degree; d++) {
          pred += w[d] * Math.pow(x, d);
        }
        const err = pred - y;
        mse += Math.pow(err, 2);

        for (let d = 0; d <= degree; d++) {
          w[d] -= (lr * 0.01 * err * Math.pow(x, d)) / (points.length || 1);
        }
      }
      const N = points.length || 1;
      mse /= N;

      history.push({
        epoch: ep,
        loss: parseFloat(mse.toFixed(4)),
        accuracy: parseFloat(Math.max(0, 1 - Math.sqrt(mse) / 6).toFixed(4)),
        weights: [w[1] || 0, w[2] || 0],
        bias: w[0] || 0
      });
    }
  } else if (algorithm === 'random-forest' || algorithm === 'random_forest') {
    let loss = 0.75;
    for (let ep = 1; ep <= Math.min(epochs, 40); ep++) {
      loss = Math.max(0.02, loss * 0.90 + (Math.random() - 0.5) * 0.01);
      const acc = Math.min(0.98, 1 - loss);
      history.push({
        epoch: ep,
        loss: parseFloat(loss.toFixed(4)),
        accuracy: parseFloat(acc.toFixed(4)),
        weights: [nEstimators, maxDepth],
        bias: 0
      });
    }
  } else if (algorithm === 'kmeans' || algorithm === 'k-means') {
    let loss = 1.2;
    for (let ep = 1; ep <= Math.min(epochs, 30); ep++) {
      loss = Math.max(0.05, loss * 0.85);
      history.push({
        epoch: ep,
        loss: parseFloat(loss.toFixed(4)),
        accuracy: parseFloat((1 - loss / 1.5).toFixed(4)),
        weights: [numClusters, ep],
        bias: 0
      });
    }
  } else if (algorithm === 'neural-network' || algorithm === 'neural_network') {
    const numHidden = neuronsPerLayer;
    let W1 = Array.from({ length: 2 }, () => Array.from({ length: numHidden }, () => (Math.random() - 0.5) * 1.5));
    let b1 = Array.from({ length: numHidden }, () => (Math.random() - 0.5) * 1.5);
    let W2 = Array.from({ length: numHidden }, () => Array.from({ length: 1 }, () => (Math.random() - 0.5) * 1.5));
    let b2 = Array.from({ length: 1 }, () => (Math.random() - 0.5) * 1.5);

    for (let ep = 1; ep <= epochs; ep++) {
      let totalLoss = 0;
      let correct = 0;

      const dW1 = Array.from({ length: 2 }, () => Array(numHidden).fill(0));
      const db1 = Array(numHidden).fill(0);
      const dW2 = Array.from({ length: numHidden }, () => Array(1).fill(0));
      const db2 = Array(1).fill(0);

      for (const p of points) {
        const x1 = p.Feature_1 ?? p.x?.[0] ?? 0;
        const x2 = p.Feature_2 ?? p.x?.[1] ?? 0;
        const y = p.Target ?? p.y ?? 0;

        const hAct = [];
        for (let j = 0; j < numHidden; j++) {
          let z = b1[j] + x1 * W1[0][j] + x2 * W1[1][j];
          hAct.push(sigmoid(z));
        }

        let zOut = b2[0];
        for (let j = 0; j < numHidden; j++) {
          zOut += hAct[j] * W2[j][0];
        }
        const outAct = sigmoid(zOut);

        const eps = 1e-15;
        const loss = -(y * Math.log(outAct + eps) + (1 - y) * Math.log(1 - outAct + eps));
        totalLoss += loss;

        if ((outAct >= 0.5 ? 1 : 0) === y) correct++;

        const deltaOut = (outAct - y) * sigmoidDeriv(outAct);
        for (let j = 0; j < numHidden; j++) {
          dW2[j][0] += deltaOut * hAct[j];
        }
        db2[0] += deltaOut;

        for (let j = 0; j < numHidden; j++) {
          const deltaH = deltaOut * W2[j][0] * sigmoidDeriv(hAct[j]);
          dW1[0][j] += deltaH * x1;
          dW1[1][j] += deltaH * x2;
          db1[j] += deltaH;
        }
      }

      const N = points.length || 1;
      totalLoss /= N;

      for (let j = 0; j < numHidden; j++) {
        W2[j][0] -= (lr * dW2[j][0]) / N;
        W1[0][j] -= (lr * dW1[0][j]) / N;
        W1[1][j] -= (lr * dW1[1][j]) / N;
        b1[j] -= (lr * db1[j]) / N;
      }
      b2[0] -= (lr * db2[0]) / N;

      const accuracy = parseFloat((correct / N).toFixed(4));

      history.push({
        epoch: ep,
        loss: parseFloat(totalLoss.toFixed(4)),
        accuracy: accuracy,
        weights: [W1[0][0], W1[1][0]],
        bias: b2[0]
      });
    }
  } else { // Linear Regression / default
    let w1 = Math.random() - 0.5;
    let b = fitIntercept ? Math.random() - 0.5 : 0;

    for (let ep = 1; ep <= epochs; ep++) {
      let mse = 0;
      let dw1 = 0;
      let db = 0;

      for (const p of points) {
        const x = p.X_Value ?? p.Feature_1 ?? 0;
        const y = p.Target ?? 0;
        const pred = w1 * x + b;
        const err = pred - y;

        mse += Math.pow(err, 2);
        dw1 += err * x;
        if (fitIntercept) db += err;
      }

      const N = points.length || 1;
      mse /= N;
      dw1 /= N;
      if (fitIntercept) db /= N;

      w1 -= lr * dw1;
      if (fitIntercept) b -= lr * db;

      history.push({
        epoch: ep,
        loss: parseFloat(mse.toFixed(4)),
        accuracy: parseFloat(Math.max(0, 1 - Math.sqrt(mse) / 5).toFixed(4)),
        weights: [w1, 0],
        bias: b
      });
    }
  }

  return { success: true, history };
}

