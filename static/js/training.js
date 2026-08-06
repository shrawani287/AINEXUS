// Training Page Controller (Pure Client-Side)

import { trainModel, getAlgorithmRecommendation, getMultipleAlgorithmRecommendations, renderAlgorithmParametersUI, getAlgorithmParametersFromUI, renderAlgorithmBoundaryPlot } from './mlEngine.js';

document.addEventListener('DOMContentLoaded', () => {
  let currentDataset = null;
  let currentTrainingResult = null;
  let currentStepIdx = 0;
  let isPlaying = false;
  let playbackTimer = null;
  let animSpeedMultiplier = 1.0;

  // Retrieve dataset from localStorage if available
  const savedDs = localStorage.getItem('inside_algorithm_dataset');
  if (savedDs) {
    try {
      currentDataset = JSON.parse(savedDs);
    } catch (e) {
      currentDataset = null;
    }
  }

  let selectedAlgo = null;

  // DOM Elements
  const dynamicParamsContainer = document.getElementById('dynamicParamsContainer');
  const epochsRange = document.getElementById('epochsRange');
  const epochsVal = document.getElementById('epochsVal');
  const lrRange = document.getElementById('lrRange');
  const lrVal = document.getElementById('lrVal');
  const speedDisplayVal = document.getElementById('speedDisplayVal');
  const speedSlider = document.getElementById('speedSlider');
  const btnSpeedList = document.querySelectorAll('.btn-speed');
  const btnTrain = document.getElementById('btnTrain');
  const btnPlayPause = document.getElementById('btnPlayPause');
  const playPauseText = document.getElementById('playPauseText');
  const btnReset = document.getElementById('btnReset');
  const epochBadge = document.getElementById('epochBadge');
  const lossValBadge = document.getElementById('lossValBadge');
  const aiTrainingExplanation = document.getElementById('aiTrainingExplanation');

  if (epochsRange && epochsVal) {
    epochsRange.addEventListener('input', (e) => epochsVal.textContent = e.target.value);
  }
  if (lrRange && lrVal) {
    lrRange.addEventListener('input', (e) => lrVal.textContent = e.target.value);
  }

  // Speed Control Logic
  function setSpeedMultiplier(speed) {
    animSpeedMultiplier = parseFloat(speed);
    if (speedDisplayVal) speedDisplayVal.textContent = `${animSpeedMultiplier}x`;
    if (speedSlider) speedSlider.value = animSpeedMultiplier;

    btnSpeedList.forEach(btn => {
      const btnSpeed = parseFloat(btn.getAttribute('data-speed'));
      if (btnSpeed === animSpeedMultiplier) {
        btn.className = 'btn-speed btn-speed-active py-1 text-[11px] font-bold rounded-lg cursor-pointer transition-all';
      } else {
        btn.className = 'btn-speed py-1 text-[11px] font-bold rounded-lg bg-slate-800 text-slate-400 hover:text-slate-200 hover:bg-slate-700 transition-all cursor-pointer';
      }
    });

    if (isPlaying) {
      restartPlaybackTimer();
    }
  }

  btnSpeedList.forEach(btn => {
    btn.addEventListener('click', () => {
      setSpeedMultiplier(btn.getAttribute('data-speed'));
    });
  });

  if (speedSlider) {
    speedSlider.addEventListener('input', (e) => {
      setSpeedMultiplier(e.target.value);
    });
  }

  function startTraining() {
    const algorithm = selectedAlgo || 'neural-network';
    const params = getAlgorithmParametersFromUI(dynamicParamsContainer);

    currentTrainingResult = trainModel(algorithm, params, currentDataset);
    onTrainingReady(algorithm);
  }

  function updateTrainingExplanation(algorithm) {
    if (!aiTrainingExplanation) return;
    if (algorithm === 'neural-network') {
      aiTrainingExplanation.textContent = 'Multi-Layer Perceptrons adjust hidden weights via backpropagation. Notice how non-linear activations warp decision boundaries to wrap tightly around complex shapes.';
    } else if (algorithm === 'decision-tree') {
      aiTrainingExplanation.textContent = 'Decision Trees perform recursive orthogonal feature splits. As tree depth increases, boundaries form axis-aligned rectangular regions.';
    } else if (algorithm === 'svm') {
      aiTrainingExplanation.textContent = 'Support Vector Machines find hyperplanes that maximize decision margins between support vectors of opposing classes.';
    } else {
      aiTrainingExplanation.textContent = 'As training progresses, gradient descent updates weight vectors to minimize loss. Watch how decision boundaries shift dynamically to separate classes with higher accuracy.';
    }
  }

  function onTrainingReady(algorithm) {
    currentStepIdx = 0;
    isPlaying = true;
    if (playPauseText) playPauseText.textContent = 'Pause';
    updateTrainingExplanation(algorithm);
    restartPlaybackTimer();
  }

  function restartPlaybackTimer() {
    if (playbackTimer) clearInterval(playbackTimer);
    if (!currentTrainingResult || !currentTrainingResult.history) return;

    const intervalMs = Math.max(20, Math.round(150 / animSpeedMultiplier));

    playbackTimer = setInterval(() => {
      if (currentStepIdx < currentTrainingResult.history.length - 1) {
        currentStepIdx++;
        updateVisualizations();
      } else {
        isPlaying = false;
        if (playPauseText) playPauseText.textContent = 'Replay';
        clearInterval(playbackTimer);
      }
    }, intervalMs);
  }

  function updateVisualizations() {
    if (!currentTrainingResult || !currentTrainingResult.history) return;

    const step = currentTrainingResult.history[currentStepIdx];
    if (!step) return;

    if (epochBadge) epochBadge.textContent = `Epoch: ${step.epoch}`;
    if (lossValBadge) lossValBadge.textContent = `Loss: ${step.loss.toFixed(4)}`;

    renderBoundaryPlot(step);
    renderLossPlot();
  }

  function renderBoundaryPlot(step) {
    const container = document.getElementById('boundaryPlot');
    if (!container || !window.Plotly) return;

    const algorithm = selectedAlgo || 'neural-network';
    const params = getAlgorithmParametersFromUI(dynamicParamsContainer);

    renderAlgorithmBoundaryPlot(container, algorithm, step, currentDataset, params);
  }

  function renderLossPlot() {
    const container = document.getElementById('lossPlot');
    if (!container || !currentTrainingResult || !window.Plotly) return;

    const history = currentTrainingResult.history.slice(0, currentStepIdx + 1);

    const lossTrace = {
      x: history.map(h => h.epoch),
      y: history.map(h => h.loss),
      mode: 'lines+markers',
      type: 'scatter',
      name: 'Training Loss',
      line: { color: '#06b6d4', width: 3 },
      marker: { color: '#06b6d4', size: 4 }
    };

    const accTrace = {
      x: history.map(h => h.epoch),
      y: history.map(h => h.accuracy),
      mode: 'lines+markers',
      type: 'scatter',
      name: 'Model Accuracy',
      line: { color: '#818cf8', width: 3 },
      marker: { color: '#818cf8', size: 4 }
    };

    const layout = {
      paper_bgcolor: 'transparent',
      plot_bgcolor: '#0b1329',
      margin: { l: 45, r: 25, t: 30, b: 40 },
      xaxis: { 
        title: { text: 'Epochs', font: { color: '#94a3b8', size: 11, family: 'monospace' } },
        gridcolor: 'rgba(255, 255, 255, 0.05)', 
        color: '#94a3b8',
        zeroline: false,
        showline: true,
        linecolor: '#334155'
      },
      yaxis: { 
        title: { text: 'Metric Value', font: { color: '#94a3b8', size: 11, family: 'monospace' } },
        gridcolor: 'rgba(255, 255, 255, 0.05)', 
        color: '#94a3b8', 
        range: [0, 1.05],
        zeroline: false,
        showline: true,
        linecolor: '#334155'
      },
      legend: { 
        orientation: 'h', 
        y: 1.12, 
        x: 0, 
        font: { color: '#e2e8f0', family: 'monospace', size: 11 }, 
        bgcolor: 'transparent' 
      }
    };

    Plotly.newPlot(container, [lossTrace, accTrace], layout, { responsive: true, displayModeBar: false });
  }

  if (btnTrain) btnTrain.addEventListener('click', startTraining);

  if (btnPlayPause) {
    btnPlayPause.addEventListener('click', () => {
      if (isPlaying) {
        isPlaying = false;
        if (playPauseText) playPauseText.textContent = 'Play';
        if (playbackTimer) clearInterval(playbackTimer);
      } else {
        if (currentStepIdx >= (currentTrainingResult?.history.length || 0) - 1) {
          currentStepIdx = 0;
        }
        isPlaying = true;
        if (playPauseText) playPauseText.textContent = 'Pause';
        restartPlaybackTimer();
      }
    });
  }

  if (btnReset) {
    btnReset.addEventListener('click', () => {
      isPlaying = false;
      if (playPauseText) playPauseText.textContent = 'Play';
      if (playbackTimer) clearInterval(playbackTimer);
      currentStepIdx = 0;
      updateVisualizations();
    });
  }

  function updateTrainingPageDatasetPreview(dataset) {
    const trainingDatasetTableBody = document.getElementById('trainingDatasetTableBody');
    const trainingDatasetCountBadge = document.getElementById('trainingDatasetCountBadge');

    if (!dataset || !dataset.rows) return;

    const sampleCount = dataset.rows.length;
    if (trainingDatasetCountBadge) trainingDatasetCountBadge.textContent = `${sampleCount} Samples`;

    const sampleRows = dataset.rows.slice(0, 10);

    const renderRowsHTML = sampleRows.map((row, idx) => {
      const f1 = row.Feature_1 !== undefined ? row.Feature_1.toFixed(3) : (row.X_Value !== undefined ? row.X_Value.toFixed(3) : '0.000');
      const f2 = row.Feature_2 !== undefined ? row.Feature_2.toFixed(3) : (row.Feature_3 !== undefined ? row.Feature_3.toFixed(3) : 'N/A');
      const target = row.Target !== undefined ? row.Target : (row.y !== undefined ? row.y : 0);

      let badgeClass = 'bg-cyan-500/10 text-cyan-300 border-cyan-500/30';
      if (target === 1) badgeClass = 'bg-indigo-500/10 text-indigo-300 border-indigo-500/30';
      if (typeof target === 'number' && !Number.isInteger(target)) badgeClass = 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30';

      return `
        <tr class="hover:bg-slate-800/40 transition-colors">
          <td class="px-3.5 py-2 text-slate-500">${idx + 1}</td>
          <td class="px-3.5 py-2 font-mono text-cyan-200">${f1}</td>
          <td class="px-3.5 py-2 font-mono text-indigo-200">${f2}</td>
          <td class="px-3.5 py-2">
            <span class="px-2 py-0.5 rounded-md text-[10px] font-bold border ${badgeClass}">
              ${target}
            </span>
          </td>
        </tr>
      `;
    }).join('');

    if (trainingDatasetTableBody) trainingDatasetTableBody.innerHTML = renderRowsHTML;
  }

  function renderMultipleAlgorithmRecommendations(dataset) {
    if (!dataset) return;
    const recommendations = getMultipleAlgorithmRecommendations(dataset);
    const container = document.getElementById('trainingRecContainer');
    if (!container) return;

    if (!selectedAlgo || !recommendations.some(r => r.algo === selectedAlgo)) {
      selectedAlgo = recommendations[0].algo;
    }

    container.innerHTML = recommendations.map((rec) => {
      const isSelected = rec.algo === selectedAlgo;
      const topBadge = rec.isTop ? `<span class="px-2 py-0.5 rounded text-[9px] font-bold bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 uppercase">Top Choice</span>` : '';
      
      const cardBorder = isSelected 
        ? 'border-cyan-400 bg-cyan-950/40 shadow-md shadow-cyan-500/20 ring-1 ring-cyan-400/50' 
        : 'border-slate-800/90 bg-slate-950/70 hover:border-cyan-500/30';
      const btnClass = isSelected
        ? 'bg-cyan-500 text-slate-950 font-bold border-cyan-400 shadow-sm'
        : 'bg-cyan-500/20 hover:bg-cyan-500/30 text-cyan-300 border-cyan-500/40 font-bold';
      const btnText = isSelected ? 'Selected ✓' : 'Select';

      return `
        <div data-rec-algo="${rec.algo}" class="recAlgoCard p-3 rounded-xl border ${cardBorder} space-y-1.5 transition-all cursor-pointer">
          <div class="flex items-center justify-between">
            <div class="flex items-center gap-1.5">
              <span class="text-xs font-bold ${isSelected ? 'text-cyan-200 font-mono' : 'text-slate-100'}">${rec.name}</span>
              ${topBadge}
            </div>
            <span class="px-2 py-0.5 rounded-full bg-cyan-500/10 text-cyan-300 border border-cyan-500/30 text-[10px] font-bold">
              ${rec.match} Match
            </span>
          </div>
          <p class="text-[11px] text-slate-400 font-sans leading-snug">${rec.reason}</p>
          <div class="pt-1 flex justify-end">
            <button type="button" data-rec-algo="${rec.algo}" class="btnSelectRecAlgo px-3 py-1 rounded-lg border text-[10px] font-mono transition-all cursor-pointer flex items-center gap-1.5 ${btnClass}">
              <span>${btnText}</span>
              <i data-lucide="${isSelected ? 'check' : 'chevron-right'}" class="w-3.5 h-3.5"></i>
            </button>
          </div>
        </div>
      `;
    }).join('');

    if (window.lucide) {
      window.lucide.createIcons();
    }

    container.querySelectorAll('.recAlgoCard').forEach(card => {
      card.addEventListener('click', (e) => {
        const algo = card.getAttribute('data-rec-algo');
        if (algo) {
          selectedAlgo = algo;
          renderMultipleAlgorithmRecommendations(dataset);
          renderAlgorithmParametersUI(dynamicParamsContainer, selectedAlgo);
          startTraining();
        }
      });
    });

    renderAlgorithmParametersUI(dynamicParamsContainer, selectedAlgo);
  }

  if (currentDataset) {
    updateTrainingPageDatasetPreview(currentDataset);
    renderMultipleAlgorithmRecommendations(currentDataset);
  }

  // Auto-start training on load
  startTraining();
});
