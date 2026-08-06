// ===================================================================
// INSIDE THE ALGORITHM - Application Controller
// -------------------------------------------------------------------
// Drives the single-page UI (Home / Dataset / Training) using the real
// Flask backend in app.py: dataset generation/upload, profiling +
// recommendations, preprocessing, and a live Socket.IO training stream
// (see static/js/backend.js). All ML itself happens server-side in
// ml/*.py - nothing in this file computes a model.
// ===================================================================

import {
  fetchTasks,
  generateDataset,
  uploadDataset,
  fetchProfile,
  preprocessDataset,
  askTutor,
  getSocket,
  emitStartTraining,
  emitStopTraining,
} from './backend.js';

import { renderAlgorithmParamsUI, getAlgorithmParamsFromUI } from './paramsUI.js';

document.addEventListener('DOMContentLoaded', () => {
  if (window.lucide) window.lucide.createIcons();

  // -----------------------------------------------------------------
  // State
  // -----------------------------------------------------------------
  let tasksData = {};                 // { task: [{value, label}, ...] } from /api/tasks
  let currentDatasetId = null;
  let currentColumns = [];
  let currentTotalRows = 0;
  let currentTask = null;             // 'classification' | 'regression' | 'clustering' | 'neural-network' | null (CSV upload)
  let currentTargetCol = 'target';
  let currentProblemType = null;      // 'binary_classification' | 'multiclass_classification' | 'regression' | 'clustering'
  let currentProblemInfo = null;
  let currentProfile = null;
  let currentRecommendations = [];
  let currentPlotPoints = null;       // from the preprocess response - used to overlay real points on the boundary/curve plot
  let isPreprocessed = false;
  let selectedAlgo = null;

  let isTrainingActive = false;       // a run is currently in flight on the server
  let socketListenersAttached = false;
  let allFrames = [];                 // every training_progress frame received for the current run
  let playIndex = 0;                  // how many frames have been rendered so far
  let trainingFinished = false;
  let isPlaying = true;
  let animSpeedMultiplier = 1.0;
  let tickerTimer = null;

  const TASK_LABELS = {
    classification: 'Classification',
    regression: 'Regression',
    clustering: 'Clustering',
    'neural-network': 'Neural Network',
  };

  const PROBLEM_TYPE_LABELS = {
    binary_classification: 'Binary Classification',
    multiclass_classification: 'Multiclass Classification',
    regression: 'Regression',
    clustering: 'Clustering',
  };

  const METRIC_SERIES_CONFIG = {
    classification: [
      { key: 'train_loss', label: 'Train Loss', color: '#06b6d4' },
      { key: 'train_accuracy', label: 'Train Accuracy', color: '#818cf8' },
      { key: 'test_accuracy', label: 'Test Accuracy', color: '#34d399' },
    ],
    regression: [
      { key: 'train_loss', label: 'Train Loss (MSE)', color: '#06b6d4' },
      { key: 'test_loss', label: 'Test Loss (MSE)', color: '#818cf8' },
    ],
    kmeans: [
      { key: 'inertia', label: 'Inertia', color: '#06b6d4' },
      { key: 'centroid_shift', label: 'Centroid Shift', color: '#818cf8' },
    ],
    dbscan: [
      { key: 'noise_fraction', label: 'Noise Fraction', color: '#06b6d4' },
      { key: 'clusters_found', label: 'Clusters Found', color: '#818cf8' },
    ],
  };

  const PALETTE = ['#06b6d4', '#818cf8', '#34d399', '#f472b6', '#fbbf24', '#f87171'];

  // -----------------------------------------------------------------
  // DOM Elements
  // -----------------------------------------------------------------
  const sidebar = document.getElementById('sidebar');
  const sidebarOverlay = document.getElementById('sidebarOverlay');
  const openSidebarBtn = document.getElementById('openSidebarBtn');
  const closeSidebarBtn = document.getElementById('closeSidebarBtn');
  const activePageBadgeText = document.getElementById('activePageBadgeText');
  const logoHomeBtn = document.getElementById('logoHomeBtn');

  const viewHome = document.getElementById('view-home');
  const viewDataset = document.getElementById('view-dataset');
  const viewTraining = document.getElementById('view-training');

  const heroDatasetBtn = document.getElementById('heroDatasetBtn');
  const btnProceedToTraining = document.getElementById('btnProceedToTraining');
  const btnNextToTraining = document.getElementById('btnNextToTraining');

  // Dataset controls
  const datasetTypeSelect = document.getElementById('datasetTypeSelect');
  const datasetSubSelect = document.getElementById('datasetSubSelect');
  const sampleRange = document.getElementById('sampleRange');
  const sampleVal = document.getElementById('sampleVal');
  const noiseRange = document.getElementById('noiseRange');
  const noiseVal = document.getElementById('noiseVal');
  const btnGenerateDataset = document.getElementById('btnGenerateDataset');
  const csvFileInput = document.getElementById('csvFileInput');
  const csvFileInputTab = document.getElementById('csvFileInputTab');
  const tabGenerateDataset = document.getElementById('tabGenerateDataset');
  const tabUploadCSV = document.getElementById('tabUploadCSV');
  const generateParamsContainer = document.getElementById('generateParamsContainer');
  const uploadParamsContainer = document.getElementById('uploadParamsContainer');
  const datasetAiAnalysisText = document.getElementById('datasetAiAnalysisText');

  // Preprocessing controls
  const prepManualModeBtn = document.getElementById('prepManualModeBtn');
  const prepAutoModeBtn = document.getElementById('prepAutoModeBtn');
  const prepAutoNotice = document.getElementById('prepAutoNotice');
  const prepAutoNoticeText = document.getElementById('prepAutoNoticeText');
  const prepControlsGrid = document.getElementById('prepControlsGrid');
  const manualPrepActions = document.getElementById('manualPrepActions');
  const prepScalingSelect = document.getElementById('prepScalingSelect');
  const prepMissingSelect = document.getElementById('prepMissingSelect');
  const prepSplitRange = document.getElementById('prepSplitRange');
  const prepSplitVal = document.getElementById('prepSplitVal');
  const prepEncodingSelect = document.getElementById('prepEncodingSelect');
  const btnApplyPreprocessing = document.getElementById('btnApplyPreprocessing');
  const preprocessingStatusBadge = document.getElementById('preprocessingStatusBadge');
  const preprocessingSummaryNote = document.getElementById('preprocessingSummaryNote');

  // Training controls
  const dynamicParamsContainer = document.getElementById('dynamicParamsContainer');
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
  const tutorQuestionInput = document.getElementById('tutorQuestionInput');
  const btnAskTutor = document.getElementById('btnAskTutor');
  const tutorAnswerText = document.getElementById('tutorAnswerText');

  // -----------------------------------------------------------------
  // Navigation & Sidebar
  // -----------------------------------------------------------------
  function switchTab(tabId) {
    if (viewHome) viewHome.classList.add('hidden');
    if (viewDataset) viewDataset.classList.add('hidden');
    if (viewTraining) viewTraining.classList.add('hidden');

    if (tabId === 'home') {
      if (viewHome) viewHome.classList.remove('hidden');
      if (activePageBadgeText) activePageBadgeText.textContent = 'Home';
    } else if (tabId === 'dataset') {
      if (viewDataset) viewDataset.classList.remove('hidden');
      if (activePageBadgeText) activePageBadgeText.textContent = 'Dataset Analysis';
      if (!currentDatasetId) generateDefaultDataset();
    } else if (tabId === 'training') {
      if (viewTraining) viewTraining.classList.remove('hidden');
      if (activePageBadgeText) activePageBadgeText.textContent = 'Watch Algorithm Learn';
      if (!currentDatasetId) {
        generateDefaultDataset().then(() => {
          if (allFrames.length === 0 && !isTrainingActive) startTrainingRun();
        });
      } else if (allFrames.length === 0 && !isTrainingActive) {
        startTrainingRun();
      }
    }

    document.querySelectorAll('.nav-item').forEach((btn) => {
      const target = btn.getAttribute('data-nav-target');
      btn.className = target === tabId
        ? 'nav-item w-full flex items-center justify-between px-3.5 py-3 rounded-xl text-xs transition-all cursor-pointer bg-gradient-to-r from-cyan-500/20 to-indigo-500/20 text-cyan-300 border border-cyan-500/40 font-semibold'
        : 'nav-item w-full flex items-center justify-between px-3.5 py-3 rounded-xl text-xs transition-all cursor-pointer text-slate-300 hover:bg-slate-800/60 hover:text-slate-100';
    });

    closeSidebar();
  }

  function openSidebar() {
    if (sidebar) sidebar.classList.remove('-translate-x-full');
    if (sidebarOverlay) sidebarOverlay.classList.remove('hidden');
  }
  function closeSidebar() {
    if (sidebar) sidebar.classList.add('-translate-x-full');
    if (sidebarOverlay) sidebarOverlay.classList.add('hidden');
  }

  if (openSidebarBtn) openSidebarBtn.addEventListener('click', openSidebar);
  if (closeSidebarBtn) closeSidebarBtn.addEventListener('click', closeSidebar);
  if (sidebarOverlay) sidebarOverlay.addEventListener('click', closeSidebar);
  if (logoHomeBtn) logoHomeBtn.addEventListener('click', () => switchTab('home'));

  document.querySelectorAll('.nav-item').forEach((btn) => {
    btn.addEventListener('click', () => switchTab(btn.getAttribute('data-nav-target')));
  });

  if (heroDatasetBtn) heroDatasetBtn.addEventListener('click', () => switchTab('dataset'));
  if (btnProceedToTraining) btnProceedToTraining.addEventListener('click', () => switchTab('training'));
  if (btnNextToTraining) btnNextToTraining.addEventListener('click', () => switchTab('training'));

  // -----------------------------------------------------------------
  // Typing Effect (cosmetic, unchanged)
  // -----------------------------------------------------------------
  const typingTexts = [
    'See How Machine Learning Learns.',
    'Watch Algorithms Learn in Real Time.',
    'Understand the Black Box.',
    'Experiment. Visualize. Understand.',
  ];
  let textIndex = 0;
  let displayText = '';
  let isDeleting = false;

  function tickTyping() {
    const currentFullText = typingTexts[textIndex];
    const typingElem = document.getElementById('typingText');
    if (!typingElem) return;

    if (!isDeleting && displayText.length < currentFullText.length) {
      displayText = currentFullText.substring(0, displayText.length + 1);
      typingElem.textContent = displayText;
      setTimeout(tickTyping, 50);
    } else if (!isDeleting && displayText.length === currentFullText.length) {
      setTimeout(() => { isDeleting = true; tickTyping(); }, 2000);
    } else if (isDeleting && displayText.length > 0) {
      displayText = currentFullText.substring(0, displayText.length - 1);
      typingElem.textContent = displayText;
      setTimeout(tickTyping, 30);
    } else if (isDeleting && displayText.length === 0) {
      isDeleting = false;
      textIndex = (textIndex + 1) % typingTexts.length;
      setTimeout(tickTyping, 200);
    }
  }
  tickTyping();

  // -----------------------------------------------------------------
  // Dataset: task/variant selects, populated from /api/tasks
  // -----------------------------------------------------------------
  async function loadTasksAndPopulate() {
    try {
      tasksData = await fetchTasks();
    } catch (e) {
      console.error('Could not load /api/tasks:', e);
      return;
    }
    if (datasetTypeSelect) {
      datasetTypeSelect.innerHTML = Object.keys(tasksData)
        .map((t) => `<option value="${t}">${TASK_LABELS[t] || t}</option>`)
        .join('');
    }
    updateSubSelectOptions(datasetTypeSelect ? datasetTypeSelect.value : 'classification');
  }

  function updateSubSelectOptions(type) {
    if (!datasetSubSelect) return;
    const opts = tasksData[type] || [];
    datasetSubSelect.innerHTML = opts.map((o) => `<option value="${o.value}">${o.label}</option>`).join('');
  }

  if (datasetTypeSelect) {
    datasetTypeSelect.addEventListener('change', (e) => {
      updateSubSelectOptions(e.target.value);
      generateDefaultDataset();
    });
  }
  if (datasetSubSelect) {
    datasetSubSelect.addEventListener('change', () => generateDefaultDataset());
  }
  if (sampleRange && sampleVal) {
    sampleRange.addEventListener('input', (e) => { sampleVal.textContent = e.target.value; });
  }
  if (noiseRange && noiseVal) {
    noiseRange.addEventListener('input', (e) => { noiseVal.textContent = parseFloat(e.target.value).toFixed(2); });
  }
  if (btnGenerateDataset) btnGenerateDataset.addEventListener('click', generateDefaultDataset);

  if (tabGenerateDataset && tabUploadCSV) {
    tabGenerateDataset.addEventListener('click', () => {
      tabGenerateDataset.className = 'px-3 py-1.5 rounded-lg text-xs font-mono font-bold transition-all bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 shadow-sm flex items-center gap-1.5 cursor-pointer';
      tabUploadCSV.className = 'px-3 py-1.5 rounded-lg text-xs font-mono font-bold transition-all bg-slate-800/80 hover:bg-slate-700 text-slate-400 hover:text-slate-200 border border-slate-700 cursor-pointer flex items-center gap-1.5';
      if (generateParamsContainer) generateParamsContainer.classList.remove('hidden');
      if (uploadParamsContainer) uploadParamsContainer.classList.add('hidden');
    });
    tabUploadCSV.addEventListener('click', () => {
      tabUploadCSV.className = 'px-3 py-1.5 rounded-lg text-xs font-mono font-bold transition-all bg-indigo-500/20 text-indigo-300 border border-indigo-500/40 shadow-sm flex items-center gap-1.5 cursor-pointer';
      tabGenerateDataset.className = 'px-3 py-1.5 rounded-lg text-xs font-mono font-bold transition-all bg-slate-800/80 hover:bg-slate-700 text-slate-400 hover:text-slate-200 border border-slate-700 cursor-pointer flex items-center gap-1.5';
      if (uploadParamsContainer) uploadParamsContainer.classList.remove('hidden');
      if (generateParamsContainer) generateParamsContainer.classList.add('hidden');
    });
  }

  // -----------------------------------------------------------------
  // Dataset generation / upload -> backend
  // -----------------------------------------------------------------
  async function generateDefaultDataset() {
    const task = datasetTypeSelect ? datasetTypeSelect.value : 'classification';
    const variant = datasetSubSelect ? datasetSubSelect.value : '2';
    const nSamples = sampleRange ? parseInt(sampleRange.value, 10) : 200;
    const noise = noiseRange ? parseFloat(noiseRange.value) : 0.2;

    stopActiveTrainingIfAny();
    try {
      const data = await generateDataset({ task, variant, n_samples: nSamples, noise, seed: 42 });
      await onDatasetReady(data);
    } catch (e) {
      alert(`Failed to generate dataset: ${e.message}`);
    }
  }

  async function handleCsvUpload(file) {
    if (!file) return;
    stopActiveTrainingIfAny();
    try {
      const data = await uploadDataset(file);
      await onDatasetReady(data);
    } catch (e) {
      alert(`Upload failed: ${e.message}`);
    }
  }
  if (csvFileInput) csvFileInput.addEventListener('change', (e) => handleCsvUpload(e.target.files[0]));
  if (csvFileInputTab) csvFileInputTab.addEventListener('change', (e) => handleCsvUpload(e.target.files[0]));

  async function onDatasetReady(data) {
    currentDatasetId = data.dataset_id;
    currentColumns = data.columns;
    currentTotalRows = data.n_rows;
    currentTask = data.task || null;
    currentProblemType = data.problem_type || null;
    currentTargetCol = 'target';
    currentPlotPoints = null;
    isPreprocessed = false;
    selectedAlgo = null;

    resetTrainingPlaybackState();
    renderDatasetTablePreview(currentColumns, data.preview, currentTotalRows, currentTargetCol);
    updateDatasetMeta();

    if (datasetAiAnalysisText) datasetAiAnalysisText.textContent = 'Analyzing dataset…';
    await loadProfileAndRecommendations();
    await runDefaultPreprocessing();
  }

  function renderDatasetTablePreview(columns, preview, nRows, targetCol) {
    const header = document.getElementById('datasetTableHeader');
    const body = document.getElementById('datasetTableBody');
    const statsBadge = document.getElementById('datasetStatsBadge');
    if (statsBadge) statsBadge.textContent = `${nRows} Samples Generated`;
    if (!header || !body || !preview) return;

    header.innerHTML = `<tr>${['#', ...columns].map((c) => `<th class="px-3.5 py-2.5">${c}</th>`).join('')}</tr>`;

    body.innerHTML = preview
      .map((row, idx) => {
        const cells = columns
          .map((c) => {
            const v = row[c];
            const display = typeof v === 'number' ? (Number.isInteger(v) ? v : v.toFixed(3)) : v;
            if (c === targetCol) {
              return `<td class="px-3.5 py-2"><span class="px-2 py-0.5 rounded-md text-[10px] font-bold border bg-cyan-500/10 text-cyan-300 border-cyan-500/30">${display}</span></td>`;
            }
            return `<td class="px-3.5 py-2 font-mono text-cyan-200">${display}</td>`;
          })
          .join('');
        return `<tr class="hover:bg-slate-800/40 transition-colors"><td class="px-3.5 py-2 text-slate-500">${idx + 1}</td>${cells}</tr>`;
      })
      .join('');
  }

  function updateDatasetMeta() {
    const metaTaskType = document.getElementById('metaTaskType');
    const metaFeatures = document.getElementById('metaFeatures');
    const metaTotalRows = document.getElementById('metaTotalRows');
    if (metaTaskType) {
      metaTaskType.textContent = (PROBLEM_TYPE_LABELS[currentProblemType] || currentTask || 'Unknown').toUpperCase();
    }
    if (metaFeatures) {
      const features = currentColumns.filter((c) => c !== currentTargetCol);
      metaFeatures.textContent = features.length ? features.join(', ') : '—';
    }
    if (metaTotalRows) metaTotalRows.textContent = `${currentTotalRows} Samples`;
  }

  // -----------------------------------------------------------------
  // AI Analysis: profile + recommendations
  // -----------------------------------------------------------------
  async function loadProfileAndRecommendations() {
    try {
      const res = await fetchProfile(currentDatasetId, currentTask ? currentTargetCol : null);
      currentProfile = res.profile;
      currentProblemInfo = res.problem;
      currentProblemType = res.problem.problem_type;
      currentRecommendations = res.recommendations || [];
      currentTargetCol = res.profile.target_column;
      updateDatasetMeta();
      updateAiAnalysisText();
      renderRecommendationCards();
    } catch (e) {
      if (datasetAiAnalysisText) datasetAiAnalysisText.textContent = `Could not analyze dataset: ${e.message}`;
      console.error(e);
    }
  }

  function updateAiAnalysisText() {
    if (!datasetAiAnalysisText) return;
    const parts = [];
    if (currentProblemInfo && currentProblemInfo.reason) parts.push(currentProblemInfo.reason);

    if (currentProfile && currentProfile.class_balance && !currentProfile.class_balance.is_balanced) {
      parts.push('Classes look imbalanced — check precision/recall per class, not just accuracy.');
    }
    if (currentProfile && currentProfile.separability && currentProfile.separability.checked) {
      const s = currentProfile.separability;
      parts.push(
        s.likely_linearly_separable
          ? `A quick linear probe reached ${(s.linear_probe_accuracy * 100).toFixed(0)}% accuracy — the classes look close to linearly separable.`
          : `A quick linear probe only reached ${(s.linear_probe_accuracy * 100).toFixed(0)}% accuracy — a straight-line boundary would underfit this data.`
      );
    }
    if (currentProfile && currentProfile.curvature && currentProfile.curvature.checked) {
      const c = currentProfile.curvature;
      parts.push(
        c.looks_nonlinear
          ? `A degree-2 fit (R²=${c.r2_polynomial}) beats a plain linear fit (R²=${c.r2_linear}) — this relationship is curved.`
          : `A plain linear fit already reaches R²=${c.r2_linear} — a good, simple baseline.`
      );
    }
    if (currentRecommendations.length) {
      const top = currentRecommendations[0];
      parts.push(`Top recommendation: ${top.label} — ${top.reason}`);
    }
    datasetAiAnalysisText.textContent = parts.join(' ') || 'No additional analysis available for this dataset.';
  }

  function renderRecommendationCards() {
    const container = document.getElementById('trainingRecContainer');
    if (!container || !currentRecommendations.length) return;

    if (!selectedAlgo || !currentRecommendations.some((r) => r.algorithm === selectedAlgo)) {
      selectedAlgo = currentRecommendations[0].algorithm;
    }

    container.innerHTML = currentRecommendations
      .map((rec, i) => {
        const isSelected = rec.algorithm === selectedAlgo;
        const topBadge = i === 0
          ? '<span class="px-2 py-0.5 rounded text-[9px] font-bold bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 uppercase">Top Choice</span>'
          : '';
        const cardBorder = isSelected
          ? 'border-cyan-400 bg-cyan-950/40 shadow-md shadow-cyan-500/20 ring-1 ring-cyan-400/50'
          : 'border-slate-800/90 bg-slate-950/70 hover:border-cyan-500/30';
        const btnClass = isSelected
          ? 'bg-cyan-500 text-slate-950 font-bold border-cyan-400 shadow-sm'
          : 'bg-cyan-500/20 hover:bg-cyan-500/30 text-cyan-300 border-cyan-500/40 font-bold';
        const btnText = isSelected ? 'Selected ✓' : 'Select';
        const matchPct = Math.round((rec.score || 0) * 100);

        return `
          <div data-rec-algo="${rec.algorithm}" class="recAlgoCard p-3 rounded-xl border ${cardBorder} space-y-1.5 transition-all cursor-pointer">
            <div class="flex items-center justify-between">
              <div class="flex items-center gap-1.5">
                <span class="text-xs font-bold ${isSelected ? 'text-cyan-200 font-mono' : 'text-slate-100'}">${rec.label}</span>
                ${topBadge}
              </div>
              <span class="px-2 py-0.5 rounded-full bg-cyan-500/10 text-cyan-300 border border-cyan-500/30 text-[10px] font-bold">
                ${matchPct}% Match
              </span>
            </div>
            <p class="text-[11px] text-slate-400 font-sans leading-snug">${rec.reason}</p>
            <div class="pt-1 flex justify-end">
              <button type="button" data-rec-algo="${rec.algorithm}" class="btnSelectRecAlgo px-3 py-1 rounded-lg border text-[10px] font-mono transition-all cursor-pointer flex items-center gap-1.5 ${btnClass}">
                <span>${btnText}</span>
                <i data-lucide="${isSelected ? 'check' : 'chevron-right'}" class="w-3.5 h-3.5"></i>
              </button>
            </div>
          </div>`;
      })
      .join('');

    if (window.lucide) window.lucide.createIcons();

    container.querySelectorAll('.recAlgoCard').forEach((card) => {
      card.addEventListener('click', () => {
        const algo = card.getAttribute('data-rec-algo');
        if (!algo) return;
        selectedAlgo = algo;
        renderRecommendationCards();
        renderAlgorithmParamsUI(dynamicParamsContainer, selectedAlgo);
        switchTab('training');
        startTrainingRun();
      });
    });

    renderAlgorithmParamsUI(dynamicParamsContainer, selectedAlgo);
  }

  // -----------------------------------------------------------------
  // Preprocessing
  // -----------------------------------------------------------------
  let currentPrepMode = 'manual';

  if (prepManualModeBtn && prepAutoModeBtn) {
    prepManualModeBtn.addEventListener('click', () => {
      currentPrepMode = 'manual';
      prepManualModeBtn.className = 'px-3.5 py-1.5 rounded-lg font-bold transition-all bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 cursor-pointer flex items-center gap-1.5 shadow-sm';
      prepAutoModeBtn.className = 'px-3.5 py-1.5 rounded-lg font-bold transition-all text-slate-400 hover:text-slate-200 border border-transparent hover:border-slate-700 cursor-pointer flex items-center gap-1.5';
      if (prepAutoNotice) prepAutoNotice.classList.add('hidden');
      if (prepControlsGrid) prepControlsGrid.classList.remove('hidden');
      if (manualPrepActions) manualPrepActions.classList.remove('hidden');
      if (preprocessingStatusBadge) {
        preprocessingStatusBadge.textContent = 'Manual Mode';
        preprocessingStatusBadge.className = 'text-[10px] px-2.5 py-0.5 rounded-full bg-slate-800 text-slate-400 border border-slate-700';
      }
    });

    prepAutoModeBtn.addEventListener('click', () => {
      currentPrepMode = 'automate';
      prepAutoModeBtn.className = 'px-3.5 py-1.5 rounded-lg font-bold transition-all bg-indigo-500/20 text-indigo-300 border border-indigo-500/40 cursor-pointer flex items-center gap-1.5 shadow-sm';
      prepManualModeBtn.className = 'px-3.5 py-1.5 rounded-lg font-bold transition-all text-slate-400 hover:text-slate-200 border border-transparent hover:border-slate-700 cursor-pointer flex items-center gap-1.5';
      if (prepAutoNotice) prepAutoNotice.classList.remove('hidden');
      if (prepControlsGrid) prepControlsGrid.classList.add('hidden');
      if (manualPrepActions) manualPrepActions.classList.add('hidden');
      applyPreprocessing('auto', {});
    });
  }

  if (prepSplitRange && prepSplitVal) {
    prepSplitRange.addEventListener('input', () => {
      prepSplitVal.textContent = `${prepSplitRange.value}% Train / ${100 - prepSplitRange.value}% Test`;
    });
  }

  if (btnApplyPreprocessing) {
    btnApplyPreprocessing.addEventListener('click', () => {
      applyPreprocessing('manual', {
        scaling: prepScalingSelect ? prepScalingSelect.value : 'standard',
        missing: prepMissingSelect ? prepMissingSelect.value : 'median',
        encoding: prepEncodingSelect ? prepEncodingSelect.value : 'label',
        test_size: prepSplitRange ? (100 - parseFloat(prepSplitRange.value)) / 100 : 0.2,
      });
    });
  }

  async function runDefaultPreprocessing() {
    await applyPreprocessing('manual', {
      scaling: prepScalingSelect ? prepScalingSelect.value : 'standard',
      missing: prepMissingSelect ? prepMissingSelect.value : 'median',
      encoding: prepEncodingSelect ? prepEncodingSelect.value : 'label',
      test_size: prepSplitRange ? (100 - parseFloat(prepSplitRange.value)) / 100 : 0.2,
    });
  }

  async function applyPreprocessing(mode, options) {
    if (!currentDatasetId) return;
    try {
      const res = await preprocessDataset(currentDatasetId, { mode, target_col: currentTargetCol, ...options });
      isPreprocessed = true;
      currentPlotPoints = res.plot_points;

      if (preprocessingStatusBadge) {
        if (mode === 'auto') {
          preprocessingStatusBadge.textContent = 'Automated Pipeline Applied ✓';
          preprocessingStatusBadge.className = 'text-[10px] px-2.5 py-0.5 rounded-full bg-indigo-500/20 text-indigo-300 border border-indigo-500/40 font-bold';
        } else {
          preprocessingStatusBadge.textContent = 'Manual Preprocessed ✓';
          preprocessingStatusBadge.className = 'text-[10px] px-2.5 py-0.5 rounded-full bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 font-bold';
        }
      }
      if (mode === 'auto' && prepAutoNoticeText && res.log) {
        prepAutoNoticeText.innerHTML = res.log.map((line) => `<div>• ${escapeHtml(line)}</div>`).join('');
      }
      if (preprocessingSummaryNote) {
        preprocessingSummaryNote.textContent = `${res.n_train} train / ${res.n_test} test rows`;
      }
    } catch (e) {
      alert(`Preprocessing failed: ${e.message}`);
    }
  }

  function escapeHtml(str) {
    return String(str).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  // -----------------------------------------------------------------
  // Training: speed controls
  // -----------------------------------------------------------------
  function setSpeedMultiplier(speed) {
    animSpeedMultiplier = parseFloat(speed);
    if (speedDisplayVal) speedDisplayVal.textContent = `${animSpeedMultiplier}x`;
    if (speedSlider) speedSlider.value = animSpeedMultiplier;
    btnSpeedList.forEach((btn) => {
      const btnSpeed = parseFloat(btn.getAttribute('data-speed'));
      btn.className = btnSpeed === animSpeedMultiplier
        ? 'btn-speed py-1 text-[11px] font-bold rounded-lg bg-cyan-500 text-slate-950 font-extrabold shadow-sm shadow-cyan-500/30 transition-all cursor-pointer'
        : 'btn-speed py-1 text-[11px] font-bold rounded-lg bg-slate-800 text-slate-400 hover:text-slate-200 hover:bg-slate-700 transition-all cursor-pointer';
    });
    if (isPlaying) startTicker();
  }
  btnSpeedList.forEach((btn) => btn.addEventListener('click', () => setSpeedMultiplier(btn.getAttribute('data-speed'))));
  if (speedSlider) speedSlider.addEventListener('input', (e) => setSpeedMultiplier(e.target.value));

  // -----------------------------------------------------------------
  // Training: real run over Socket.IO
  // -----------------------------------------------------------------
  function ensureSocketListeners() {
    if (socketListenersAttached) return;
    socketListenersAttached = true;
    const socket = getSocket();

    socket.on('training_progress', (payload) => {
      if (payload.dataset_id !== currentDatasetId) return;
      allFrames.push(payload);
    });

    socket.on('training_complete', (payload) => {
      if (payload.dataset_id !== currentDatasetId) return;
      trainingFinished = true;
      isTrainingActive = false;
      setTrainButtonEnabled(true);
    });

    socket.on('training_error', (payload) => {
      if (payload.dataset_id !== currentDatasetId) return;
      trainingFinished = true;
      isTrainingActive = false;
      setTrainButtonEnabled(true);
      if (aiTrainingExplanation) aiTrainingExplanation.textContent = `Training error: ${payload.error}`;
    });
  }

  function setTrainButtonEnabled(enabled) {
    if (!btnTrain) return;
    btnTrain.disabled = !enabled;
    btnTrain.classList.toggle('opacity-60', !enabled);
    btnTrain.classList.toggle('cursor-not-allowed', !enabled);
  }

  function stopActiveTrainingIfAny() {
    if (isTrainingActive && currentDatasetId) emitStopTraining(currentDatasetId);
    isTrainingActive = false;
  }

  function resetTrainingPlaybackState() {
    allFrames = [];
    playIndex = 0;
    isPlaying = true;
    trainingFinished = false;
    if (playPauseText) playPauseText.textContent = 'Pause';
    if (epochBadge) epochBadge.textContent = 'Epoch: 0';
    if (lossValBadge) lossValBadge.textContent = 'Loss: --';
    clearPlots();
  }

  function clearPlots() {
    ['boundaryPlot', 'lossPlot'].forEach((id) => {
      const el = document.getElementById(id);
      if (!el) return;
      if (window.Plotly) {
        try { window.Plotly.purge(el); } catch (_) { /* nothing plotted yet */ }
      }
      el.innerHTML = '';
    });
  }

  function startTrainingRun() {
    if (!currentDatasetId || isTrainingActive) return;
    if (!isPreprocessed) {
      runDefaultPreprocessing().then(startTrainingRun);
      return;
    }

    let algorithm = selectedAlgo;
    if (currentTask === 'neural-network') algorithm = 'neural_net';
    if (!algorithm) {
      algorithm = currentRecommendations[0]
        ? currentRecommendations[0].algorithm
        : currentProblemType === 'clustering'
          ? 'kmeans'
          : currentProblemType === 'regression'
            ? 'linear_regression'
            : 'logistic_regression';
    }
    selectedAlgo = algorithm;

    resetTrainingPlaybackState();
    renderAlgorithmParamsUI(dynamicParamsContainer, algorithm);
    const params = getAlgorithmParamsFromUI(dynamicParamsContainer, algorithm);
    updateTrainingExplanation(algorithm);

    isTrainingActive = true;
    setTrainButtonEnabled(false);
    ensureSocketListeners();
    try {
      emitStartTraining(currentDatasetId, algorithm, params);
    } catch (e) {
      isTrainingActive = false;
      setTrainButtonEnabled(true);
      if (aiTrainingExplanation) aiTrainingExplanation.textContent = `Could not start training: ${e.message}`;
      return;
    }
    startTicker();
  }

  function updateTrainingExplanation(algorithm) {
    if (!aiTrainingExplanation) return;
    const rec = currentRecommendations.find((r) => r.algorithm === algorithm);
    aiTrainingExplanation.textContent = rec
      ? `${rec.label}: ${rec.reason}`
      : 'Training in progress — watch the boundary and metrics update live as the model learns.';
  }

  if (btnTrain) btnTrain.addEventListener('click', startTrainingRun);

  if (btnPlayPause) {
    btnPlayPause.addEventListener('click', () => {
      if (isPlaying) {
        isPlaying = false;
        if (playPauseText) playPauseText.textContent = 'Play';
      } else {
        if (playIndex >= allFrames.length && trainingFinished) playIndex = 0; // replay from the start
        isPlaying = true;
        if (playPauseText) playPauseText.textContent = 'Pause';
      }
    });
  }

  if (btnReset) {
    btnReset.addEventListener('click', () => {
      stopActiveTrainingIfAny();
      resetTrainingPlaybackState();
      isPlaying = false;
      if (playPauseText) playPauseText.textContent = 'Play';
    });
  }

  // -----------------------------------------------------------------
  // Playback ticker: consumes frames from allFrames at the chosen speed
  // -----------------------------------------------------------------
  function startTicker() {
    if (tickerTimer) clearInterval(tickerTimer);
    const intervalMs = Math.max(20, Math.round(150 / animSpeedMultiplier));
    tickerTimer = setInterval(tick, intervalMs);
  }

  function tick() {
    if (!isPlaying) return;
    if (playIndex < allFrames.length) {
      const frame = allFrames[playIndex];
      playIndex += 1;
      renderFrame(frame);
    } else if (trainingFinished) {
      isPlaying = false;
      if (playPauseText) playPauseText.textContent = 'Replay';
    }
  }

  function getMetricSeriesConfig() {
    if (currentProblemType === 'clustering') {
      return selectedAlgo === 'dbscan' ? METRIC_SERIES_CONFIG.dbscan : METRIC_SERIES_CONFIG.kmeans;
    }
    if (currentProblemType === 'regression') return METRIC_SERIES_CONFIG.regression;
    return METRIC_SERIES_CONFIG.classification;
  }

  function renderFrame(frame) {
    if (epochBadge) {
      epochBadge.textContent = `Epoch: ${frame.epoch}${frame.total_epochs ? ' / ' + frame.total_epochs : ''}`;
    }
    if (lossValBadge && frame.metrics) {
      const config = getMetricSeriesConfig();
      const primary = config.find((c) => frame.metrics[c.key] !== undefined);
      if (primary) {
        lossValBadge.textContent = `${primary.label}: ${Number(frame.metrics[primary.key]).toFixed(4)}`;
      }
    }
    renderSpatialPlot(frame);
    renderMetricsPlot(allFrames.slice(0, playIndex));
  }

  function darkLayout(extra) {
    return Object.assign(
      {
        paper_bgcolor: 'transparent',
        plot_bgcolor: 'transparent',
        margin: { l: 40, r: 20, t: 20, b: 40 },
        xaxis: { gridcolor: '#1e293b', color: '#94a3b8' },
        yaxis: { gridcolor: '#1e293b', color: '#94a3b8' },
        legend: { font: { color: '#cbd5e1' } },
        showlegend: true,
      },
      extra || {}
    );
  }

  function showFallbackMessage(container, message) {
    if (window.Plotly) { try { window.Plotly.purge(container); } catch (_) { /* noop */ } }
    container.innerHTML = `<div class="w-full h-full flex items-center justify-center text-center text-slate-500 text-xs font-sans px-6">${message}</div>`;
  }

  function renderSpatialPlot(frame) {
    const container = document.getElementById('boundaryPlot');
    if (!container || !window.Plotly) return;

    // ---- clustering: server sends the full scatter every frame ----
    if (currentProblemType === 'clustering') {
      if (!frame.clusters) { showFallbackMessage(container, 'Waiting for clustering data…'); return; }
      const { labels, centroids, x, y } = frame.clusters;
      const traces = [{
        x, y, mode: 'markers', type: 'scatter', name: 'Points',
        marker: { color: labels, colorscale: 'Viridis', size: 6 },
      }];
      if (centroids && centroids.length) {
        traces.push({
          x: centroids.map((c) => c[0]), y: centroids.map((c) => c[1]),
          mode: 'markers', type: 'scatter', name: 'Centroids',
          marker: { color: '#f43f5e', size: 14, symbol: 'x' },
        });
      }
      window.Plotly.newPlot(container, traces, darkLayout(), { responsive: true, displayModeBar: false });
      return;
    }

    // ---- classification: contour boundary + real points + current batch ----
    if (frame.boundary) {
      const { x, y, z } = frame.boundary;
      const traces = [{
        x, y, z, type: 'contour', showscale: false, hoverinfo: 'skip',
        contours: { coloring: 'fill' }, line: { width: 0 },
        colorscale: [[0, 'rgba(6,182,212,0.22)'], [1, 'rgba(129,140,248,0.22)']],
      }];
      if (currentPlotPoints && currentPlotPoints.kind === '2d') {
        const classes = [...new Set(currentPlotPoints.labels)];
        classes.forEach((cls, i) => {
          const idxs = [];
          currentPlotPoints.labels.forEach((l, idx) => { if (l === cls) idxs.push(idx); });
          traces.push({
            x: idxs.map((idx) => currentPlotPoints.x[idx]),
            y: idxs.map((idx) => currentPlotPoints.y[idx]),
            mode: 'markers', type: 'scatter', name: `Class ${cls}`,
            marker: { color: PALETTE[i % PALETTE.length], size: 6 },
          });
        });
      }
      if (frame.current_batch && frame.current_batch.x && frame.current_batch.y) {
        traces.push({
          x: frame.current_batch.x, y: frame.current_batch.y,
          mode: 'markers', type: 'scatter', name: 'Currently Training',
          marker: { color: '#fbbf24', size: 10, line: { color: '#fff', width: 1 } },
        });
      }
      window.Plotly.newPlot(container, traces, darkLayout(), { responsive: true, displayModeBar: false });
      return;
    }

    // ---- regression: fitted curve + real points (1 feature only) ----
    if (frame.curve) {
      const traces = [];
      if (currentPlotPoints && currentPlotPoints.kind === '1d') {
        traces.push({
          x: currentPlotPoints.x, y: currentPlotPoints.y,
          mode: 'markers', type: 'scatter', name: 'Data',
          marker: { color: '#38bdf8', size: 6 },
        });
      }
      traces.push({
        x: frame.curve.x, y: frame.curve.y,
        mode: 'lines', type: 'scatter', name: 'Model Fit',
        line: { color: '#f472b6', width: 3 },
      });
      window.Plotly.newPlot(container, traces, darkLayout(), { responsive: true, displayModeBar: false });
      return;
    }

    showFallbackMessage(
      container,
      'Decision boundary / fit line is only visualized for 1-2 feature datasets. Watch the metrics chart below for training progress on this higher-dimensional dataset.'
    );
  }

  function renderMetricsPlot(framesSoFar) {
    const container = document.getElementById('lossPlot');
    if (!container || !window.Plotly) return;
    if (!framesSoFar.length) return;

    const config = getMetricSeriesConfig();
    const traces = config
      .filter((c) => framesSoFar.some((f) => f.metrics && f.metrics[c.key] !== undefined))
      .map((c) => ({
        x: framesSoFar.map((f) => f.epoch),
        y: framesSoFar.map((f) => (f.metrics ? f.metrics[c.key] : null)),
        mode: 'lines', type: 'scatter', name: c.label,
        line: { color: c.color, width: 2.5 },
      }));

    if (!traces.length) return;
    window.Plotly.newPlot(container, traces, darkLayout({ margin: { l: 30, r: 10, t: 10, b: 30 } }), {
      responsive: true, displayModeBar: false,
    });
  }

  // -----------------------------------------------------------------
  // AI Tutor
  // -----------------------------------------------------------------
  if (btnAskTutor) {
    btnAskTutor.addEventListener('click', async () => {
      if (!currentDatasetId) return;
      const question = (tutorQuestionInput && tutorQuestionInput.value.trim()) || 'What happened in this run?';
      if (tutorAnswerText) tutorAnswerText.textContent = 'Thinking…';
      try {
        const res = await askTutor(currentDatasetId, question);
        if (tutorAnswerText) tutorAnswerText.textContent = res.answer;
      } catch (e) {
        if (tutorAnswerText) tutorAnswerText.textContent = `Error: ${e.message}`;
      }
    });
  }

  // -----------------------------------------------------------------
  // Initial load
  // -----------------------------------------------------------------
  (async () => {
    await loadTasksAndPopulate();
    await generateDefaultDataset();
  })();
  initMLBackgroundCanvas();
});

// =====================================================================
// Decorative animated neural-network background (unchanged, cosmetic only)
// =====================================================================
function initMLBackgroundCanvas() {
  const canvas = document.getElementById('mlBgCanvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  let width = 0;
  let height = 0;

  const mouse = { x: -1000, y: -1000, active: false };
  const parent = canvas.parentElement;

  if (parent) {
    parent.addEventListener('mousemove', (e) => {
      const rect = canvas.getBoundingClientRect();
      mouse.x = e.clientX - rect.left;
      mouse.y = e.clientY - rect.top;
      mouse.active = true;
    });
    parent.addEventListener('mouseleave', () => { mouse.active = false; });
  }

  const colors = [
    { r: 6, g: 182, b: 212 },
    { r: 129, g: 140, b: 248 },
    { r: 56, g: 189, b: 248 },
    { r: 168, g: 85, b: 247 },
  ];

  let nodes = [];
  let signals = [];

  function resize() {
    if (!parent) return;
    width = canvas.width = parent.offsetWidth;
    height = canvas.height = parent.offsetHeight;
    createNodes();
  }

  function createNodes() {
    nodes = [];
    const count = Math.max(35, Math.min(75, Math.floor((width * height) / 16000)));
    for (let i = 0; i < count; i++) {
      const color = colors[Math.floor(Math.random() * colors.length)];
      nodes.push({
        x: Math.random() * width,
        y: Math.random() * height,
        vx: (Math.random() - 0.5) * 0.7,
        vy: (Math.random() - 0.5) * 0.7,
        radius: Math.random() * 2 + 1.5,
        color,
        pulse: Math.random() * Math.PI * 2,
        pulseSpeed: 0.02 + Math.random() * 0.02,
      });
    }
    signals = [];
    for (let s = 0; s < 14; s++) signals.push(createSignal());
  }

  function createSignal() {
    const fromIdx = Math.floor(Math.random() * nodes.length);
    return {
      from: fromIdx,
      to: (fromIdx + 1 + Math.floor(Math.random() * (nodes.length - 1))) % nodes.length,
      progress: Math.random(),
      speed: 0.005 + Math.random() * 0.008,
      color: colors[Math.floor(Math.random() * colors.length)],
    };
  }

  function draw() {
    ctx.clearRect(0, 0, width, height);

    for (let i = 0; i < nodes.length; i++) {
      const n = nodes[i];
      n.x += n.vx;
      n.y += n.vy;
      if (n.x < -10) n.x = width + 10;
      if (n.x > width + 10) n.x = -10;
      if (n.y < -10) n.y = height + 10;
      if (n.y > height + 10) n.y = -10;

      if (mouse.active) {
        const dx = mouse.x - n.x;
        const dy = mouse.y - n.y;
        const dist = Math.sqrt(dx * dx + dy * dy);
        if (dist < 180) {
          const force = (180 - dist) / 180;
          n.x += (dx / dist) * force * 0.5;
          n.y += (dy / dist) * force * 0.5;
        }
      }

      n.pulse += n.pulseSpeed;
      const currentRadius = n.radius + Math.sin(n.pulse) * 0.8;

      ctx.beginPath();
      ctx.arc(n.x, n.y, Math.max(1, currentRadius), 0, Math.PI * 2);
      ctx.fillStyle = `rgba(${n.color.r}, ${n.color.g}, ${n.color.b}, 0.75)`;
      ctx.fill();

      ctx.beginPath();
      ctx.arc(n.x, n.y, currentRadius * 2.5, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(${n.color.r}, ${n.color.g}, ${n.color.b}, 0.12)`;
      ctx.fill();
    }

    const maxDist = 130;
    for (let i = 0; i < nodes.length; i++) {
      for (let j = i + 1; j < nodes.length; j++) {
        const n1 = nodes[i];
        const n2 = nodes[j];
        const dx = n2.x - n1.x;
        const dy = n2.y - n1.y;
        const dist = Math.sqrt(dx * dx + dy * dy);
        if (dist < maxDist) {
          const alpha = (1 - dist / maxDist) * 0.22;
          ctx.beginPath();
          ctx.moveTo(n1.x, n1.y);
          ctx.lineTo(n2.x, n2.y);
          ctx.strokeStyle = `rgba(${n1.color.r}, ${n1.color.g}, ${n1.color.b}, ${alpha})`;
          ctx.lineWidth = 1;
          ctx.stroke();
        }
      }
      if (mouse.active) {
        const mdx = mouse.x - nodes[i].x;
        const mdy = mouse.y - nodes[i].y;
        const mdist = Math.sqrt(mdx * mdx + mdy * mdy);
        if (mdist < 160) {
          const mAlpha = (1 - mdist / 160) * 0.45;
          ctx.beginPath();
          ctx.moveTo(nodes[i].x, nodes[i].y);
          ctx.lineTo(mouse.x, mouse.y);
          ctx.strokeStyle = `rgba(6, 182, 212, ${mAlpha})`;
          ctx.lineWidth = 1.2;
          ctx.stroke();
        }
      }
    }

    for (let s = 0; s < signals.length; s++) {
      const sig = signals[s];
      const n1 = nodes[sig.from];
      const n2 = nodes[sig.to];
      if (n1 && n2) {
        sig.progress += sig.speed;
        if (sig.progress >= 1) { signals[s] = createSignal(); continue; }
        const sx = n1.x + (n2.x - n1.x) * sig.progress;
        const sy = n1.y + (n2.y - n1.y) * sig.progress;
        ctx.beginPath();
        ctx.arc(sx, sy, 2, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(${sig.color.r}, ${sig.color.g}, ${sig.color.b}, 0.9)`;
        ctx.shadowColor = `rgba(${sig.color.r}, ${sig.color.g}, ${sig.color.b}, 0.9)`;
        ctx.shadowBlur = 6;
        ctx.fill();
        ctx.shadowBlur = 0;
      }
    }

    requestAnimationFrame(draw);
  }

  window.addEventListener('resize', resize);
  resize();
  draw();
}
