// ===================================================================
// INSIDE THE ALGORITHM - Backend Client
// -------------------------------------------------------------------
// Thin wrapper around the Flask REST API + Socket.IO stream exposed by
// app.py. Nothing here does any ML itself - it only talks to the real
// scikit-learn backend (ml/*.py) and hands back plain JSON.
// ===================================================================

const JSON_HEADERS = { "Content-Type": "application/json" };

async function handleJson(res) {
  let body = {};
  try {
    body = await res.json();
  } catch (_) {
    // non-JSON error page (e.g. a raw 500) - fall through with empty body
  }
  if (!res.ok) {
    throw new Error(body.error || `Request failed (${res.status})`);
  }
  return body;
}

// ---------------- REST: dataset lifecycle ----------------

export async function fetchTasks() {
  const res = await fetch("/api/tasks");
  return handleJson(res);
}

export async function generateDataset({ task, variant, n_samples, noise, seed }) {
  const res = await fetch("/api/dataset/generate", {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify({ task, variant, n_samples, noise, seed }),
  });
  return handleJson(res);
}

export async function uploadDataset(file) {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch("/api/dataset/upload", { method: "POST", body: form });
  return handleJson(res);
}

export async function fetchProfile(datasetId, targetCol) {
  const qs = targetCol ? `?target_col=${encodeURIComponent(targetCol)}` : "";
  const res = await fetch(`/api/dataset/${datasetId}/profile${qs}`);
  return handleJson(res);
}

export async function preprocessDataset(datasetId, options) {
  const res = await fetch(`/api/dataset/${datasetId}/preprocess`, {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify(options),
  });
  return handleJson(res);
}

export async function askTutor(datasetId, question) {
  const res = await fetch("/api/tutor/explain", {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify({ dataset_id: datasetId, question }),
  });
  return handleJson(res);
}

// ---------------- Socket.IO: live training stream ----------------

let socket = null;

/** Lazily creates (once) and returns the shared Socket.IO connection. */
export function getSocket() {
  if (!socket) {
    if (!window.io) {
      throw new Error("Socket.IO client failed to load - check your network / the CDN <script> tag.");
    }
    socket = window.io();
  }
  return socket;
}

export function emitStartTraining(datasetId, algorithm, params) {
  getSocket().emit("start_training", { dataset_id: datasetId, algorithm, params });
}

export function emitStopTraining(datasetId) {
  if (!socket) return; // never connected - nothing to stop
  socket.emit("stop_training", { dataset_id: datasetId });
}
