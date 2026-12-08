'use strict';
const $ = (id) => document.getElementById(id);
const state = { patients: [], patient: null, uploadId: null, model: 'logistic_regression', result: null, index: 0, modality: 't1c', zoom: 1 };
const labels = { logistic_regression: 'Logistic Regression', random_forest: 'Random Forest', vqc_2: 'Qiskit VQC-2', vqc_4: 'Qiskit VQC-4', vqc_8: 'Qiskit VQC-8', qiskit_vqc_16: 'Qiskit VQC-16' };
const metricKeys = [['Acc', 'accuracy'], ['Prec', 'precision'], ['Rec', 'recall'], ['F1', 'f1'], ['AUC', 'roc_auc']];

async function api(path) {
  const response = await fetch(path);
  const data = response.headers.get('content-type')?.includes('application/json') ? await response.json() : response;
  if (!response.ok) throw new Error(data.error || 'Request failed');
  return data;
}
function setStatus(message, kind = '') {
  const el = $('status'); el.textContent = message; el.className = `status-line ${kind}`;
}
function fmt(value) { return value == null || !Number.isFinite(Number(value)) ? 'N/A' : `${(Number(value) * 100).toFixed(1)}%`; }
function modelConfig(key) {
  if (key === 'qiskit_vqc_16') return '16 qubits · Qiskit variational quantum classifier';
  if (key.startsWith('vqc_')) return `${key.slice(4)} qubits · Qiskit variational quantum classifier`;
  return 'Classical baseline';
}
async function loadModelRegistry() {
  const data = await api('/api/models');
  for (const model of data.models || []) {
    const option = $('model').querySelector(`option[value="${model.id}"]`);
    if (!option) continue;
    option.disabled = !model.selectable;
    if (model.id === 'qiskit_vqc_16') {
      option.textContent = model.status === 'Pending'
        ? `${model.label} · Pending`
        : `${model.label} · ${model.status}`;
    }
  }
}
function refreshDisplay() {
  ['mri-image', 'enhanced-image'].forEach(id => {
    const image = $(id);
    image.style.transform = `scale(${state.zoom})`;
    image.style.filter = `brightness(${$('brightness').value}%) contrast(${$('contrast').value}%)`;
  });
}
function setZoom(value) { state.zoom = Math.max(1, Math.min(3, Math.round(value * 10) / 10)); refreshDisplay(); }
function mriPath(modality, index, view = 'original') {
  const root = state.uploadId ? `/api/upload/${state.uploadId}/image` : `/api/image/${encodeURIComponent(state.patient)}`;
  return `${root}/${modality}/${index}?view=${view}&intensity=${$('enhancement-intensity').value}&t=${Date.now()}`;
}
function loadMri() {
  if (!state.patient && !state.uploadId) return;
  const load = (id, loading, view) => {
    const image = $(id); image.hidden = true; $(loading).hidden = false;
    image.onload = () => { $(loading).hidden = true; image.hidden = false; refreshDisplay(); };
    image.onerror = () => { $(loading).textContent = 'MRI image unavailable for this slice'; };
    image.src = mriPath(state.modality, state.index, view);
  };
  load('mri-image', 'image-loading', 'original');
  $('enhanced-panel').hidden = !$('enhanced-toggle').checked;
  if ($('enhanced-toggle').checked) load('enhanced-image', 'enhanced-loading', 'enhanced');
  $('image-slice-tag').textContent = `SLICE ${String(state.index + 1).padStart(3, '0')}`;
  $('slice-count').textContent = `${state.index + 1} / ${state.result?.slice_count ?? '—'}`;
  $('prev').disabled = state.index <= 0;
  $('next').disabled = !state.result || state.index >= state.result.slice_count - 1;
  updateDetection(); updateSegmentation();
}
function drawChart() {
  const canvas = $('chart'), box = canvas.getBoundingClientRect(), scale = window.devicePixelRatio || 1;
  if (!box.width || !box.height) return;
  canvas.width = Math.round(box.width * scale); canvas.height = Math.round(box.height * scale);
  const ctx = canvas.getContext('2d'); ctx.setTransform(scale, 0, 0, scale, 0, 0);
  const w = box.width, h = box.height, p = { l: 36, r: 10, t: 10, b: 20 }, data = state.result?.detections;
  ctx.clearRect(0, 0, w, h);
  if (!data?.length) { ctx.fillStyle = '#97a4a8'; ctx.font = '11px DM Sans, sans-serif'; ctx.fillText('Run analysis to view slice probabilities', p.l, h / 2); return; }
  const x = i => p.l + i / Math.max(1, data.length - 1) * (w - p.l - p.r);
  const y = v => p.t + (1 - v) * (h - p.t - p.b);
  ctx.font = '8px DM Sans, sans-serif'; ctx.strokeStyle = '#e8edef'; ctx.fillStyle = '#829198'; ctx.lineWidth = 1;
  for (let v = 0; v <= 1.001; v += .25) { ctx.beginPath(); ctx.moveTo(p.l, y(v)); ctx.lineTo(w - p.r, y(v)); ctx.stroke(); ctx.fillText(v.toFixed(2), 0, y(v) + 3); }
  ctx.setLineDash([5, 4]); ctx.strokeStyle = '#c95d55'; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(p.l, y(state.result.threshold)); ctx.lineTo(w - p.r, y(state.result.threshold)); ctx.stroke(); ctx.setLineDash([]);
  ctx.strokeStyle = '#397fc2'; ctx.lineWidth = 1.6; ctx.beginPath();
  data.forEach((d, i) => i ? ctx.lineTo(x(i), y(d.probability)) : ctx.moveTo(x(i), y(d.probability))); ctx.stroke();
  const d = data[state.index];
  ctx.fillStyle = '#397fc2'; ctx.beginPath(); ctx.arc(x(state.index), y(d.probability), 4, 0, Math.PI * 2); ctx.fill();
  ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5; ctx.stroke();
  ctx.fillStyle = '#75858b'; ctx.fillText('1', p.l, h - 4); ctx.fillText(String(data.length), w - 23, h - 4);
  $('threshold-value').textContent = Number(state.result.threshold).toFixed(2);
}
function updateDetection() {
  const d = state.result?.detections[state.index];
  if (!d) { drawChart(); return; }
  $('probability').textContent = fmt(d.probability);
  $('prediction-label').textContent = d.prediction ? 'Positive slice prediction' : 'Negative slice prediction';
  const pill = $('prediction-status'); pill.className = `state-pill ${d.prediction ? 'positive' : 'negative'}`; pill.textContent = d.prediction ? 'POSITIVE' : 'NEGATIVE';
  drawChart();
}
function updateSegmentation() {
  if (!state.result) return;
  const selected = state.result.segmented_slice_indices.includes(state.index), pill = $('seg-status');
  $('seg-content').hidden = true; $('seg-skipped').hidden = false; $('empty-mask-note').hidden = true;
  if (state.result.segmentation_status === 'skipped_no_positive_slice') {
    pill.className = 'state-pill muted'; pill.textContent = 'SEGMENTATION SKIPPED';
    $('seg-skipped').textContent = `No slices were classified positive at the ${Number(state.result.threshold).toFixed(2)} threshold. Conditional segmentation was skipped; no masks are shown.`; return;
  }
  pill.className = 'state-pill positive'; pill.textContent = 'SEGMENTATION AVAILABLE';
  if (!selected) {
    $('seg-skipped').textContent = 'Segmentation was not run for this slice. It is available on positive detections and selected neighboring slices.'; return;
  }
  $('seg-skipped').hidden = true; $('seg-content').hidden = false;
  const segment = state.result.segmented_slices.find(item => item.slice_index === state.index);
  const detection = state.result.detections[state.index];
  $('seg-slice').textContent = `${state.index + 1} / ${state.result.slice_count}`;
  $('seg-detection').textContent = detection.prediction ? 'Positive detection' : 'Neighbor slice';
  $('seg-state').textContent = 'Predicted independently for selected slice';
  $('seg-threshold').textContent = Number(state.result.segmentation_threshold ?? state.result.threshold).toFixed(2);
  $('mask-state').textContent = segment?.mask_nonempty ? 'Tumor pixels predicted' : 'Empty predicted mask';
  $('empty-mask-note').hidden = Boolean(segment?.mask_nonempty);
  const base = state.uploadId
    ? `/api/upload/${state.uploadId}/segment/${state.model}/${state.index}`
    : `/api/segment/${encodeURIComponent(state.patient)}/${state.model}/${state.index}`;
  $('seg-original-image').src = mriPath('t1c', state.index);
  $('overlay-image').src = `${base}/overlay?t=${Date.now()}`;
  $('prediction-image').src = `${base}/prediction?t=${Date.now()}`;
  $('ground-image').closest('figure').hidden = Boolean(state.uploadId);
  if (!state.uploadId) $('ground-image').src = `${base}/ground_truth_mask?t=${Date.now()}`;
}
async function analyze() {
  if (!state.patient && !state.uploadId) return;
  state.model = $('model').value; $('analyze').disabled = true; $('analyze').classList.add('is-loading');
  $('analyze').innerHTML = '<span>◌</span> Running inference…'; setStatus('Loading saved model and analyzing all slices…', 'loading');
  try {
    state.result = await api(state.uploadId
      ? `/api/upload/${state.uploadId}/analyze/${state.model}`
      : `/api/analyze/${encodeURIComponent(state.patient)}/${state.model}`);
    state.index = Math.min(state.index, state.result.slice_count - 1);
    $('slice').max = state.result.slice_count - 1; $('slice').value = state.index; $('slice').disabled = false;
    $('positive-count').textContent = state.result.positive_slices; $('negative-count').textContent = state.result.negative_slices;
    $('selected-model').textContent = state.result.model_label;
    $('prediction-source').textContent = `${state.result.prediction_source.engine} · live inference (${state.result.prediction_source.artifact})`;
    $('threshold-card').textContent = Number(state.result.threshold).toFixed(2);
    $('modality-status').textContent = `4 modalities · ${state.result.slice_count} slices`;
    $('slice-count').textContent = `${state.index + 1} / ${state.result.slice_count}`;
    setStatus(`Analysis ready · ${state.result.slice_count} slices · ${state.result.split.toLowerCase()}`); loadMri();
  } catch (error) { setStatus(error.message, 'error'); }
  finally { $('analyze').disabled = false; $('analyze').classList.remove('is-loading'); $('analyze').innerHTML = '<span>▶</span> Run slice analysis'; }
}
function renderComparison(data) {
  const keys = ['logistic_regression', 'random_forest', 'vqc_2', 'vqc_4', 'vqc_8', 'qiskit_vqc_16'];
  const fields = [['Acc', 'accuracy'], ['Prec', 'precision'], ['Rec', 'recall'], ['F1', 'f1'], ['AUC', 'roc_auc']];
  $('comparison-body').innerHTML = keys.map(key => {
    const m = data.models[key] || {};
    const trainingSamples = typeof m.training_slices === 'number' ? m.training_slices.toLocaleString() : (m.training_slices ?? 'N/A');
    return `<tr><td>${labels[key]}</td><td>${fmt(m.accuracy)}</td><td>${fmt(m.precision)}</td><td>${fmt(m.recall)}</td><td>${fmt(m.f1)}</td><td>${fmt(m.roc_auc)}</td><td>${fmt(m.specificity)}</td><td>${trainingSamples}</td></tr>`;
  }).join('');
  $('comparison-notes').textContent = (data.notes || []).join(' ');
  $('comparison-chart').innerHTML = keys.map(key => {
    const model = data.models[key] || {};
    return `<div class="compare-model"><div class="compare-model-title">${labels[key]}</div>${fields.map(([label, field]) => {
      const score = Number(model[field]); const valid = Number.isFinite(score);
      return `<div class="compare-bar"><span>${label}</span><div class="compare-track"><div class="compare-fill" style="width:${valid ? Math.max(0, Math.min(100, score * 100)) : 0}%"></div></div><span class="compare-value">${valid ? `${(score * 100).toFixed(0)}%` : 'N/A'}</span></div>`;
    }).join('')}</div>`;
  }).join('');
}
function pct(value) { return value == null || !Number.isFinite(Number(value)) ? 'N/A' : `${(Number(value) * 100).toFixed(2)}%`; }
function renderTestChart(models) {
  const keys = ['logistic_regression', 'random_forest'];
  const metrics = [['Accuracy', 'accuracy'], ['F1-score', 'f1'], ['ROC-AUC', 'roc_auc']];
  $('test-chart').innerHTML = metrics.map(([title, field]) => `<section class="test-metric" aria-label="${title} by model"><div class="test-metric-head"><b>${title}</b><span>0-100%</span></div>${keys.map(key => {
    const value = Number(models[key]?.[field]), valid = Number.isFinite(value);
    return `<div class="test-bar-row"><span class="test-bar-label">${labels[key]}</span><div class="test-track"><div class="test-fill classical" style="width:${valid ? Math.max(0, Math.min(100, value * 100)) : 0}%"></div></div><span class="test-bar-value">${valid ? `${(value * 100).toFixed(1)}%` : 'N/A'}</span></div>`;
  }).join('')}</section>`).join('');
}
function renderFinalResults(data) {
  const models = data.models || {};
  const order = ['logistic_regression', 'random_forest'];
  const fields = ['accuracy', 'precision', 'recall', 'specificity', 'f1', 'roc_auc'];
  const best = Object.fromEntries(fields.map(field => [field, Math.max(...order.map(key => models[key]?.[field]).filter(value => value != null && Number.isFinite(Number(value))).map(Number))]));
  $('test-cohort').textContent = `${data.patients ?? 'N/A'} patients, ${data.slices ?? 'N/A'} slices`;
  $('overview-cohort').textContent = `${data.patients ?? 'N/A'} patients, ${data.slices ?? 'N/A'} slices`;
  renderTestChart(models);
  $('final-comparison-body').innerHTML = order.map(key => {
    const model = models[key] || {};
    const samples = data.classical_training_samples ?? 'N/A';
    return `<tr><td>${labels[key]}</td>${fields.map(field => `<td class="${Number(model[field]) === best[field] ? 'best-metric' : ''}">${pct(model[field])}</td>`).join('')}<td>${typeof samples === 'number' ? samples.toLocaleString() : samples}</td></tr>`;
  }).join('');
  renderCvqTable(data);
}
function renderCvqTable(data) {
  const models = data.models || {};
  const allOrder = ['logistic_regression', 'random_forest', 'vqc_2', 'vqc_4', 'vqc_8', 'qiskit_vqc_16'];
  const familyLabel = { logistic_regression: 'Classical', random_forest: 'Classical', vqc_2: 'Quantum', vqc_4: 'Quantum', vqc_8: 'Quantum', qiskit_vqc_16: 'Quantum' };
  const fields = ['accuracy', 'precision', 'recall', 'specificity', 'f1', 'roc_auc'];
  const best = Object.fromEntries(fields.map(field => [field, Math.max(...allOrder.map(key => models[key]?.[field]).filter(v => v != null && Number.isFinite(Number(v))).map(Number))]));
  const trainSamples = key => {
    if (key === 'logistic_regression' || key === 'random_forest') return typeof data.classical_training_samples === 'number' ? data.classical_training_samples.toLocaleString() : 'N/A';
    return typeof data.quantum_training_samples === 'number' ? data.quantum_training_samples.toLocaleString() : 'N/A';
  };
  $('cvq-body').innerHTML = allOrder.map((key, i) => {
    const model = models[key] || {};
    const isFirst = i === 0;
    const divider = i === 2 ? ' class="cvq-divider-row"' : '';
    return `<tr${divider}><td>${labels[key]}</td><td class="cvq-family ${familyLabel[key] === 'Quantum' ? 'cvq-quantum' : 'cvq-classical'}">${familyLabel[key]}</td>${fields.map(field => `<td class="${Number(model[field]) === best[field] && Number.isFinite(Number(model[field])) ? 'best-metric' : ''}">${pct(model[field])}</td>`).join('')}<td>${trainSamples(key)}</td></tr>`;
  }).join('');
}
function latency(value) {
  return value == null || !Number.isFinite(Number(value))
    ? 'N/A'
    : `${Number(value).toFixed(2)} ms`;
}
function trainDuration(value) {
  return value == null || !Number.isFinite(Number(value))
    ? 'Not recorded'
    : `${Number(value).toLocaleString(undefined, { maximumFractionDigits: 2 })} s`;
}
function renderQuantumResearch(data) {
  const keys = ['vqc_2', 'vqc_4', 'vqc_8', 'qiskit_vqc_16'];
  const models = data.models || {};
  const value = item => item == null || item === '' ? 'Not available' : item;
  $('quantum-architecture-grid').innerHTML = keys.map(key => {
    const model = models[key] || {};
    const gradients = model.gradient_evaluation_details || {};
    const summary = [
      ['Qubits', value(model.qubit_count)],
      ['Parameters', value(model.trainable_parameter_count)],
      ['Circuit depth', value(model.transpiled_circuit_depth)],
      ['Median latency', latency(model.median_inference_latency_ms)],
    ];
    const details = [
      ['Quantum parameters', value(model.quantum_trainable_parameter_count)],
      ['Classical head parameters', value(model.classical_head_trainable_parameter_count)],
      ['Ansatz layers', value(model.ansatz_layers)],
      ['Entangling gates', value(model.entangling_gate_count)],
      ['Feature encoding', `RY angle encoding · ${value(model.qubit_count)} input angles`],
      ['Feature reduction', value(model.feature_reduction_method?.split(' → ').join(' · '))],
      ['Circuit evaluations per prediction', `${value(model.circuit_evaluations_per_prediction)} exact`],
      ['Gradient evaluations per step', `${Number(gradients.full_batch_evaluations || 0).toLocaleString()} full · ${Number(gradients.final_partial_batch_evaluations || 0).toLocaleString()} tail`],
      ['P95 latency', latency(model.p95_inference_latency_ms)],
      ['Training duration', trainDuration(model.training_duration_seconds)],
      ['Simulator', `StatevectorEstimator · exact · ${value(model.precision)} · 0 shots`],
    ];
    return `<article class="quantum-model-card"><header class="quantum-model-card-head"><h4>${labels[key]}</h4><span>${value(model.qubit_count)} qubits</span></header><div class="quantum-model-summary">${summary.map(([label, metric]) => `<div class="quantum-summary-item"><span>${label}</span><strong>${metric}</strong></div>`).join('')}</div><details class="quantum-model-details"><summary>Architecture and execution details</summary><dl>${details.map(([label, metric]) => `<div><dt>${label}</dt><dd>${metric}</dd></div>`).join('')}</dl></details></article>`;
  }).join('');
  $('quantum-performance-body').innerHTML = keys.map(key => {
    const model = models[key]?.performance || {};
    return `<tr><th scope="row">${labels[key]}</th>${['accuracy', 'precision', 'recall', 'specificity', 'f1', 'roc_auc'].map(field => `<td>${pct(model[field])}</td>`).join('')}</tr>`;
  }).join('');

  const benchmark = data.benchmark || {};
  const workload = benchmark.workload || {};
  const runtime = benchmark.runtime || {};
  const hardware = benchmark.hardware || {};
  $('quantum-benchmark-note').textContent =
    `${runtime.backend || 'N/A'} · ${runtime.execution || 'N/A'} · ${runtime.precision || 'N/A'} · ` +
    `${workload.measured_predictions_per_model ?? 'N/A'} held-out feature rows per model · ` +
    `${hardware.processor || hardware.platform || 'N/A'} (${hardware.logical_cpu_count ?? 'N/A'} logical CPUs).`;
  $('quantum-metric-note').textContent =
    `Depth uses Qiskit transpilation to ${models.vqc_2?.transpiled_basis?.join(', ') || 'u, cx'} at optimization level 0. ` +
    `Gradient counts are parameter-shift circuit-evaluation equivalents for a full ${models.vqc_2?.gradient_evaluation_details?.batch_size ?? 'N/A'}-sample step, include input gradients, and exclude classical-head gradients. ` +
    `${workload.latency_scope || ''}`;
}
async function init() {
  try {
    const data = await api('/api/patients'); state.patients = data.patients;
    if (data.no_tumor_example?.kind === 'patient') state.patients.push(data.no_tumor_example.patient_id);
    $('patient').innerHTML = state.patients.map(id => `<option value="${id}">${id}${data.no_tumor_example?.kind === 'patient' && id === data.no_tumor_example.patient_id ? ' · No Tumor' : ''}</option>`).join('');
    const example = data.no_tumor_example;
    $('patient').disabled = false;
    state.patient = example?.kind === 'slice' ? example.patient_id : state.patients[0];
    state.index = example?.kind === 'slice' ? example.slice_index : 0;
    $('patient').value = state.patient;
    $('slice').value = state.index;
    $('modality-status').textContent = 'Validation patient ready'; $('analyze').disabled = false;
    setStatus(example?.kind === 'slice' ? `No-Tumor Slice Example · ${state.patient}, slice ${state.index + 1}` : `${state.patients.length} permitted validation patients available`); loadMri();
  } catch (error) { $('patient').innerHTML = '<option>Validation cohort unavailable</option>'; setStatus(error.message, 'error'); }
  try { await loadModelRegistry(); }
  catch (error) { setStatus(`Model availability could not be loaded: ${error.message}`, 'error'); }
  try { renderComparison(await api('/api/comparison')); }
  catch (error) { $('comparison-body').innerHTML = `<tr><td colspan="8">${error.message}</td></tr>`; }
  try { renderFinalResults(await api('/api/final-test-results')); }
  catch (error) { $('final-comparison-body').innerHTML = `<tr><td colspan="8">Final test results unavailable: ${error.message}</td></tr>`; }
  try { renderQuantumResearch(await api('/api/quantum-research')); }
  catch (error) {
    $('quantum-architecture-grid').innerHTML = `<p class="quantum-card-loading error">Quantum architecture and benchmark metrics unavailable: ${error.message}</p>`;
    $('quantum-performance-body').innerHTML = `<tr><td colspan="7">Quantum performance metrics unavailable: ${error.message}</td></tr>`;
  }
  try {
    const data = await api('/api/segmentation-metrics'); $('metric-slices').textContent = data.slices ?? '—';
    $('metric-aggregation').textContent = data.aggregation ?? 'Per-slice macro average across the validation cohort';
    $('dice').textContent = fmt(data.metrics.dice); $('tumor-dice').textContent = fmt(data.metrics.tumor_positive_slice_dice);
    $('iou').textContent = fmt(data.metrics.iou);
    $('pixel-precision').textContent = fmt(data.metrics.pixel_precision); $('pixel-recall').textContent = fmt(data.metrics.pixel_recall);
    [['dice', data.metrics.dice], ['tumor-dice', data.metrics.tumor_positive_slice_dice], ['iou', data.metrics.iou], ['pixel-precision', data.metrics.pixel_precision], ['pixel-recall', data.metrics.pixel_recall]].forEach(([key, value]) => {
      const score = Number(value); const bar = $(`${key}-bar`);
      if (bar && Number.isFinite(score)) bar.style.width = `${Math.max(0, Math.min(100, score * 100))}%`;
    });
  } catch (error) { document.querySelector('.metrics-foot').textContent = `Validation metrics unavailable: ${error.message}`; }
}

$('patient').addEventListener('change', () => {
  state.patient = $('patient').value; state.uploadId = null; state.result = null; state.index = 0; $('slice').disabled = true; $('slice').max = 0; $('slice').value = 0;
  $('cohort-chip').innerHTML = '<i></i> Validation split'; $('upload-file-list').textContent = 'No uploaded MRI selected';
  ['positive-count', 'negative-count', 'probability', 'selected-model', 'prediction-source', 'threshold-card'].forEach(id => $(id).textContent = '—');
  $('prediction-label').textContent = 'Select a patient and run analysis';
  $('prediction-status').className = 'state-pill muted'; $('prediction-status').textContent = 'Awaiting analysis';
  $('seg-status').className = 'state-pill muted'; $('seg-status').textContent = 'Awaiting analysis';
  $('seg-skipped').hidden = false; $('seg-skipped').textContent = 'Run detection to determine whether conditional segmentation is required.';
  $('seg-content').hidden = true; $('modality-status').textContent = 'Validation MRI selected'; loadMri();
});
$('analyze').addEventListener('click', analyze);
async function uploadMri(files) {
  const selected = Array.from(files || []);
  if (selected.length !== 4) { setStatus('Choose exactly four NIfTI files: T1C, T1N, T2W and T2F.', 'error'); return; }
  const form = new FormData(); selected.forEach(file => form.append('mri', file, file.name));
  $('analyze').disabled = true; $('upload-file-list').textContent = selected.map(file => file.name).join(' · ');
  setStatus('Validating uploaded NIfTI volumes…', 'loading');
  try {
    const response = await fetch('/api/upload', { method: 'POST', body: form });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'MRI upload failed');
    state.uploadId = data.upload_id; state.result = null; state.index = 0; state.patient = null;
    $('cohort-chip').innerHTML = '<i></i> Uploaded MRI · inference only';
    $('modality-status').textContent = `${data.slices} axial slices ready`;
    $('analyze').disabled = false; $('slice').disabled = true; $('slice').max = Math.max(0, data.slices - 1); $('slice').value = 0;
    $('patient').selectedIndex = -1;
    setStatus(`MRI ready · ${data.slices} slices · no ground-truth mask required`); loadMri();
  } catch (error) { setStatus(error.message, 'error'); }
  finally { $('analyze').disabled = !(state.patient || state.uploadId); }
}
$('mri-files').addEventListener('change', event => uploadMri(event.target.files));
const uploadDrop = $('upload-drop');
['dragenter', 'dragover'].forEach(name => uploadDrop.addEventListener(name, event => { event.preventDefault(); uploadDrop.classList.add('drag-active'); }));
['dragleave', 'drop'].forEach(name => uploadDrop.addEventListener(name, event => { event.preventDefault(); uploadDrop.classList.remove('drag-active'); }));
uploadDrop.addEventListener('drop', event => uploadMri(event.dataTransfer.files));
$('model').addEventListener('change', () => { $('vqc-config').textContent = modelConfig($('model').value); if (state.result) analyze(); });
$('modality').addEventListener('change', () => { state.modality = $('modality').value; loadMri(); });
$('slice').addEventListener('input', () => { state.index = Number($('slice').value); loadMri(); });
$('prev').addEventListener('click', () => { if (state.index > 0) { state.index--; $('slice').value = state.index; loadMri(); } });
$('next').addEventListener('click', () => { if (state.result && state.index < state.result.slice_count - 1) { state.index++; $('slice').value = state.index; loadMri(); } });
$('zoom-in').addEventListener('click', () => setZoom(state.zoom + .2));
$('zoom-out').addEventListener('click', () => setZoom(state.zoom - .2));
$('fit').addEventListener('click', () => setZoom(1)); $('reset-zoom').addEventListener('click', () => setZoom(1));
['brightness', 'contrast'].forEach(id => $(id).addEventListener('input', refreshDisplay));
$('enhanced-toggle').addEventListener('change', loadMri);
$('enhancement-intensity').addEventListener('input', loadMri);
$('reset-display').addEventListener('click', () => { $('brightness').value = 100; $('contrast').value = 100; setZoom(1); });
const sidebar = $('sidebar');
const menuToggle = $('menu-toggle');
const mobileNavigation = window.matchMedia('(max-width: 900px)');
try {
  if (!mobileNavigation.matches && localStorage.getItem('neurolab-sidebar-collapsed') === 'true') {
    document.body.classList.add('sidebar-collapsed');
  }
} catch (_) {}
function syncSidebarToggle() {
  const expanded = mobileNavigation.matches
    ? sidebar.classList.contains('open')
    : !document.body.classList.contains('sidebar-collapsed');
  menuToggle.setAttribute('aria-expanded', String(expanded));
  const label = mobileNavigation.matches ? 'Toggle navigation' : expanded ? 'Collapse sidebar' : 'Expand sidebar';
  menuToggle.setAttribute('aria-label', label);
  menuToggle.title = label;
  if (!mobileNavigation.matches) sidebar.classList.remove('open');
}
menuToggle.addEventListener('click', () => {
  if (mobileNavigation.matches) {
    sidebar.classList.toggle('open');
  } else {
    const collapsed = document.body.classList.toggle('sidebar-collapsed');
    try { localStorage.setItem('neurolab-sidebar-collapsed', String(collapsed)); } catch (_) {}
  }
  syncSidebarToggle();
});
window.addEventListener('resize', syncSidebarToggle);
syncSidebarToggle();
document.querySelectorAll('.nav').forEach(link => link.addEventListener('click', () => {
  sidebar.classList.remove('open');
  document.querySelectorAll('.nav').forEach(item => item.classList.remove('active'));
  link.classList.add('active');
  syncSidebarToggle();
}));
window.addEventListener('resize', drawChart); init();
