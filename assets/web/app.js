import { messages } from './locale.js';

const $ = id => document.getElementById(id);
const controls = ['rotation', 'light', 'cover'].map($);
const source = document.createElement('canvas');
const modified = document.createElement('canvas');
const palette = Array.from({ length: 256 }, (_, intensity) => {
  const bright = intensity / 255;
  const low = bright <= .5 ? [8, 21, 42] : [66, 116, 223];
  const high = bright <= .5 ? [66, 116, 223] : [196, 244, 255];
  const fraction = bright <= .5 ? bright * 2 : bright * 2 - 1;
  return [...low.map((value, i) => Math.round(value + (high[i] - value) * fraction)), 255];
});
const stageInfo = {
  input: 'RGB · 224 × 224 × 3',
  early: 'Conv1_relu · 112 × 112 × 32',
  middle: 'block_3_project_BN · 28 × 28 × 32',
  deep: 'out_relu · 7 × 7 × 1280',
  pool: 'GlobalAveragePooling · 1280',
  species: 'cat_dog_head · Sigmoid',
  support: 'predictions · ImageNet',
};

let hasPhoto = false;
let loadId = 0;
let revision = 0;
let frame = 0;
let timer;
let pending;
let originalResult;
let latest;
let resultRevision = -1;
let maps;
let mapsRevision = -1;
let view = 'photos';
let stage = 'early';
let language = 'fa';
let number, percent, decimal;
let predictionMessage = 'selectImage';
let noticeMessage = '';
let photoName = '';
let sampleName = '';

function t(key, values = {}) {
  return messages[language][key].replace(/\{(\w+)\}/g, (_, field) => values[field]);
}

function selectLanguage(next) {
  language = next;
  const isPersian = language === 'fa';
  const locale = isPersian ? 'fa-IR' : 'en-US';
  number = new Intl.NumberFormat(locale);
  percent = new Intl.NumberFormat(locale, { style: 'percent' });
  decimal = new Intl.NumberFormat(locale, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  document.documentElement.lang = language;
  document.documentElement.dir = isPersian ? 'rtl' : 'ltr';
  document.title = t('title');
  document.querySelectorAll('[data-i18n]').forEach(element => { element.textContent = t(element.dataset.i18n); });
  document.querySelectorAll('[data-i18n-label]').forEach(element => element.setAttribute('aria-label', t(element.dataset.i18nLabel)));
  const toggle = $('language');
  toggle.textContent = isPersian ? 'English' : 'فارسی';
  toggle.lang = isPersian ? 'en' : 'fa';
  toggle.setAttribute('aria-label', isPersian ? 'Switch to English' : 'تغییر زبان به فارسی');
  $('filename').textContent = sampleName ? t(sampleName) : photoName;
  updateControls();
  renderPrediction();
  note(noticeMessage);
  renderStage();
}

function contain(context, image, width, height, background) {
  const scale = Math.min(width / image.width, height / image.height);
  const w = Math.round(image.width * scale), h = Math.round(image.height * scale);
  context.fillStyle = background;
  context.fillRect(0, 0, width, height);
  context.drawImage(image, Math.floor((width - w) / 2), Math.floor((height - h) / 2), w, h);
}

function preview(element, image) {
  if (element.width !== 840 || element.height !== 630) {
    element.width = 840;
    element.height = 630;
  }
  contain(element.getContext('2d'), image, 840, 630, '#0a172a');
}

function drawEdited() {
  frame = 0;
  if (!hasPhoto) return;
  const [angle, light, cover] = controls.map(control => Number(control.value));
  const width = source.width, height = source.height;
  const ctx = modified.getContext('2d', { alpha: false });
  ctx.fillStyle = '#191e2b';
  ctx.fillRect(0, 0, width, height);
  ctx.save();
  ctx.translate(width / 2, height / 2);
  ctx.rotate(-angle * Math.PI / 180);
  ctx.filter = light === 100 ? 'none' : `brightness(${light}%)`;
  ctx.drawImage(source, -width / 2, -height / 2);
  ctx.restore();
  if (cover) {
    const side = Math.sqrt(cover / 100);
    ctx.fillRect(width * (1 - side) / 2, height * (1 - side) / 2, width * side, height * side);
  }
  preview($('edited'), modified);
  if (view === 'network' && stage === 'input') renderStage();
}

function modelCanvas(image) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 224;
  contain(canvas.getContext('2d', { alpha: false }), image, 224, 224, '#7f7f7f');
  return canvas;
}

function blobFor(image) {
  return new Promise((resolve, reject) => {
    modelCanvas(image).toBlob(blob => blob ? resolve(blob) : reject(new Error('Invalid image')), 'image/png');
  });
}

function note(key = '') {
  noticeMessage = key;
  $('notice').textContent = key ? t(key) : '';
  $('notice').hidden = !key;
}

function showScores(data) {
  latest = data.edited;
  resultRevision = revision;
  if (data.original) originalResult = data.original;
  predictionMessage = latest.category === 'unknown' ? 'insufficient' : 'prediction';
  renderPrediction();
}

function renderPrediction() {
  $('verdict').dataset.category = latest?.category ?? 'idle';
  $('prediction-label').textContent = t(latest?.category ?? (hasPhoto ? 'processing' : 'awaiting'));
  $('prediction-state').textContent = t(predictionMessage);
  $('baseline').textContent = originalResult ? t('originalResult', { pet: t(originalResult.category) }) : '';
  const scores = !latest || latest.category === 'unknown' ? [null, null, latest?.support]
    : [1 - latest.dog_score, latest.dog_score, latest.support];
  ['cat', 'dog', 'support'].forEach((key, index) => {
    const value = scores[index];
    $(`${key}-score`).textContent = value == null ? '—' : percent.format(value);
    $(`${key}-bar`).style.transform = `scaleX(${value ?? 0})`;
  });
}

function requestAnalysis(delay = 300) {
  // The canvas follows the slider right away. Wait for a pause before running the model.
  clearTimeout(timer);
  pending?.abort();
  if (!hasPhoto) return;
  predictionMessage = 'analyzing';
  renderPrediction();
  timer = setTimeout(analyze, delay);
}

async function analyze() {
  // An older request may finish after a new photo or edit is already on screen.
  const current = revision;
  const inspect = view === 'network';
  const controller = new AbortController();
  pending = controller;
  try {
    if (frame) { cancelAnimationFrame(frame); drawEdited(); }
    const form = new FormData();
    form.set('edited', await blobFor(modified), 'edited.png');
    if (!originalResult) form.set('original', await blobFor(source), 'original.png');
    if (inspect) form.set('inspect', '1');
    if (current !== revision || controller.signal.aborted) return;
    const response = await fetch('/api/analyze', { method: 'POST', body: form, signal: controller.signal });
    if (!response.ok) throw new Error(response.status === 400 ? 'invalidInput' : 'modelError');
    const data = await response.json();
    if (current !== revision || controller.signal.aborted) return;
    showScores(data);
    if (data.maps) {
      maps = data.maps;
      mapsRevision = current;
      renderStage();
    }
  } catch (error) {
    if (controller.signal.aborted || current !== revision) return;
    predictionMessage = 'failed';
    renderPrediction();
    note(error instanceof TypeError ? 'disconnected' : (error.message === 'invalidInput' ? 'invalidInput' : 'modelError'));
  }
}

function updateControls() {
  const [angle, light, cover] = controls.map(control => Number(control.value));
  $('rotation-value').textContent = `${number.format(angle)}°`;
  $('light-value').textContent = percent.format(light / 100);
  $('cover-value').textContent = percent.format(cover / 100);
}

function changed() {
  updateControls();
  if (!hasPhoto) return;
  revision++;
  if (!frame) frame = requestAnimationFrame(drawEdited);
  requestAnalysis();
}

async function loadPhoto(file, sample = '') {
  const current = ++loadId;
  try {
    const blob = typeof file === 'string' ? await fetch(file).then(response => {
      if (!response.ok) throw new Error('Sample unavailable');
      return response.blob();
    }) : file;
    const bitmap = await createImageBitmap(blob);
    if (current !== loadId) { bitmap.close(); return; }
    const scale = Math.min(1, 960 / Math.max(bitmap.width, bitmap.height));
    source.width = modified.width = Math.max(1, Math.round(bitmap.width * scale));
    source.height = modified.height = Math.max(1, Math.round(bitmap.height * scale));
    contain(source.getContext('2d', { alpha: false }), bitmap, source.width, source.height, '#7f7f7f');
    bitmap.close();
    hasPhoto = true;
    originalResult = latest = maps = undefined;
    mapsRevision = -1;
    sampleName = sample;
    photoName = file.name ?? '';
    $('filename').textContent = sampleName ? t(sampleName) : photoName;
    note();
    controls.forEach((control, index) => { control.value = [0, 100, 0][index]; });
    preview($('original'), source);
    changed();
    if (view === 'network') renderStage();
  } catch {
    if (current === loadId) note(sample ? 'missingSample' : 'invalidFile');
  }
}

function renderMap(canvas, map, channel) {
  map.bytes ??= Uint8Array.from(atob(map.pixels), char => char.charCodeAt(0));
  canvas.width = map.width;
  canvas.height = map.height;
  const ctx = canvas.getContext('2d');
  const image = ctx.createImageData(map.width, map.height);
  const size = map.width * map.height;
  for (let i = 0; i < size; i++) {
    image.data.set(palette[map.bytes[channel * size + i]], i * 4);
  }
  ctx.putImageData(image, 0, 0);
}

function renderStage() {
  $('layer-title').textContent = t(stage);
  $('layer-name').textContent = stageInfo[stage];
  $('layer-description').textContent = t(`${stage}Description`);
  document.querySelectorAll('.node').forEach(button => button.setAttribute('aria-pressed', button.dataset.stage === stage));
  const canvas = $('feature-image');
  const status = $('feature-status');
  const score = $('layer-score');
  const map = revision === mapsRevision ? maps?.[stage] : null;
  const input = stage === 'input' && hasPhoto;
  canvas.hidden = !map && !input;
  status.hidden = Boolean(map || input);
  score.hidden = true;
  $('channel-control').hidden = !map || map.channels === 1;
  $('color-scale').hidden = !map;
  if (map) {
    const slider = $('channel');
    slider.max = map.channels;
    const index = Math.min(Number(slider.value) - 1, map.channels - 1);
    $('channel-value').textContent = t('channelValue', { index: number.format(index + 1), total: number.format(map.channels) });
    $('feature-range').textContent = `${decimal.format(map.low[index])}  —  ${decimal.format(map.high[index])}`;
    renderMap(canvas, map, index);
  } else if (input) {
    canvas.width = canvas.height = 224;
    canvas.getContext('2d').drawImage(modelCanvas(modified), 0, 0);
  } else if (resultRevision === revision && latest && (stage === 'species' || stage === 'support')) {
    status.textContent = t('finalResult', { pet: t(latest.category) });
    score.hidden = false;
    score.textContent = stage === 'species'
      ? `${t('catScore', { score: percent.format(1 - latest.dog_score) })}\n${t('dogScore', { score: percent.format(latest.dog_score) })}`
      : t('evidenceScore', { score: percent.format(latest.support) });
  } else {
    status.textContent = t(hasPhoto ? 'layerLoading' : 'awaiting');
  }
}

function selectView(next) {
  view = next;
  $('photos').hidden = view !== 'photos';
  $('network').hidden = view !== 'network';
  $('photo-tab').setAttribute('aria-pressed', view === 'photos');
  $('network-tab').setAttribute('aria-pressed', view === 'network');
  if (view === 'network') {
    renderStage();
    if (mapsRevision !== revision) requestAnalysis(0);
  }
}

$('upload').addEventListener('click', () => $('file').click());
$('file').addEventListener('change', event => {
  const [file] = event.target.files;
  if (file) loadPhoto(file);
  event.target.value = '';
});
$('photo-tab').addEventListener('click', () => selectView('photos'));
$('network-tab').addEventListener('click', () => selectView('network'));
$('channel').addEventListener('input', renderStage);
$('reset').addEventListener('click', () => {
  controls.forEach((control, index) => { control.value = [0, 100, 0][index]; });
  changed();
});
controls.forEach(control => control.addEventListener('input', changed));
document.querySelectorAll('.node').forEach(button => button.addEventListener('click', () => {
  stage = button.dataset.stage;
  $('channel').value = 1;
  renderStage();
}));
document.querySelectorAll('.sample').forEach(button => button.addEventListener('click', () => {
  const pet = button.dataset.pet;
  loadPhoto(`/assets/${pet}.jpg`, pet === 'cat' ? 'sampleCat' : 'sampleDog');
}));
$('drop-area').addEventListener('dragover', event => {
  event.preventDefault();
  $('drop-area').classList.add('drag');
});
$('drop-area').addEventListener('dragleave', event => {
  if (!$('drop-area').contains(event.relatedTarget)) $('drop-area').classList.remove('drag');
});
$('drop-area').addEventListener('drop', event => {
  event.preventDefault();
  $('drop-area').classList.remove('drag');
  const [file] = event.dataTransfer.files;
  if (file) loadPhoto(file);
});

let savedLanguage;
try { savedLanguage = localStorage.getItem('pawprint-language'); } catch { /* Storage may be disabled. */ }
selectLanguage(savedLanguage === 'en' ? 'en' : 'fa');
$('language').addEventListener('click', () => {
  selectLanguage(language === 'fa' ? 'en' : 'fa');
  try { localStorage.setItem('pawprint-language', language); } catch { /* Keep this selection for the current page. */ }
});
loadPhoto('/assets/cat.jpg', 'sampleCat');
