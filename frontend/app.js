const dropzone = document.getElementById('dropzone');
const fileInput = document.getElementById('file-input');
const scanBtn = document.getElementById('scan-btn');
const statusEl = document.getElementById('status');
const resultPanel = document.getElementById('result-panel');
const pageImg = document.getElementById('page-img');
const overlay = document.getElementById('overlay');
const transcriptEl = document.getElementById('transcript-lines');
const previewWrap = document.getElementById('preview-wrap');
const previewImg = document.getElementById('preview-img');
const progressPanel = document.getElementById('progress-panel');
const progressLog = document.getElementById('progress-log');
const progressLive = document.getElementById('progress-live');
const progressStage = document.getElementById('progress-stage');

let selectedFile = null;
let lastResult = null;
let targetMode = 'both';
let pollTimer = null;

// Modell-Status beim Laden prüfen (während Docker-Downloads laufen kann das fehlen)
fetch('/api/health').then(r => r.json()).then(h => {
  const missing = [];
  if (!h.kraken_model) missing.push('Kraken-Modell');
  if (!h.kurrent_gguf) missing.push('Sütterlin-Modell (GGUF)');
  if (!h.ollama) missing.push('Übersetzung (Ollama)');
  if (missing.length) {
    status(`⏳ Noch nicht bereit, wird geladen: ${missing.join(', ')} — bitte später erneut versuchen.`);
  }
}).catch(() => {});

dropzone.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', e => { if (e.target.files[0]) setFile(e.target.files[0]); });
['dragover', 'dragleave', 'drop'].forEach(ev =>
  dropzone.addEventListener(ev, e => {
    e.preventDefault();
    dropzone.classList.toggle('drag', ev === 'dragover');
    if (ev === 'drop' && e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]);
  })
);

function setFile(f) {
  if (!f.type.startsWith('image/')) { status('Bitte eine Bilddatei wählen.'); return; }
  selectedFile = f;
  // sofortige Vorschau des Uploads
  previewImg.src = URL.createObjectURL(f);
  previewWrap.hidden = false;
  document.getElementById('preview-name').textContent =
    `${f.name} · ${(f.size / 1024).toFixed(0)} KB`;
  scanBtn.disabled = false;
  status('');
  resultPanel.hidden = true;
}

function status(msg) { statusEl.textContent = msg; }

scanBtn.addEventListener('click', async () => {
  if (!selectedFile) return;
  scanBtn.disabled = true;
  resultPanel.hidden = true;
  progressPanel.hidden = false;
  progressLog.innerHTML = '';
  progressLive.textContent = '';
  progressStage.textContent = 'Verbinde …';
  status('Analyse läuft …');

  const fd = new FormData();
  fd.append('file', selectedFile);
  fd.append('engine', document.getElementById('engine').value);
  fd.append('translate', 'true');
  fd.append('target', document.getElementById('target').value);
  targetMode = document.getElementById('target').value;

  try {
    const res = await fetch('/api/scan', { method: 'POST', body: fd });
    if (!res.ok) throw new Error(await res.text() || res.statusText);
    const { job_id } = await res.json();
    pollJob(job_id);
  } catch (e) {
    status('❌ ' + e.message);
    scanBtn.disabled = false;
    progressPanel.hidden = true;
  }
});

function pollJob(jobId) {
  clearTimeout(pollTimer);
  let seenLog = 0;
  const tick = async () => {
    try {
      const r = await fetch(`/api/jobs/${jobId}`);
      if (!r.ok) throw new Error('Job-Status nicht abrufbar (' + r.status + ')');
      const j = await r.json();
      progressStage.textContent = j.stage || '';
      // neue Log-Zeilen anhängen
      const fresh = j.log.slice(seenLog);
      for (const entry of fresh) {
        const div = document.createElement('div');
        div.className = 'plog-line';
        div.textContent = entry.msg;
        progressLog.appendChild(div);
      }
      seenLog = j.log.length;
      progressLog.scrollTop = progressLog.scrollHeight;
      // Live-Ausgabe des VLM
      progressLive.textContent = j.live || '';
      progressLive.hidden = !j.live;

      if (j.status === 'done') {
        progressPanel.hidden = true;
        lastResult = j.result;
        render(j.result);
        status(`✅ ${j.result.words.length} Wörter erkannt · Engine: ${j.result.engine}` +
               (j.engines_used && j.engines_used.length > 1 ? ` · geprüft mit: ${j.engines_used.join(', ')}` : '') +
               (j.result.translations_error ? ' · ⚠️ Übersetzung unvollständig' : ''));
        scanBtn.disabled = false;
        return;
      }
      if (j.status === 'error') {
        progressPanel.hidden = true;
        status('❌ ' + (j.error || 'Unbekannter Fehler'));
        scanBtn.disabled = false;
        return;
      }
      pollTimer = setTimeout(tick, 800);
    } catch (e) {
      status('❌ ' + e.message);
      scanBtn.disabled = false;
    }
  };
  tick();
}

function render(data) {
  const url = selectedFile ? URL.createObjectURL(selectedFile) : (lastResult && lastResult.image);
  pageImg.onload = () => drawOverlay(data);
  pageImg.src = url;

  transcriptEl.innerHTML = '';
  for (const l of data.lines) {
    const div = document.createElement('div');
    div.className = 'tl';
    div.innerHTML = `<span class="ln">${escapeHtml(l.id)}</span>${escapeHtml(l.text)}`;
    transcriptEl.appendChild(div);
  }
  resultPanel.hidden = false;
  resultPanel.scrollIntoView({ behavior: 'smooth' });
}

function drawOverlay(data) {
  overlay.innerHTML = '';
  const iw = pageImg.naturalWidth, ih = pageImg.naturalHeight;
  overlay.setAttribute('viewBox', `0 0 ${iw} ${ih}`);
  const lineById = Object.fromEntries(data.lines.map(l => [l.id, l.text]));
  for (const w of data.words) {
    if (!w.box) continue;
    const [x0, y0, x1, y1] = w.box;
    const rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
    rect.setAttribute('x', x0); rect.setAttribute('y', y0);
    rect.setAttribute('width', Math.max(2, x1 - x0)); rect.setAttribute('height', Math.max(2, y1 - y0));
    rect.dataset.wid = w.id;
    rect.addEventListener('click', ev => { ev.stopPropagation(); selectWord(w, lineById[w.line] || ''); });
    overlay.appendChild(rect);
  }
}

let currentSel = null;
function selectWord(w, lineText) {
  overlay.querySelectorAll('rect.sel').forEach(r => r.classList.remove('sel'));
  const rect = overlay.querySelector(`rect[data-wid="${w.id}"]`);
  if (rect) rect.classList.add('sel');
  currentSel = w;
  document.getElementById('wp-empty').hidden = true;
  const c = document.getElementById('wp-content');
  c.hidden = false;
  document.getElementById('wp-original').textContent = w.text;
  const showModern = targetMode !== 'english';
  const showEnglish = targetMode !== 'modern';
  document.getElementById('wp-row-modern').style.display = showModern ? '' : 'none';
  document.getElementById('wp-row-english').style.display = showEnglish ? '' : 'none';
  document.getElementById('wp-modern').textContent = w.modern || '—';
  document.getElementById('wp-english').textContent = w.english || '—';
  const noteRow = document.getElementById('wp-note-row');
  if (w.note) { noteRow.hidden = false; document.getElementById('wp-note').textContent = w.note; }
  else noteRow.hidden = true;
  document.getElementById('wp-line').textContent = lineText;
}

document.getElementById('close-panel').addEventListener('click', () => {
  document.getElementById('wp-content').hidden = true;
  document.getElementById('wp-empty').hidden = false;
  overlay.querySelectorAll('rect.sel').forEach(r => r.classList.remove('sel'));
});

function transcriptText(data) {
  return data.lines.map(l => l.text).filter(Boolean).join('\n');
}

document.getElementById('dl-txt').addEventListener('click', () => {
  if (!lastResult) return;
  const blob = new Blob([transcriptText(lastResult)], { type: 'text/plain;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = (lastResult.filename || 'transkript').replace(/\.[^.]+$/, '') + '-transkript.txt';
  a.click();
  URL.revokeObjectURL(a.href);
});

document.getElementById('copy-txt').addEventListener('click', async () => {
  if (!lastResult) return;
  try {
    await navigator.clipboard.writeText(transcriptText(lastResult));
    status('📋 Transkript kopiert.');
  } catch { status('⚠️ Kopieren nicht möglich.'); }
});

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
