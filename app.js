{
'use strict';
const VERSION = 'yw-s-1';
// Model weights are fetched from Hugging Face (CORS-enabled), then cached on the device.
const MODEL_PARTS = ['https://huggingface.co/Instemic/yolo-world-onnx/resolve/main/yolov8s-worldv2.onnx'];
const MODEL_BYTES = 51142204;
const ORT_VER = '1.31.1';
const ORT_SOURCES = ['ort/', `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VER}/dist/`];
// Some things score lower even when right; let them through more easily.
const THR_FACTOR = {'STREET LIGHT': .75, 'TRAFFIC LIGHT': .75, 'PETROL STATION': .7, 'FUEL PUMP': .8, 'BUS STOP': .85, 'TRAFFIC CONE': .85};
const GROUP = {
  vehicle: {c: '--veh', tag: 'VEH'}, people: {c: '--ppl', tag: 'PED'}, road: {c: '--road', tag: 'RD'},
  place: {c: '--place', tag: 'LOC'}, nature: {c: '--nat', tag: 'NAT'}, street: {c: '--misc', tag: 'OBJ'}
};
const NICE = {'PETROL STATION': 'PETROL STN'};

const $ = id => document.getElementById(id);
const css = getComputedStyle(document.documentElement);
const colorOf = g => css.getPropertyValue(GROUP[g]?.c || '--misc').trim() || '#fff';

let vocab = null, ort = null, session = null, backend = '';
let txtTensor = null, active = [];
let source = null; // {kind:'camera'|'video'|'image', el}
let running = false, paused = false, busy = false, stream = null;
let tracks = [], nextId = {}, lastInfer = 0, fpsEMA = 0, msEMA = 0;
let imageDirty = false, wakeLock = null;

const store = {
  get(k, d) { try { const v = localStorage.getItem('oid.' + k); return v === null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem('oid.' + k, JSON.stringify(v)); } catch {} }
};
const settings = { size: store.get('size', 416), sens: store.get('sens', 0.28), on: store.get('on', null) };

/* ---------- loading ---------- */
function showErr(msg) { $('err').textContent = msg; }
function loadScript(src) {
  return new Promise((res, rej) => { const s = document.createElement('script'); s.src = src; s.onload = res; s.onerror = () => rej(new Error('script ' + src)); document.head.appendChild(s); });
}
async function loadOrt() {
  for (const base of ORT_SOURCES) {
    try {
      await loadScript(base + 'ort.all.min.js');
      window.ort.env.wasm.wasmPaths = new URL(base, location.href).href;
      return window.ort;
    } catch (e) { console.warn('ORT source failed', base, e); }
  }
  throw new Error('Could not load the AI runtime (onnxruntime-web).');
}
async function fetchModel(onProgress) {
  let cache = null;
  try { cache = await caches.open('oid-' + VERSION); const hit = await cache.match('model'); if (hit) { onProgress(1, MODEL_BYTES); return new Uint8Array(await hit.arrayBuffer()); } } catch { cache = null; }
  const out = new Uint8Array(MODEL_BYTES); let got = 0;
  for (const part of MODEL_PARTS) {
    const r = await fetch(part);
    if (!r.ok) throw new Error(`Model file missing: ${part} (${r.status})`);
    const reader = r.body.getReader();
    for (;;) {
      const {done, value} = await reader.read(); if (done) break;
      out.set(value, got); got += value.length; onProgress(got / MODEL_BYTES, got);
    }
  }
  if (got !== MODEL_BYTES) throw new Error('Model download incomplete, try again.');
  try { if (cache) await cache.put('model', new Response(out.slice().buffer)); } catch {}
  return out;
}
async function realGpu() {
  try {
    const a = await navigator.gpu?.requestAdapter();
    if (!a || a.isFallbackAdapter || a.info?.isFallbackAdapter) return false;
    return !/swiftshader|llvmpipe|software/i.test(`${a.info?.architecture} ${a.info?.description} ${a.info?.vendor}`);
  } catch { return false; }
}
let modelBytes = null, gpuRuns = 0;
async function makeSession(bytes, noGpu) {
  modelBytes = bytes;
  const forced = new URLSearchParams(location.search).get('ep');
  const tries = forced ? [forced] : [];
  if (!forced && !noGpu && await realGpu()) tries.push('webgpu');
  if (!forced) tries.push('wasm');
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
  let lastErr;
  for (const ep of tries) {
    try {
      const s = await ort.InferenceSession.create(bytes, {executionProviders: [ep], graphOptimizationLevel: 'all'});
      backend = ep.toUpperCase(); return s;
    } catch (e) { lastErr = e; console.warn('EP failed', ep, e); }
  }
  throw lastErr;
}
let loading = null;
function ensureModel() {
  if (loading) return loading;
  $('load').hidden = false; showErr('');
  loading = (async () => {
    const vj = await (await fetch('vocab.json')).json();
    // Each class embedding is stored as int8 (base64) with its own scale.
    const D = vj.dim;
    vocab = vj.classes.map(c => {
      const raw = atob(c.q), emb = new Float32Array(D);
      for (let k = 0; k < D; k++) { const b = raw.charCodeAt(k); emb[k] = (b > 127 ? b - 256 : b) * c.s / 127; }
      return {label: c.label, group: c.group, on: c.on, emb};
    });
    if (!settings.on) settings.on = vocab.filter(c => c.on).map(c => c.label);
    buildChips(); rebuildText();
    const ortP = loadOrt();
    const bytes = await fetchModel((p, b) => { $('bar').firstElementChild.style.width = (p * 100).toFixed(1) + '%'; $('loadTxt').textContent = `${(b / 1e6).toFixed(1)} / ${(MODEL_BYTES / 1e6).toFixed(0)} MB`; });
    ort = await ortP;
    $('loadTxt').textContent = 'starting engine…';
    session = await makeSession(bytes);
    if (store.get('size', null) === null) { settings.size = backend === 'WEBGPU' ? 512 : 416; syncSeg(); }
    $('loadTxt').textContent = 'ready';
  })().catch(e => { loading = null; $('load').hidden = true; showErr('Something went wrong loading the model:\n' + (e && e.message || e) + '\nCheck your connection and try again.'); throw Object.assign(new Error('model'), {handled: true}); });
  return loading;
}

/* ---------- vocabulary / text features ---------- */
function rebuildText() {
  active = vocab.filter(c => settings.on.includes(c.label));
  const n = Math.max(1, active.length);
  const buf = new Float32Array(n * 512);
  (active.length ? active : [vocab[0]]).forEach((c, i) => buf.set(c.emb, i * 512));
  txtTensor = ort ? new ort.Tensor('float32', buf, [1, n, 512]) : buf;
  imageDirty = true;
}
function getTxt() {
  if (!(txtTensor instanceof ort.Tensor)) txtTensor = new ort.Tensor('float32', txtTensor, [1, txtTensor.length / 512, 512]);
  return txtTensor;
}
function buildChips() {
  const box = $('chips'); box.textContent = '';
  for (const c of vocab) {
    const b = document.createElement('button');
    b.className = 'chip'; b.textContent = c.label.toLowerCase().replace(/^./, m => m.toUpperCase());
    b.style.setProperty('--c', colorOf(c.group));
    b.setAttribute('aria-pressed', settings.on.includes(c.label));
    b.onclick = () => {
      const on = settings.on.includes(c.label);
      settings.on = on ? settings.on.filter(x => x !== c.label) : [...settings.on, c.label];
      b.setAttribute('aria-pressed', !on); store.set('on', settings.on); tracks = []; rebuildText();
    };
    box.appendChild(b);
  }
}

/* ---------- sources ---------- */
async function startCamera() {
  try {
    await ensureModel();
    stopSource();
    stream = await navigator.mediaDevices.getUserMedia({audio: false, video: {facingMode: {ideal: 'environment'}, width: {ideal: 1280}, height: {ideal: 720}}});
    const v = $('vid'); v.srcObject = stream; v.loop = false; await v.play();
    source = {kind: 'camera', el: v}; go();
  } catch (e) {
    if (e && (e.name === 'NotAllowedError' || e.name === 'SecurityError')) showErr(window.top !== window ? 'The live camera is blocked inside this preview. Open a video or photo here instead (on iPhone you can choose “Take Video”), or open the hosted https version for live camera.' : 'Camera blocked. Allow camera access for this page in your browser settings (Safari: aA › Website Settings › Camera), or open a video instead.');
    else if (e && e.name === 'NotFoundError') showErr('No camera found on this device.');
    else if (e && !e.handled) showErr('Could not start the camera: ' + (e.message || e));
  }
}
async function openFile(f) {
  if (!f) return;
  try {
    await ensureModel(); stopSource();
    const url = URL.createObjectURL(f);
    if (f.type.startsWith('image/')) {
      const img = new Image(); img.src = url; await img.decode();
      $('vid').hidden = true; source = {kind: 'image', el: img}; imageDirty = true;
    } else {
      const v = $('vid'); v.hidden = false; v.srcObject = null; v.src = url; v.loop = true; await v.play();
      source = {kind: 'video', el: v};
    }
    go();
  } catch (e) { if (!e.handled) showErr('Could not open that file: ' + (e.message || e)); }
}
function stopSource() {
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  const v = $('vid'); v.pause(); v.hidden = false; if (v.src) { URL.revokeObjectURL(v.src); v.removeAttribute('src'); } v.srcObject = null;
  tracks = []; source = null;
}
function srcSize() {
  const e = source.el;
  return source.kind === 'image' ? [e.naturalWidth, e.naturalHeight] : [e.videoWidth, e.videoHeight];
}
function go() {
  $('intro').hidden = true; $('top').hidden = false; $('dock').hidden = false;
  $('bSrc').textContent = source.kind === 'camera' ? 'Video file' : 'Camera';
  paused = false; $('bPause').setAttribute('aria-pressed', 'false'); $('bPause').textContent = 'Pause';
  requestWake();
  if (!running) { running = true; requestAnimationFrame(loop); }
}
async function requestWake() { try { wakeLock = await navigator.wakeLock?.request('screen'); } catch {} }

/* ---------- inference ---------- */
const pre = document.createElement('canvas');
const pctx = pre.getContext('2d', {willReadFrequently: true});
let inBuf = null;
function prepare() {
  const [w, h] = srcSize(); if (!w || !h) return null;
  const S = settings.size, r = S / Math.max(w, h);
  const nw = Math.round(w * r), nh = Math.round(h * r);
  const W = Math.ceil(nw / 32) * 32, H = Math.ceil(nh / 32) * 32;
  const dx = Math.floor((W - nw) / 2), dy = Math.floor((H - nh) / 2);
  if (pre.width !== W || pre.height !== H) { pre.width = W; pre.height = H; }
  pctx.fillStyle = 'rgb(114,114,114)'; pctx.fillRect(0, 0, W, H);
  pctx.drawImage(source.el, dx, dy, nw, nh);
  const d = pctx.getImageData(0, 0, W, H).data, A = W * H;
  if (!inBuf || inBuf.length !== 3 * A) inBuf = new Float32Array(3 * A);
  for (let i = 0, j = 0; i < A; i++, j += 4) { inBuf[i] = d[j] / 255; inBuf[i + A] = d[j + 1] / 255; inBuf[i + 2 * A] = d[j + 2] / 255; }
  return {W, H, r, dx, dy, w, h};
}
function iou(a, b) {
  const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]), x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
  const i = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-6);
}
async function infer() {
  const g = prepare(); if (!g || !active.length) return [];
  const t0 = performance.now();
  const out = await session.run({images: new ort.Tensor('float32', inBuf, [1, 3, g.H, g.W]), txt_feats: getTxt()});
  const o = out[session.outputNames[0]];
  const data = o.data, N = o.dims[1] - 4, A = o.dims[2];
  const ms = performance.now() - t0; msEMA = msEMA ? msEMA * .8 + ms * .2 : ms;
  // GPU watchdog: first run compiles shaders, so judge from the 4th run on.
  if (backend === 'WEBGPU' && ++gpuRuns >= 4 && msEMA > 900) { switchToCpu(); return []; }
  const base = settings.sens, cand = [];
  for (let a = 0; a < A; a++) {
    let best = 0, bc = 0;
    for (let c = 0; c < N; c++) { const s = data[(4 + c) * A + a]; if (s > best) { best = s; bc = c; } }
    const lab = active[bc]; if (!lab) continue;
    if (best < base * (THR_FACTOR[lab.label] || 1)) continue;
    const cx = data[a], cy = data[A + a], bw = data[2 * A + a], bh = data[3 * A + a];
    const x1 = (cx - bw / 2 - g.dx) / g.r, y1 = (cy - bh / 2 - g.dy) / g.r, x2 = (cx + bw / 2 - g.dx) / g.r, y2 = (cy + bh / 2 - g.dy) / g.r;
    const box = [Math.max(0, x1), Math.max(0, y1), Math.min(g.w, x2), Math.min(g.h, y2)];
    if ((box[2] - box[0]) * (box[3] - box[1]) > 0.7 * g.w * g.h) continue; // whole-frame junk
    cand.push({box, score: best, c: bc});
  }
  cand.sort((p, q) => q.score - p.score);
  const keep = [];
  for (const d of cand) {
    if (keep.length >= 60) break;
    if (keep.some(k => k.c === d.c && iou(k.box, d.box) > 0.45)) continue;
    keep.push(d);
  }
  return keep.map(d => ({...d, cls: active[d.c]}));
}
function updateTracks(dets, now) {
  const used = new Set();
  const pairs = [];
  tracks.forEach((t, ti) => dets.forEach((d, di) => { if (t.cls.label === d.cls.label) { const v = iou(t.box, d.box); if (v > 0.25) pairs.push([v, ti, di]); } }));
  pairs.sort((a, b) => b[0] - a[0]);
  const tUsed = new Set();
  for (const [, ti, di] of pairs) {
    if (tUsed.has(ti) || used.has(di)) continue;
    tUsed.add(ti); used.add(di);
    const t = tracks[ti], d = dets[di];
    t.target = d.box; t.score = t.score * .5 + d.score * .5; t.hits++; t.seen = now;
  }
  dets.forEach((d, di) => {
    if (used.has(di)) return;
    const tag = GROUP[d.cls.group]?.tag || 'OBJ';
    nextId[tag] = (nextId[tag] || 0) + 1;
    tracks.push({cls: d.cls, box: d.box.slice(), target: d.box, score: d.score, hits: 1, seen: now, born: now, id: `${tag} ${String(nextId[tag]).padStart(3, '0')}`});
  });
  const gap = 1000 / Math.max(fpsEMA || 3, 0.5);
  const life = source && source.kind === 'image' ? 1e12 : Math.max(700, gap * 2.5);
  tracks = tracks.filter(t => now - t.seen < life);
}
let switching = false;
async function switchToCpu() {
  if (switching) return; switching = true;
  const old = session; session = null;
  try { await old?.release?.(); } catch {}
  session = await makeSession(modelBytes, true); msEMA = 0; switching = false;
}
async function loop(now) {
  if (!running) return;
  requestAnimationFrame(loop);
  draw(now);
  if (!source || paused || busy || !session) return;
  if (source.kind === 'image' && !imageDirty) return;
  if (source.kind !== 'image' && source.el.readyState < 2) return;
  busy = true; imageDirty = false;
  try {
    const dets = await infer();
    const t = performance.now();
    if (source && source.kind === 'image') tracks = [];
    updateTracks(dets, t);
    const dt = t - (lastInfer || t); lastInfer = t;
    if (dt > 0) fpsEMA = fpsEMA ? fpsEMA * .8 + (1000 / dt) * .2 : 1000 / dt;
  } catch (e) { console.error(e); showErr(String(e.message || e)); }
  busy = false;
}

/* ---------- drawing ---------- */
const cv = $('hud'), ctx = cv.getContext('2d');
function fit() {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.round(innerWidth * dpr), h = Math.round(innerHeight * dpr);
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  return dpr;
}
function draw(now) {
  const dpr = fit();
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (!source) return;
  const [w, h] = srcSize(); if (!w) return;
  const sc = Math.max(cv.width / w, cv.height / h), ox = (cv.width - w * sc) / 2, oy = (cv.height - h * sc) / 2;
  if (source.kind === 'image') ctx.drawImage(source.el, ox, oy, w * sc, h * sc);
  const fs = Math.round(11 * dpr), pad = 4 * dpr, counts = {};
  ctx.font = `800 ${fs}px "JetBrains Mono",ui-monospace,Menlo,monospace`;
  ctx.textBaseline = 'top';
  for (const t of tracks) {
    for (let k = 0; k < 4; k++) t.box[k] += (t.target[k] - t.box[k]) * 0.45;
    if (t.hits < 2 && t.score < 0.35 && source.kind !== 'image') continue;
    const fade = Math.max(450, 1000 / Math.max(fpsEMA || 3, 0.5) * 1.5);
    const age = now - t.seen, alpha = source.kind === 'image' ? 1 : Math.max(0, Math.min(1, 1 - (age - fade) / 450));
    if (alpha <= 0) continue;
    counts[t.cls.group] = (counts[t.cls.group] || 0) + 1;
    const x1 = ox + t.box[0] * sc, y1 = oy + t.box[1] * sc, x2 = ox + t.box[2] * sc, y2 = oy + t.box[3] * sc;
    const bw = x2 - x1, bh = y2 - y1, col = colorOf(t.cls.group), L = Math.max(6 * dpr, Math.min(18 * dpr, bw / 4, bh / 4));
    ctx.globalAlpha = alpha * .35; ctx.strokeStyle = col; ctx.lineWidth = 1 * dpr; ctx.strokeRect(x1, y1, bw, bh);
    ctx.globalAlpha = alpha; ctx.lineWidth = 2.5 * dpr; ctx.beginPath();
    ctx.moveTo(x1, y1 + L); ctx.lineTo(x1, y1); ctx.lineTo(x1 + L, y1);
    ctx.moveTo(x2 - L, y1); ctx.lineTo(x2, y1); ctx.lineTo(x2, y1 + L);
    ctx.moveTo(x2, y2 - L); ctx.lineTo(x2, y2); ctx.lineTo(x2 - L, y2);
    ctx.moveTo(x1 + L, y2); ctx.lineTo(x1, y2); ctx.lineTo(x1, y2 - L); ctx.stroke();
    const name = NICE[t.cls.label] && bw < 120 * dpr ? NICE[t.cls.label] : t.cls.label;
    const sub = `${t.id} // ${Math.round(t.score * 100)}%`;
    ctx.font = `800 ${fs}px "JetBrains Mono",ui-monospace,Menlo,monospace`;
    const tw = ctx.measureText(name).width;
    ctx.font = `400 ${Math.round(fs * .85)}px "JetBrains Mono",ui-monospace,Menlo,monospace`;
    const sw = ctx.measureText(sub).width;
    const lw = Math.max(tw, sw) + pad * 2, lh = fs * 2.15 + pad;
    let lx = Math.min(Math.max(0, x1), cv.width - lw), ly = y1 - lh - 2 * dpr;
    if (ly < 0) ly = y1 + 2 * dpr;
    ctx.fillStyle = col; ctx.fillRect(lx, ly, lw, fs + pad * 1.5);
    ctx.fillStyle = 'rgba(6,9,12,.82)'; ctx.fillRect(lx, ly + fs + pad * 1.5, lw, lh - fs - pad * 1.5);
    ctx.fillStyle = '#000'; ctx.font = `800 ${fs}px "JetBrains Mono",ui-monospace,Menlo,monospace`; ctx.fillText(name, lx + pad, ly + pad * .8);
    ctx.fillStyle = '#e9eef2'; ctx.font = `400 ${Math.round(fs * .85)}px "JetBrains Mono",ui-monospace,Menlo,monospace`; ctx.fillText(sub, lx + pad, ly + fs + pad * 2);
  }
  ctx.globalAlpha = 1;
  if (now - (draw.last || 0) > 250) {
    draw.last = now;
    $('clock').textContent = new Date().toLocaleTimeString('en-GB');
    const f = source.kind === 'image' ? 'STILL' : `${fpsEMA.toFixed(1)} FPS`;
    $('perf').innerHTML = '';
    const sp = document.createElement('span'); sp.className = paused ? '' : 'rec'; sp.textContent = paused ? 'PAUSED' : (source.kind === 'camera' ? 'REC' : 'FILE');
    $('perf').append(sp, ` ${backend} // ${settings.size} // ${f} // ${Math.round(msEMA)}MS`);
    $('counts').textContent = Object.entries(GROUP).map(([g, v]) => `${v.tag} ${String(counts[g] || 0).padStart(2, '0')}`).join('\n');
  }
}

/* ---------- UI wiring ---------- */
$('bCam').onclick = startCamera;
$('bFile').onclick = () => $('file').click();
$('file').onchange = e => { openFile(e.target.files[0]); e.target.value = ''; };
$('bSrc').onclick = () => { if (source && source.kind === 'camera') $('file').click(); else startCamera(); };
$('bPause').onclick = () => {
  paused = !paused; $('bPause').setAttribute('aria-pressed', paused); $('bPause').textContent = paused ? 'Resume' : 'Pause';
  if (source && source.kind !== 'image') { paused ? source.el.pause() : source.el.play().catch(() => {}); }
};
$('bSet').onclick = () => $('sheet').classList.add('open');
$('bClose').onclick = () => $('sheet').classList.remove('open');
const seg = $('seg');
function syncSeg() { for (const b of seg.children) b.setAttribute('aria-pressed', +b.dataset.s === settings.size); }
seg.onclick = e => { const b = e.target.closest('button'); if (!b) return; settings.size = +b.dataset.s; store.set('size', settings.size); syncSeg(); imageDirty = true; msEMA = 0; };
$('sens').value = settings.sens; $('sensV').textContent = Math.round(settings.sens * 100) + '%';
$('sens').oninput = e => { settings.sens = +e.target.value; $('sensV').textContent = Math.round(settings.sens * 100) + '%'; store.set('sens', settings.sens); imageDirty = true; };
syncSeg();
document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'visible' && source) requestWake(); });
if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
  $('bCam').disabled = true; $('bCam').textContent = 'Camera needs an https link';
}
window.__oid = {get dbg() { const v = $('vid'); return {busy, paused, running, kind: source && source.kind, rs: v.readyState, vw: v.videoWidth, vh: v.videoHeight, active: active.length, sess: !!session}; }, get tracks() { return tracks; }, get backend() { return backend; }, get ms() { return msEMA; }, get fps() { return fpsEMA; }, ensureModel, startCamera};
}
