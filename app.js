{
'use strict';
const VERSION = 'yw-s-1';
// Detector weights come from Hugging Face (CORS-enabled) and are cached on the device.
const MODEL_URL = 'https://huggingface.co/Instemic/yolo-world-onnx/resolve/main/yolov8s-worldv2.onnx';
const MODEL_BYTES = 51142204;
// Text encoder for "add your own word": CLIP ViT-B/32 text model, weights stored as int8, maths in fp32.
const TEXT_PARTS = ['tw8.pt0','tw8.pt1','tw8.pt2','tw8.pt3','tw8.pt4','tw8.pt5','tw8.pt6','tw8.pt7'];
const TEXT_BYTES = 64676696;
const TOKENIZER_URL = 'https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/tokenizer.json';
const ORT_VER = '1.31.1';
const ORT_SOURCES = ['ort/', `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VER}/dist/`];
// Some things score lower even when right; let them through more easily.
const THR_FACTOR = {'STREET LIGHT': .75, 'TRAFFIC LIGHT': .75, 'PETROL STATION': .7, 'FUEL PUMP': .8, 'BUS STOP': .85, 'TRAFFIC CONE': .85};
const GROUPS = {
  custom: {name: 'Your words', tag: 'USR', c: '#ff4d6d'},
  furniture: {name: 'Furniture & fittings', tag: 'FUR', c: '#ffb547'},
  electronics: {name: 'Tech', tag: 'TEC', c: '#38d6ff'},
  personal: {name: 'Bags & personal things', tag: 'PER', c: '#ff79c6'},
  kitchen: {name: 'Food, drink & kitchen', tag: 'KIT', c: '#ffe14d'},
  stationery: {name: 'Study & stationery', tag: 'STU', c: '#b6f36a'},
  leisure: {name: 'Hobbies & toys', tag: 'FUN', c: '#9d8cff'},
  home: {name: 'Bathroom & cleaning', tag: 'HOM', c: '#5ce1c6'},
  people: {name: 'People & animals', tag: 'LIV', c: '#7dff8a'},
  clothes: {name: 'Clothes & body parts', tag: 'CLO', c: '#e0a3ff', note: 'Off by default: turning these on makes it worse at spotting people.'},
  vehicle: {name: 'Vehicles', tag: 'VEH', c: '#4da3ff'},
  road: {name: 'Road', tag: 'RD', c: '#ffc233'},
  place: {name: 'Places & buildings', tag: 'LOC', c: '#ff7a45'},
  nature: {name: 'Nature', tag: 'NAT', c: '#9be564'},
  street: {name: 'Street objects', tag: 'OBJ', c: '#d7a9ff'}
};
const MODE_NAMES = {room: 'Room', street: 'Street', all: 'All', mine: 'Mine'};
// Mine mode adds these as hidden decoys so a lone custom word isn't forced onto the nearest lookalike.
const DECOYS = ['PERSON', 'CHAIR', 'TABLE', 'SOFA', 'BED', 'TV', 'WINDOW', 'DOOR', 'LAMP', 'PLANT', 'BOTTLE', 'CUP', 'RADIATOR', 'SHELF', 'CUPBOARD', 'PICTURE FRAME', 'CURTAIN', 'RUG', 'LAPTOP', 'PHONE', 'BOOK', 'BOX', 'BACKPACK', 'PILLOW', 'DESK', 'MIRROR', 'CLOCK', 'BIN', 'KEYBOARD', 'PLATE'];
const NICE = {'PETROL STATION': 'PETROL STN', 'CHEST OF DRAWERS': 'DRAWERS'};

const $ = id => document.getElementById(id);
const colorOf = g => (GROUPS[g] || GROUPS.street).c;

let vocab = [], modes = {}, ort = null, session = null, backend = '';
let txtTensor = null, active = [];
let source = null; // {kind:'camera'|'video'|'image', el}
let running = false, paused = false, busy = false, stream = null;
let tracks = [], nextId = {}, lastInfer = 0, fpsEMA = 0, msEMA = 0;
let imageDirty = false, wakeLock = null;

const store = {
  get(k, d) { try { const v = localStorage.getItem('oid2.' + k); return v === null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem('oid2.' + k, JSON.stringify(v)); } catch {} }
};
const settings = {size: store.get('size', 416), sens: store.get('sens', 0.25), mode: store.get('mode', 'room'), on: null};

/* ---------- small helpers ---------- */
function showErr(msg) { $('err').textContent = msg; }
const b64ToF32 = s => { const r = atob(s), u = new Uint8Array(r.length); for (let i = 0; i < r.length; i++) u[i] = r.charCodeAt(i); return new Float32Array(u.buffer); };
const f32ToB64 = f => { const u = new Uint8Array(f.buffer.slice(0)); let s = ''; for (let i = 0; i < u.length; i++) s += String.fromCharCode(u[i]); return btoa(s); };
const title = s => s.toLowerCase().replace(/^./, m => m.toUpperCase());
function loadScript(src) {
  return new Promise((res, rej) => { const s = document.createElement('script'); s.src = src; s.onload = res; s.onerror = () => rej(new Error('script ' + src)); document.head.appendChild(s); });
}
let ortP = null;
function loadOrt() {
  ortP = ortP || (async () => {
    for (const base of ORT_SOURCES) {
      try {
        await loadScript(base + 'ort.all.min.js');
        window.ort.env.wasm.wasmPaths = new URL(base, location.href).href;
        return window.ort;
      } catch (e) { console.warn('ORT source failed', base, e); }
    }
    throw new Error('Could not load the AI runtime (onnxruntime-web).');
  })();
  return ortP;
}
// Download one or more URLs into a single buffer, with progress and an on-device cache.
async function fetchCached(key, urls, total, onProgress) {
  let cache = null;
  try { cache = await caches.open('oid-' + VERSION); const hit = await cache.match(key); if (hit) { onProgress(1, total); return new Uint8Array(await hit.arrayBuffer()); } } catch { cache = null; }
  const out = new Uint8Array(total); let got = 0;
  for (const url of urls) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`Download failed: ${url} (${r.status})`);
    const reader = r.body.getReader();
    for (;;) {
      const {done, value} = await reader.read(); if (done) break;
      if (got + value.length > total) throw new Error('Download size mismatch, try again.');
      out.set(value, got); got += value.length; onProgress(got / total, got);
    }
  }
  if (got !== total) throw new Error('Download incomplete, try again.');
  try { if (cache) await cache.put(key, new Response(out.slice().buffer)); } catch {}
  return out;
}

/* ---------- detector ---------- */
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
    const vj = await (await fetch('vocab.json?v=2')).json();
    modes = vj.modes;
    // Built-in words: int8 embeddings (base64) with one scale each.
    vocab = vj.classes.map(c => {
      const raw = atob(c.q), emb = new Float32Array(vj.dim);
      for (let k = 0; k < vj.dim; k++) { const b = raw.charCodeAt(k); emb[k] = (b > 127 ? b - 256 : b) * c.s / 127; }
      return {label: c.label, group: c.group, emb};
    });
    for (const w of store.get('custom', [])) addCustomClass(w.label, b64ToF32(w.e), false);
    settings.on = new Set(store.get('on', null) || defaultsFor(settings.mode));
    buildChips(); rebuildText(); syncMode();
    loadOrt();
    const bytes = await fetchCached('model', [MODEL_URL], MODEL_BYTES, (p, b) => { $('bar').firstElementChild.style.width = (p * 100).toFixed(1) + '%'; $('loadTxt').textContent = `${(b / 1e6).toFixed(1)} / ${(MODEL_BYTES / 1e6).toFixed(0)} MB`; });
    ort = await loadOrt();
    $('loadTxt').textContent = 'starting engine…';
    session = await makeSession(bytes);
    if (store.get('size', null) === null) { settings.size = backend === 'WEBGPU' ? 512 : 416; syncSeg(); }
    $('loadTxt').textContent = 'ready';
  })().catch(e => { loading = null; $('load').hidden = true; showErr('Something went wrong loading the model:\n' + (e && e.message || e) + '\nCheck your connection and try again.'); throw Object.assign(new Error('model'), {handled: true}); });
  return loading;
}

/* ---------- vocabulary, modes, chips ---------- */
function defaultsFor(mode) {
  if (mode === 'mine') return vocab.filter(c => c.group === 'custom').map(c => c.label);
  const groups = mode === 'all' ? Object.keys(GROUPS).filter(g => g !== 'clothes') : [...(modes[mode] || []), 'custom'];
  return vocab.filter(c => groups.includes(c.group)).map(c => c.label);
}
function rebuildText() {
  active = vocab.filter(c => settings.on.has(c.label));
  if (settings.mode === 'mine' && active.length) {
    const have = new Set(active.map(c => c.label));
    for (const c of vocab) if (DECOYS.includes(c.label) && !have.has(c.label)) active.push({...c, hidden: true});
  }
  const n = Math.max(1, active.length), buf = new Float32Array(n * 512);
  (active.length ? active : [vocab[0]]).forEach((c, i) => buf.set(c.emb, i * 512));
  txtTensor = {buf, n};
  imageDirty = true; tracks = [];
}
function getTxt() {
  if (!(txtTensor instanceof ort.Tensor)) txtTensor = new ort.Tensor('float32', txtTensor.buf, [1, txtTensor.n, 512]);
  return txtTensor;
}
function saveOn() { store.set('on', [...settings.on]); }
function setMode(m) {
  settings.mode = m; store.set('mode', m);
  settings.on = new Set(defaultsFor(m)); saveOn();
  buildChips(); rebuildText(); syncMode();
}
function syncMode() {
  $('bMode').textContent = MODE_NAMES[settings.mode];
  for (const b of $('modeSeg').children) b.setAttribute('aria-pressed', b.dataset.m === settings.mode);
}
function buildChips() {
  const box = $('groups'); box.textContent = '';
  const q = $('filter').value.trim().toLowerCase();
  for (const [g, meta] of Object.entries(GROUPS)) {
    const items = vocab.filter(c => c.group === g && (!q || c.label.toLowerCase().includes(q)));
    if (!items.length) continue;
    const sec = document.createElement('section'); sec.className = 'grp';
    const head = document.createElement('div'); head.className = 'grp-h';
    const nOn = items.filter(c => settings.on.has(c.label)).length;
    const h = document.createElement('span'); h.textContent = `${meta.name} · ${nOn}/${items.length}`;
    const all = document.createElement('button'); all.className = 'mini'; all.textContent = nOn === items.length ? 'None' : 'All';
    all.onclick = () => { const turnOn = nOn !== items.length; items.forEach(c => turnOn ? settings.on.add(c.label) : settings.on.delete(c.label)); saveOn(); buildChips(); rebuildText(); };
    head.append(h, all); sec.append(head);
    if (meta.note) { const p = document.createElement('p'); p.className = 'grp-note'; p.textContent = meta.note; sec.append(p); }
    const chips = document.createElement('div'); chips.className = 'chips';
    for (const c of items) {
      const b = document.createElement('button');
      b.className = 'chip'; b.textContent = title(c.label); b.style.setProperty('--c', meta.c);
      b.setAttribute('aria-pressed', settings.on.has(c.label));
      b.onclick = () => { settings.on.has(c.label) ? settings.on.delete(c.label) : settings.on.add(c.label); saveOn(); buildChips(); rebuildText(); };
      chips.append(b);
      if (g === 'custom') {
        const x = document.createElement('button'); x.className = 'chip-x'; x.textContent = '×'; x.setAttribute('aria-label', 'Remove ' + c.label);
        x.onclick = () => removeCustom(c.label); chips.append(x);
      }
    }
    sec.append(chips); box.append(sec);
  }
}

/* ---------- "add your own word": tokenizer + text encoder, loaded on first use ---------- */
function makeClipTokenizer(tj) {
  const vmap = tj.model.vocab, ranks = new Map();
  tj.model.merges.forEach((m, i) => ranks.set(Array.isArray(m) ? m.join(' ') : m, i));
  const be = {}, bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice(); let n = 0;
  for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n++); }
  bs.forEach((b, i) => { be[b] = String.fromCharCode(cs[i]); });
  const enc = new TextEncoder(), cache = new Map();
  const bpe = w => {
    if (cache.has(w)) return cache.get(w);
    let parts = [...w]; parts[parts.length - 1] += '</w>';
    while (parts.length > 1) {
      let best = -1, br = Infinity;
      for (let i = 0; i < parts.length - 1; i++) { const r = ranks.get(parts[i] + ' ' + parts[i + 1]); if (r !== undefined && r < br) { br = r; best = i; } }
      if (best < 0) break;
      const a = parts[best], b = parts[best + 1], out = [];
      for (let i = 0; i < parts.length; i++) {
        if (i < parts.length - 1 && parts[i] === a && parts[i + 1] === b) { out.push(a + b); i++; } else out.push(parts[i]);
      }
      parts = out;
    }
    cache.set(w, parts); return parts;
  };
  const re = /'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+/gu;
  return text => {
    const t = text.normalize('NFC').replace(/\s+/g, ' ').toLowerCase(), ids = [49406];
    for (const w of t.match(re) || []) for (const p of bpe(Array.from(enc.encode(w), b => be[b]).join(''))) ids.push(vmap[p] ?? 49407);
    ids.push(49407);
    return ids.slice(0, 77);
  };
}
let textBytes = null, tokenize = null;
async function embedWords(words) {
  const status = $('addStatus');
  if (!tokenize) {
    status.textContent = 'Getting the word reader…';
    const tb = await fetchCached('tokenizer', [TOKENIZER_URL], 2224119, () => {});
    tokenize = makeClipTokenizer(JSON.parse(new TextDecoder().decode(tb)));
  }
  if (!textBytes) textBytes = await fetchCached('text', TEXT_PARTS, TEXT_BYTES, (p, b) => { status.textContent = `One-time download for your own words: ${(b / 1e6).toFixed(1)} / ${(TEXT_BYTES / 1e6).toFixed(0)} MB`; });
  status.textContent = 'Learning the words…';
  const o = await loadOrt();
  const ts = await o.InferenceSession.create(textBytes, {executionProviders: ['wasm'], graphOptimizationLevel: 'all'});
  const out = [];
  try {
    for (const w of words) {
      const ids = tokenize(w);
      const r = await ts.run({input_ids: new o.Tensor('int64', BigInt64Array.from(ids, BigInt), [1, ids.length])});
      const e = Float32Array.from(r[ts.outputNames[0]].data); let nrm = 0;
      for (const v of e) nrm += v * v; nrm = Math.sqrt(nrm) || 1;
      for (let i = 0; i < e.length; i++) e[i] /= nrm;
      out.push(e);
    }
  } finally { try { await ts.release(); } catch {} } // free memory: the text model is only needed while adding words
  return out;
}
function addCustomClass(label, emb, persist) {
  vocab = vocab.filter(c => c.label !== label);
  vocab.unshift({label, group: 'custom', emb});
  if (persist) store.set('custom', vocab.filter(c => c.group === 'custom').map(c => ({label: c.label, e: f32ToB64(c.emb)})));
}
function removeCustom(label) {
  vocab = vocab.filter(c => !(c.group === 'custom' && c.label === label));
  settings.on.delete(label); saveOn();
  store.set('custom', vocab.filter(c => c.group === 'custom').map(c => ({label: c.label, e: f32ToB64(c.emb)})));
  buildChips(); rebuildText();
}
let adding = false;
async function addWords() {
  if (adding) return;
  const words = $('addInput').value.split(',').map(s => s.trim().replace(/\s+/g, ' ')).filter(Boolean).slice(0, 10);
  if (!words.length) { $('addStatus').textContent = 'Type something first, like “water bottle” or “PS5 controller”.'; return; }
  adding = true; $('addBtn').disabled = true;
  try {
    await ensureModel();
    const embs = await embedWords(words);
    words.forEach((w, i) => { const label = w.toUpperCase().slice(0, 28); addCustomClass(label, embs[i], true); settings.on.add(label); });
    saveOn(); $('addInput').value = '';
    $('addStatus').textContent = `Added: ${words.join(', ')}. Not being spotted? Switch to Mine mode: looking only for your words makes it far more sensitive.`;
    buildChips(); rebuildText();
  } catch (e) {
    if (!e.handled) $('addStatus').textContent = 'Could not add that: ' + (e.message || e);
  } finally { adding = false; $('addBtn').disabled = false; }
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
    if (e && (e.name === 'NotAllowedError' || e.name === 'SecurityError')) showErr(window.top !== window ? 'The live camera is blocked inside this preview. Open a video or photo here instead, or open the hosted https version for live camera.' : 'Camera blocked. Allow camera access for this page in your browser settings (Safari: aA › Website Settings › Camera), or open a video instead.');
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
  $('bSrc').textContent = source.kind === 'camera' ? 'File' : 'Camera';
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
// Share of the smaller box covered by the other: catches a small box nested inside a big one.
function inside(a, b) {
  const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]), x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
  const i = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  return i / (Math.min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])) + 1e-6);
}
async function infer() {
  const g = prepare(); if (!g || !active.length) return [];
  const cls = active, t0 = performance.now();
  const out = await session.run({images: new ort.Tensor('float32', inBuf, [1, 3, g.H, g.W]), txt_feats: getTxt()});
  if (cls !== active) return []; // word list changed mid-run
  const o = out[session.outputNames[0]];
  const data = o.data, N = o.dims[1] - 4, A = o.dims[2];
  const ms = performance.now() - t0; msEMA = msEMA ? msEMA * .8 + ms * .2 : ms;
  // GPU watchdog: first run compiles shaders, so judge from the 4th run on.
  if (backend === 'WEBGPU' && ++gpuRuns >= 4 && msEMA > 900) { switchToCpu(); return []; }
  const base = settings.sens, cand = [];
  for (let a = 0; a < A; a++) {
    let best = 0, bc = 0;
    for (let c = 0; c < N; c++) { const s = data[(4 + c) * A + a]; if (s > best) { best = s; bc = c; } }
    const lab = cls[bc]; if (!lab || lab.hidden) continue;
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
    if (keep.some(k => (k.c === d.c && (iou(k.box, d.box) > 0.45 || inside(k.box, d.box) > 0.8)) || iou(k.box, d.box) > 0.85)) continue;
    keep.push(d);
  }
  return keep.map(d => ({...d, cls: cls[d.c]}));
}
// Tracks keep a running vote over labels so a box doesn't flicker between e.g. MUG and CUP.
function updateTracks(dets, now) {
  const used = new Set(), tUsed = new Set(), pairs = [];
  tracks.forEach((t, ti) => dets.forEach((d, di) => { const v = iou(t.box, d.box); if (v > 0.3) pairs.push([v + (t.cls.label === d.cls.label ? 1 : 0), ti, di]); }));
  pairs.sort((a, b) => b[0] - a[0]);
  for (const [, ti, di] of pairs) {
    if (tUsed.has(ti) || used.has(di)) continue;
    tUsed.add(ti); used.add(di);
    const t = tracks[ti], d = dets[di];
    for (const k in t.votes) t.votes[k] *= 0.7;
    t.votes[d.cls.label] = (t.votes[d.cls.label] || 0) + d.score;
    t.clsBy[d.cls.label] = d.cls;
    const top = Object.keys(t.votes).reduce((a, b) => t.votes[a] >= t.votes[b] ? a : b);
    t.cls = t.clsBy[top];
    t.target = d.box; t.score = t.score * .5 + d.score * .5; t.hits++; t.seen = now;
  }
  dets.forEach((d, di) => {
    if (used.has(di)) return;
    const tag = GROUPS[d.cls.group]?.tag || 'OBJ';
    nextId[tag] = (nextId[tag] || 0) + 1;
    tracks.push({cls: d.cls, votes: {[d.cls.label]: d.score}, clsBy: {[d.cls.label]: d.cls}, box: d.box.slice(), target: d.box, score: d.score, hits: 1, seen: now, id: `${tag} ${String(nextId[tag]).padStart(3, '0')}`});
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
const FONT = '"JetBrains Mono",ui-monospace,Menlo,monospace';
function draw(now) {
  const dpr = fit();
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (!source) return;
  const [w, h] = srcSize(); if (!w) return;
  const sc = Math.max(cv.width / w, cv.height / h), ox = (cv.width - w * sc) / 2, oy = (cv.height - h * sc) / 2;
  if (source.kind === 'image') ctx.drawImage(source.el, ox, oy, w * sc, h * sc);
  const fs = Math.round(11 * dpr), pad = 4 * dpr, counts = {};
  ctx.textBaseline = 'top';
  const shown = [];
  for (const t of tracks) {
    for (let k = 0; k < 4; k++) t.box[k] += (t.target[k] - t.box[k]) * 0.45;
    if (t.hits < 2 && t.score < 0.35 && source.kind !== 'image') continue;
    const fade = Math.max(450, 1000 / Math.max(fpsEMA || 3, 0.5) * 1.5);
    const age = now - t.seen, alpha = source.kind === 'image' ? 1 : Math.max(0, Math.min(1, 1 - (age - fade) / 450));
    if (alpha > 0) shown.push([t, alpha]);
  }
  shown.sort((a, b) => a[0].score - b[0].score); // most confident drawn last, on top
  for (const [t, alpha] of shown) {
    counts[t.cls.label] = (counts[t.cls.label] || 0) + 1;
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
    ctx.font = `800 ${fs}px ${FONT}`; const tw = ctx.measureText(name).width;
    ctx.font = `400 ${Math.round(fs * .85)}px ${FONT}`; const sw = ctx.measureText(sub).width;
    const lw = Math.max(tw, sw) + pad * 2, lh = fs * 2.15 + pad;
    let lx = Math.min(Math.max(0, x1), cv.width - lw), ly = y1 - lh - 2 * dpr;
    if (ly < 0) ly = y1 + 2 * dpr;
    ctx.fillStyle = col; ctx.fillRect(lx, ly, lw, fs + pad * 1.5);
    ctx.fillStyle = 'rgba(6,9,12,.82)'; ctx.fillRect(lx, ly + fs + pad * 1.5, lw, lh - fs - pad * 1.5);
    ctx.fillStyle = '#000'; ctx.font = `800 ${fs}px ${FONT}`; ctx.fillText(name, lx + pad, ly + pad * .8);
    ctx.fillStyle = '#e9eef2'; ctx.font = `400 ${Math.round(fs * .85)}px ${FONT}`; ctx.fillText(sub, lx + pad, ly + fs + pad * 2);
  }
  ctx.globalAlpha = 1;
  if (now - (draw.last || 0) > 250) {
    draw.last = now;
    $('clock').textContent = new Date().toLocaleTimeString('en-GB');
    const f = source.kind === 'image' ? 'STILL' : `${fpsEMA.toFixed(1)} FPS`;
    $('perf').innerHTML = '';
    const sp = document.createElement('span'); sp.className = paused ? '' : 'rec'; sp.textContent = paused ? 'PAUSED' : (source.kind === 'camera' ? 'REC' : 'FILE');
    $('perf').append(sp, ` ${backend} // ${settings.size} // ${f} // ${Math.round(msEMA)}MS`);
    const list = Object.entries(counts).sort((a, b) => b[1] - a[1]).slice(0, 6).map(([k, n]) => (n > 1 ? `${k} ×${n}` : k));
    const nWords = active.filter(c => !c.hidden).length;
    $('counts').textContent = `${MODE_NAMES[settings.mode].toUpperCase()} // ${nWords} WORDS\n` + (nWords ? `IN VIEW ${String(shown.length).padStart(2, '0')}` + (list.length ? '\n' + list.join('\n') : '') : 'ADD WORDS IN SETTINGS');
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
$('bMode').onclick = () => {
  if (!vocab.length) return;
  const order = ['room', 'street', 'all', ...(vocab.some(c => c.group === 'custom') ? ['mine'] : [])];
  setMode(order[(order.indexOf(settings.mode) + 1) % order.length]);
};
$('modeSeg').onclick = e => { const b = e.target.closest('button'); if (b && vocab.length) setMode(b.dataset.m); };
$('bSet').onclick = () => { $('sheet').classList.add('open'); ensureModel().catch(() => {}); };
$('bClose').onclick = () => $('sheet').classList.remove('open');
$('filter').oninput = () => buildChips();
$('addBtn').onclick = addWords;
$('addInput').onkeydown = e => { if (e.key === 'Enter') { e.preventDefault(); addWords(); } };
const seg = $('seg');
function syncSeg() { for (const b of seg.children) b.setAttribute('aria-pressed', +b.dataset.s === settings.size); }
seg.onclick = e => { const b = e.target.closest('button'); if (!b) return; settings.size = +b.dataset.s; store.set('size', settings.size); syncSeg(); imageDirty = true; msEMA = 0; };
$('sens').value = settings.sens; $('sensV').textContent = Math.round(settings.sens * 100) + '%';
$('sens').oninput = e => { settings.sens = +e.target.value; $('sensV').textContent = Math.round(settings.sens * 100) + '%'; store.set('sens', settings.sens); imageDirty = true; };
syncSeg(); $('bMode').textContent = MODE_NAMES[settings.mode];
document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'visible' && source) requestWake(); });
if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
  $('bCam').disabled = true; $('bCam').textContent = 'Camera needs an https link';
}
window.__oid = {get dbg() { const v = $('vid'); return {busy, paused, running, kind: source && source.kind, rs: v.readyState, vw: v.videoWidth, vh: v.videoHeight, active: active.filter(c => !c.hidden).length, hidden: active.filter(c => c.hidden).length, sess: !!session, mode: settings.mode}; }, get tracks() { return tracks; }, get backend() { return backend; }, get ms() { return msEMA; }, get fps() { return fpsEMA; }, get vocab() { return vocab; }, ensureModel, startCamera, embedWords};
}
