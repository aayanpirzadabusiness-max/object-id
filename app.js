{
'use strict';
/* Live Object ID v3
   Main detector: YOLO26 (COCO, 80 everyday things), very precise and NMS-free.
   Extras: YOLOE-11s with the Objects365 vocabulary, run every few frames, adds office/home things COCO lacks
   (desk, shelf, printer, whiteboard, lamp, kettle, coffee machine, bin, radiator ...).
   People: a FairFace classifier guesses man / woman once per person, then the answer is kept.
   All weights are downloaded once from Hugging Face (pinned versions) and cached on the phone. */
const VERSION = 'v3';
const HF = (repo, sha, path) => `https://huggingface.co/${repo}/resolve/${sha}/${path}`;
const MODELS = {
  n: {name: 'YOLO26-N', url: HF('onnx-community/yolo26n-ONNX', 'a8dc7e14743e1cea8ccd493bd99b4c2827de1acf', 'onnx/model.onnx'), bytes: 9890454, thr: 0.25},
  s: {name: 'YOLO26-S', url: HF('onnx-community/yolo26s-ONNX', '37669b009f416cb1df28751257d6ec5f8e4b4e20', 'onnx/model.onnx'), bytes: 38239663, thr: 0.3}
};
const EXTRA = {url: HF('wide-video/yoloe-11-Objects365-v1.0.0', '93d84d557920494a1070fe0dbd71a87be339d89a', 'yoloe-11s-seg-object365.onnx'), bytes: 38497746, thr: 0.38};
const GENDER = {url: HF('onnx-community/fairface_gender_image_detection-ONNX', '8e2913896361751b45f598ab1bcd914541a51ee2', 'onnx/model_q4.onnx'), bytes: 56757898};
const ORT_VER = '1.31.1';
const ORT_SOURCES = [`https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VER}/dist/`];
const O365_NAMES = 'Person|Sneakers|Chair|Other Shoes|Hat|Car|Lamp|Glasses|Bottle|Desk|Cup|Street Lights|Cabinet/shelf|Handbag/Satchel|Bracelet|Plate|Picture/Frame|Helmet|Book|Gloves|Storage box|Boat|Leather Shoes|Flower|Bench|Potted Plant|Bowl/Basin|Flag|Pillow|Boots|Vase|Microphone|Necklace|Ring|SUV|Wine Glass|Belt|Monitor/TV|Backpack|Umbrella|Traffic Light|Speaker|Watch|Tie|Trash bin Can|Slippers|Bicycle|Stool|Barrel/bucket|Van|Couch|Sandals|Basket|Drum|Pen/Pencil|Bus|Wild Bird|High Heels|Motorcycle|Guitar|Carpet|Cell Phone|Bread|Camera|Canned|Truck|Traffic cone|Cymbal|Lifesaver|Towel|Stuffed Toy|Candle|Sailboat|Laptop|Awning|Bed|Faucet|Tent|Horse|Mirror|Power outlet|Sink|Apple|Air Conditioner|Knife|Hockey Stick|Paddle|Pickup Truck|Fork|Traffic Sign|Balloon|Tripod|Dog|Spoon|Clock|Pot|Cow|Cake|Dining Table|Sheep|Hanger|Blackboard/Whiteboard|Napkin|Other Fish|Orange/Tangerine|Toiletry|Keyboard|Tomato|Lantern|Machinery Vehicle|Fan|Green Vegetables|Banana|Baseball Glove|Airplane|Mouse|Train|Pumpkin|Soccer|Skiboard|Luggage|Nightstand|Tea pot|Telephone|Trolley|Head Phone|Sports Car|Stop Sign|Dessert|Scooter|Stroller|Crane|Remote|Refrigerator|Oven|Lemon|Duck|Baseball Bat|Surveillance Camera|Cat|Jug|Broccoli|Piano|Pizza|Elephant|Skateboard|Surfboard|Gun|Skating and Skiing shoes|Gas stove|Donut|Bow Tie|Carrot|Toilet|Kite|Strawberry|Other Balls|Shovel|Pepper|Computer Box|Toilet Paper|Cleaning Products|Chopsticks|Microwave|Pigeon|Baseball|Cutting/chopping Board|Coffee Table|Side Table|Scissors|Marker|Pie|Ladder|Snowboard|Cookies|Radiator|Fire Hydrant|Basketball|Zebra|Grape|Giraffe|Potato|Sausage|Tricycle|Violin|Egg|Fire Extinguisher|Candy|Fire Truck|Billiards|Converter|Bathtub|Wheelchair|Golf Club|Briefcase|Cucumber|Cigar/Cigarette|Paint Brush|Pear|Heavy Truck|Hamburger|Extractor|Extension Cord|Tong|Tennis Racket|Folder|American Football|earphone|Mask|Kettle|Tennis|Ship|Swing|Coffee Machine|Slide|Carriage|Onion|Green beans|Projector|Frisbee|Washing Machine/Drying Machine|Chicken|Printer|Watermelon|Saxophone|Tissue|Toothbrush|Ice cream|Hot-air balloon|Cello|French Fries|Scale|Trophy|Cabbage|Hot dog|Blender|Peach|Rice|Wallet/Purse|Volleyball|Deer|Goose|Tape|Tablet|Cosmetics|Trumpet|Pineapple|Golf Ball|Ambulance|Parking meter|Mango|Key|Hurdle|Fishing Rod|Medal|Flute|Brush|Penguin|Megaphone|Corn|Lettuce|Garlic|Swan|Helicopter|Green Onion|Sandwich|Nuts|Speed Limit Sign|Induction Cooker|Broom|Trombone|Plum|Rickshaw|Goldfish|Kiwi fruit|Router/modem|Poker Card|Toaster|Shrimp|Sushi|Cheese|Notepaper|Cherry|Pliers|CD|Pasta|Hammer|Cue|Avocado|Hamimelon|Flask|Mushroom|Screwdriver|Soap|Recorder|Bear|Eggplant|Board Eraser|Coconut|Tape Measure/Ruler|Pig|Showerhead|Globe|Chips|Steak|Crosswalk Sign|Stapler|Camel|Formula 1|Pomegranate|Dishwasher|Crab|Hoverboard|Meat ball|Rice Cooker|Tuba|Calculator|Papaya|Antelope|Parrot|Seal|Butterfly|Dumbbell|Donkey|Lion|Urinal|Dolphin|Electric Drill|Hair Dryer|Egg tart|Jellyfish|Treadmill|Lighter|Grapefruit|Game board|Mop|Radish|Baozi|Target|French|Spring Rolls|Monkey|Rabbit|Pencil Case|Yak|Red Cabbage|Binoculars|Asparagus|Barbell|Scallop|Noddles|Comb|Dumpling|Oyster|Table Tennis paddle|Cosmetics Brush/Eyeliner Pencil|Chainsaw|Eraser|Lobster|Durian|Okra|Lipstick|Cosmetics Mirror|Curling|Table Tennis'.split('|'); // extra detector's class order
// WebGL engine (TensorFlow.js): Safari's reliable graphics path, used when WebGPU is missing or wrong.
// The same models, converted; files live next to this page: yn = YOLO26-N, ys = YOLO26-S, ye = extra objects.
const TFJS_URL = 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js';
const TF_TAG = {n: 'yn', s: 'ys'}, TFV = 'v4';
// Reference outputs on a fixed test pattern, used to check the phone's WebGL gives the right numbers.
const TF_FP = {"yn":{"i":[0,211,422,633,844,1055,1266,1477,1688,1899,2110,2321,2532,2743,2954,3165,3376,3587,3798,4009,4220,4431,4642,4853,5064,5275,5486,5697,5908,6119,6330,6541,6752,6963,7174,7385,7596,7807,8018,8229],"v":[-11.875,-13.588,-10.947,-15.286,-13.849,-13.605,-15.32,-14.803,-12.517,-15.675,-13.421,-14.558,-15.629,-15.194,-15.374,-16.01,-12.705,-14.437,-14.453,-14.464,-13.787,-15.073,-12.778,-15.203,-15.386,-13.346,-16.186,-15.363,-14.711,-13.498,-13.169,-12.568,-12.069,-9.95,-11.228,-10.593,-15.808,-13.909,-10.329,-14.482],"bi":[8110,8157,8106,8160,8112,8102,8099,8199],"b":[[38.6,0.8,602.5,465.7],[436.3,6.8,638.8,522.7],[4.6,1.9,507.9,414.9],[0.3,44.4,60.7,426.7],[34.6,0.5,622.8,456.4],[1.8,2.1,213.7,355.5],[567.5,2.5,639.8,326.3],[575.0,65.7,639.8,509.5]]},"ys":{"i":[0,211,422,633,844,1055,1266,1477,1688,1899,2110,2321,2532,2743,2954,3165,3376,3587,3798,4009,4220,4431,4642,4853,5064,5275,5486,5697,5908,6119,6330,6541,6752,6963,7174,7385,7596,7807,8018,8229],"v":[-12.882,-14.521,-15.283,-13.04,-15.916,-17.073,-13.716,-13.912,-18.931,-16.29,-15.759,-17.876,-15.267,-17.413,-21.464,-17.189,-18.476,-17.736,-12.893,-19.006,-15.652,-14.534,-8.577,-15.846,-12.836,-17.078,-16.243,-13.4,-18.155,-18.136,-14.248,-13.458,-11.858,-10.061,-15.884,-12.242,-16.664,-14.738,-8.472,-14.589],"bi":[8160,7920,8320,8020,8240,8149,7120,8081],"b":[[0.3,34.9,32.9,607.4],[0.4,580.6,32.2,639.7],[0.4,422.4,32.5,637.9],[0.4,1.7,32.3,122.9],[0.5,249.6,32.3,604.7],[24.3,0.2,616.2,626.9],[0.2,257.8,32.2,320.3],[1.1,3.2,63.7,291.0]]}};
const S = 640; // both detectors take a 640x640 letterboxed frame

const GROUPS = {
  people: {name: 'People', tag: 'BIO', c: '#7dff8a'},
  tech: {name: 'Tech & screens', tag: 'TEC', c: '#38d6ff'},
  furniture: {name: 'Furniture', tag: 'FUR', c: '#ffb547'},
  kitchen: {name: 'Kitchen, food & drink', tag: 'KIT', c: '#ffe14d'},
  stationery: {name: 'Office & stationery', tag: 'OFC', c: '#b6f36a'},
  home: {name: 'Home & bathroom', tag: 'HOM', c: '#5ce1c6'},
  personal: {name: 'Bags & personal things', tag: 'PER', c: '#ff79c6'},
  leisure: {name: 'Sport, toys & music', tag: 'FUN', c: '#9d8cff'},
  animal: {name: 'Animals', tag: 'ANI', c: '#c6ff5c'},
  vehicle: {name: 'Vehicles', tag: 'VEH', c: '#4da3ff'},
  street: {name: 'Street', tag: 'STR', c: '#ffc233'}
};
const MODE_GROUPS = {
  indoor: ['people', 'tech', 'furniture', 'kitchen', 'stationery', 'home', 'personal', 'leisure', 'animal'],
  street: ['people', 'vehicle', 'street', 'animal', 'personal'],
  all: Object.keys(GROUPS)
};
const MODE_NAMES = {indoor: 'Indoor', street: 'Street', all: 'All'};

// Main detector classes (COCO order) -> [label, group]
const COCO = [['PERSON', 'people'], ['BIKE', 'vehicle'], ['CAR', 'vehicle'], ['MOTORBIKE', 'vehicle'], ['PLANE', 'vehicle'], ['BUS', 'vehicle'], ['TRAIN', 'vehicle'], ['TRUCK', 'vehicle'], ['BOAT', 'vehicle'],
  ['TRAFFIC LIGHT', 'street'], ['FIRE HYDRANT', 'street'], ['STOP SIGN', 'street'], ['PARKING METER', 'street'], ['BENCH', 'street'],
  ['BIRD', 'animal'], ['CAT', 'animal'], ['DOG', 'animal'], ['HORSE', 'animal'], ['SHEEP', 'animal'], ['COW', 'animal'], ['ELEPHANT', 'animal'], ['BEAR', 'animal'], ['ZEBRA', 'animal'], ['GIRAFFE', 'animal'],
  ['BACKPACK', 'personal'], ['UMBRELLA', 'personal'], ['HANDBAG', 'personal'], ['TIE', 'personal'], ['SUITCASE', 'personal'],
  ['FRISBEE', 'leisure'], ['SKIS', 'leisure'], ['SNOWBOARD', 'leisure'], ['BALL', 'leisure'], ['KITE', 'leisure'], ['BASEBALL BAT', 'leisure'], ['BASEBALL GLOVE', 'leisure'], ['SKATEBOARD', 'leisure'], ['SURFBOARD', 'leisure'], ['TENNIS RACKET', 'leisure'],
  ['BOTTLE', 'kitchen'], ['WINE GLASS', 'kitchen'], ['CUP', 'kitchen'], ['FORK', 'kitchen'], ['KNIFE', 'kitchen'], ['SPOON', 'kitchen'], ['BOWL', 'kitchen'],
  ['BANANA', 'kitchen'], ['APPLE', 'kitchen'], ['SANDWICH', 'kitchen'], ['ORANGE', 'kitchen'], ['BROCCOLI', 'kitchen'], ['CARROT', 'kitchen'], ['HOT DOG', 'kitchen'], ['PIZZA', 'kitchen'], ['DOUGHNUT', 'kitchen'], ['CAKE', 'kitchen'],
  ['CHAIR', 'furniture'], ['SOFA', 'furniture'], ['PLANT', 'furniture'], ['BED', 'furniture'], ['TABLE', 'furniture'], ['TOILET', 'home'],
  ['TV', 'tech'], ['LAPTOP', 'tech'], ['MOUSE', 'tech'], ['REMOTE', 'tech'], ['KEYBOARD', 'tech'], ['PHONE', 'tech'],
  ['MICROWAVE', 'kitchen'], ['OVEN', 'kitchen'], ['TOASTER', 'kitchen'], ['SINK', 'kitchen'], ['FRIDGE', 'kitchen'],
  ['BOOK', 'stationery'], ['CLOCK', 'furniture'], ['VASE', 'furniture'], ['SCISSORS', 'stationery'], ['TEDDY BEAR', 'leisure'], ['HAIR DRYER', 'home'], ['TOOTHBRUSH', 'home']];
// Extra detector (Objects365 names) -> [label, group]; only things the main detector does not already cover.
const O365 = {
  'Desk': ['DESK', 'furniture'], 'Coffee Table': ['COFFEE TABLE', 'furniture'], 'Side Table': ['SIDE TABLE', 'furniture'], 'Nightstand': ['BEDSIDE TABLE', 'furniture'],
  'Cabinet/shelf': ['SHELF / CABINET', 'furniture'], 'Lamp': ['LAMP', 'furniture'], 'Picture/Frame': ['PICTURE', 'furniture'], 'Pillow': ['PILLOW', 'furniture'],
  'Mirror': ['MIRROR', 'furniture'], 'Carpet': ['RUG', 'furniture'], 'Stool': ['STOOL', 'furniture'], 'Candle': ['CANDLE', 'furniture'], 'Flower': ['FLOWERS', 'furniture'],
  'Printer': ['PRINTER', 'tech'], 'Head Phone': ['HEADPHONES', 'tech'], 'earphone': ['EARPHONES', 'tech'], 'Speaker': ['SPEAKER', 'tech'], 'Router/modem': ['ROUTER', 'tech'],
  'Projector': ['PROJECTOR', 'tech'], 'Telephone': ['DESK PHONE', 'tech'], 'Tablet': ['TABLET', 'tech'], 'Camera': ['CAMERA', 'tech'], 'Microphone': ['MICROPHONE', 'tech'],
  'Surveillance Camera': ['CCTV CAMERA', 'tech'], 'Extension Cord': ['EXTENSION LEAD', 'tech'], 'Converter': ['ADAPTER', 'tech'],
  'Blackboard/Whiteboard': ['WHITEBOARD', 'stationery'], 'Pen/Pencil': ['PEN', 'stationery'], 'Marker': ['MARKER', 'stationery'], 'Folder': ['FOLDER', 'stationery'],
  'Stapler': ['STAPLER', 'stationery'], 'Calculator': ['CALCULATOR', 'stationery'], 'Notepaper': ['NOTES', 'stationery'], 'Tape': ['TAPE', 'stationery'],
  'Kettle': ['KETTLE', 'kitchen'], 'Coffee Machine': ['COFFEE MACHINE', 'kitchen'], 'Plate': ['PLATE', 'kitchen'], 'Jug': ['JUG', 'kitchen'], 'Tea pot': ['TEAPOT', 'kitchen'],
  'Pot': ['POT', 'kitchen'], 'Blender': ['BLENDER', 'kitchen'], 'Gas stove': ['HOB', 'kitchen'], 'Induction Cooker': ['HOB', 'kitchen'], 'Rice Cooker': ['RICE COOKER', 'kitchen'],
  'Cutting/chopping Board': ['CHOPPING BOARD', 'kitchen'], 'Dishwasher': ['DISHWASHER', 'kitchen'], 'Extractor': ['EXTRACTOR FAN', 'kitchen'], 'Faucet': ['TAP', 'kitchen'],
  'Storage box': ['BOX', 'home'], 'Trash bin Can': ['BIN', 'home'], 'Air Conditioner': ['AIR CON', 'home'], 'Fan': ['FAN', 'home'], 'Power outlet': ['PLUG SOCKET', 'home'],
  'Towel': ['TOWEL', 'home'], 'Radiator': ['RADIATOR', 'home'], 'Tissue': ['TISSUES', 'home'], 'Washing Machine/Drying Machine': ['WASHING MACHINE', 'home'],
  'Fire Extinguisher': ['FIRE EXTINGUISHER', 'home'], 'Toiletry': ['TOILETRIES', 'home'], 'Cleaning Products': ['CLEANING SPRAY', 'home'], 'Basket': ['BASKET', 'home'],
  'Barrel/bucket': ['BUCKET', 'home'], 'Hanger': ['HANGER', 'home'], 'Mop': ['MOP', 'home'], 'Broom': ['BROOM', 'home'], 'Ladder': ['LADDER', 'home'],
  'Glasses': ['GLASSES', 'personal'], 'Watch': ['WATCH', 'personal'], 'Hat': ['HAT', 'personal'], 'Sneakers': ['TRAINERS', 'personal'], 'Other Shoes': ['SHOES', 'personal'],
  'Leather Shoes': ['SHOES', 'personal'], 'Boots': ['BOOTS', 'personal'], 'Slippers': ['SLIPPERS', 'personal'], 'Wallet/Purse': ['WALLET', 'personal'], 'Key': ['KEYS', 'personal'],
  'Guitar': ['GUITAR', 'leisure'], 'Piano': ['PIANO', 'leisure'], 'Dumbbell': ['DUMBBELL', 'leisure'],
  'Street Lights': ['STREET LIGHT', 'street'], 'Traffic Sign': ['ROAD SIGN', 'street'], 'Traffic cone': ['TRAFFIC CONE', 'street'], 'Awning': ['AWNING', 'street'],
  'Crosswalk Sign': ['CROSSING SIGN', 'street'], 'Speed Limit Sign': ['SPEED SIGN', 'street'], 'Flag': ['FLAG', 'street'], 'Trolley': ['TROLLEY', 'street'],
  'Van': ['VAN', 'vehicle'], 'SUV': ['SUV', 'vehicle'], 'Pickup Truck': ['PICKUP', 'vehicle'], 'Sports Car': ['SPORTS CAR', 'vehicle'], 'Machinery Vehicle': ['DIGGER', 'vehicle'],
  'Fire Truck': ['FIRE ENGINE', 'vehicle'], 'Ambulance': ['AMBULANCE', 'vehicle'], 'Heavy Truck': ['LORRY', 'vehicle'], 'Scooter': ['SCOOTER', 'vehicle'],
  'Stroller': ['PUSHCHAIR', 'vehicle'], 'Wheelchair': ['WHEELCHAIR', 'vehicle']
};
// An extra label that is a more precise name for a main-detector box replaces that box's name instead of adding a second box.
const REFINES = {'DESK': ['TABLE'], 'COFFEE TABLE': ['TABLE'], 'SIDE TABLE': ['TABLE'], 'BEDSIDE TABLE': ['TABLE'], 'STOOL': ['CHAIR'],
  'VAN': ['CAR', 'TRUCK'], 'SUV': ['CAR'], 'PICKUP': ['CAR', 'TRUCK'], 'SPORTS CAR': ['CAR'], 'AMBULANCE': ['CAR', 'TRUCK', 'BUS'], 'FIRE ENGINE': ['TRUCK'], 'LORRY': ['TRUCK'],
  'SCOOTER': ['MOTORBIKE'], 'DIGGER': ['TRUCK']};
const DESK_TECH = new Set(['LAPTOP', 'KEYBOARD', 'MOUSE', 'TV', 'MONITOR', 'PRINTER', 'DESK PHONE']);

const $ = id => document.getElementById(id);
const colorOf = g => (GROUPS[g] || GROUPS.street).c;
const title = s => s.toLowerCase().replace(/^./, m => m.toUpperCase());

let ort = null, det = null, extra = null, gender = null, backend = '', whyCpu = '';
let useTf = false, tfReason = '', slowSwitched = false, modelKey = 'n', extraIdx = [], extraLab = [], cocoMask = [], swapping = false;
let source = null; // {kind:'camera'|'video'|'image', el}
let running = false, paused = false, busy = false, stream = null;
let tracks = [], nextId = {}, lastInfer = 0, fpsEMA = 0, msEMA = 0, xmsEMA = 0, gmsEMA = 0, lastExtra = -1e9, lastGender = 0, cycles = 0;
let imageDirty = false, wakeLock = null, status = '';

const store = {
  get(k, d) { try { const v = localStorage.getItem('oid3.' + k); return v === null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem('oid3.' + k, JSON.stringify(v)); } catch {} }
};
const settings = {
  mode: store.get('mode', 'indoor'), quality: store.get('quality', 'auto'), sens: store.get('sens', 0.5),
  extras: store.get('extras', true), gender: store.get('gender', null), off: new Set(store.get('off', []))
};
const qs = new URLSearchParams(location.search);
const genderOn = () => settings.gender === null ? !!gpuOk : settings.gender;

/* ---------- helpers ---------- */
function showErr(msg) { $('err').textContent = msg; }
function loadScript(src) {
  return new Promise((res, rej) => { const s = document.createElement('script'); s.src = src; s.crossOrigin = 'anonymous'; s.onload = res; s.onerror = () => rej(new Error('script ' + src)); document.head.appendChild(s); });
}
let ortP = null;
function loadOrt() {
  ortP = ortP || (async () => {
    for (const base of ORT_SOURCES) {
      try {
        await loadScript(base + 'ort.all.min.js');
        window.ort.env.wasm.wasmPaths = new URL(base, location.href).href;
        window.ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
        return window.ort;
      } catch (e) { console.warn('ORT source failed', base, e); }
    }
    throw new Error('Could not load the AI runtime (onnxruntime-web).');
  })();
  return ortP;
}
// Download into one buffer with progress, keeping a copy in the on-device cache.
async function fetchCached(url, total, onProgress) {
  let cache = null;
  try { cache = await caches.open('oid-' + VERSION); const hit = await cache.match(url); if (hit) { const b = new Uint8Array(await hit.arrayBuffer()); if (b.length === total) { onProgress(1, total); return b; } } } catch { cache = null; }
  const r = await fetch(url);
  if (!r.ok) throw new Error(`Download failed (${r.status})`);
  const out = new Uint8Array(total); let got = 0;
  const reader = r.body.getReader();
  for (;;) {
    const {done, value} = await reader.read(); if (done) break;
    if (got + value.length > total) throw new Error('Download size mismatch, try again.');
    out.set(value, got); got += value.length; onProgress(got / total, got);
  }
  if (got !== total) throw new Error('Download incomplete, try again.');
  try { if (cache) await cache.put(url, new Response(out.slice().buffer)); } catch {}
  return out;
}

/* ---------- engine: WebGPU when the phone has it, otherwise CPU ---------- */
let gpuOk = null;
async function gpuCheck() {
  if (gpuOk !== null) return gpuOk;
  const forced = qs.get('ep');
  if (forced === 'wasm') { whyCpu = 'CPU (forced)'; return gpuOk = false; }
  if (forced !== 'webgpu' && store.get('gpubad', null)) { whyCpu = store.get('gpubad', ''); return gpuOk = false; }
  if (!navigator.gpu) { whyCpu = 'NO WEBGPU IN THIS BROWSER'; return gpuOk = false; }
  try {
    const a = await navigator.gpu.requestAdapter();
    if (!a) { whyCpu = 'GPU UNAVAILABLE'; return gpuOk = false; }
    const info = a.info || {};
    if (forced !== 'webgpu' && !qs.has('gputest') && (a.isFallbackAdapter || info.isFallbackAdapter || /swiftshader|llvmpipe|software/i.test(`${info.architecture} ${info.description} ${info.vendor}`))) { whyCpu = 'SOFTWARE GPU ONLY'; return gpuOk = false; }
    return gpuOk = true;
  } catch (e) { whyCpu = 'GPU CHECK FAILED'; return gpuOk = false; }
}
async function makeSession(bytes, preferGpu) {
  const eps = preferGpu && await gpuCheck() ? ['webgpu', 'wasm'] : ['wasm'];
  let lastErr;
  for (const ep of eps) {
    try {
      const s = await ort.InferenceSession.create(bytes, {executionProviders: [ep], graphOptimizationLevel: 'all'});
      s.ep = ep; return s;
    } catch (e) { lastErr = e; console.warn('EP failed', ep, e); if (ep === 'webgpu') whyCpu = 'GPU ERROR: ' + String(e.message || e).slice(0, 40).toUpperCase(); }
  }
  throw lastErr;
}
async function verifyGpu(gs, bytes) {
  const x = new Float32Array(3 * S * S);
  for (let c = 0; c < 3; c++) for (let y = 0; y < S; y++) for (let i = 0; i < S; i++)
    x[c * S * S + y * S + i] = 0.5 + 0.25 * Math.sin(i * 0.05 + c) * Math.cos(y * 0.037 - c) + 0.2 * ((i >> 5 ^ y >> 5) & 1);
  const t0 = performance.now();
  const g = await gs.run({pixel_values: new ort.Tensor('float32', x.slice(), [1, 3, S, S])});
  const gms = performance.now() - t0;
  const cs = await ort.InferenceSession.create(bytes, {executionProviders: ['wasm'], graphOptimizationLevel: 'all'});
  try {
    const c = await cs.run({pixel_values: new ort.Tensor('float32', x.slice(), [1, 3, S, S])});
    const A = g.logits.data, B = c.logits.data; let d = 0;
    for (let i = 0; i < A.length; i++) { const v = Math.abs(A[i] - B[i]); if (!(v <= d)) d = v; } // NaN counts as a failure
    const P = g.pred_boxes.data, Q = c.pred_boxes.data; let db = 0;
    for (let i = 0; i < P.length; i++) { const v = Math.abs(P[i] - Q[i]); if (!(v <= db)) db = v; }
    console.log('GPU check: logit diff', d, 'box diff', db, 'gpu ms', gms);
    const ok = d < 1.0 && db < 0.02 && !qs.has('failgpu'); // failgpu: test hook
    return {ok, why: Number.isFinite(d) ? `DIFF ${d.toFixed(1)}` : 'NAN'};
  } finally { try { await cs.release(); } catch {} }
}
async function webglReady() {
  const forced = qs.get('ep');
  if (forced === 'wasm' || (forced !== 'webgl' && store.get('webglbad', null))) { if (store.get('webglbad', null)) tfReason = store.get('webglbad', ''); return false; }
  try {
    if (!window.tf) await loadScript(TFJS_URL);
    if (!(await tf.setBackend('webgl'))) throw new Error('no webgl');
    await tf.ready();
    return true;
  } catch (e) { console.warn('WebGL engine unavailable', e); tfReason = 'NO WEBGL'; return false; }
}
async function loadTfModel(tag, onP) {
  const key = `indexeddb://oid-${TFV}-${tag}`;
  try { return await tf.loadGraphModel(key); } catch {}
  const m = await tf.loadGraphModel(`${tag}.json?${TFV}`, {onProgress: onP});
  try { await m.save(key); } catch (e) { console.warn('could not cache model', e); }
  return m;
}
const tfPick = (outs, dims) => outs.find(t => t.shape.length === dims.length && t.shape.every((v, i) => v === dims[i]));
async function verifyTf(model, tag) {
  const f = TF_FP[tag]; if (!f) return {ok: true};
  const x = new Float32Array(S * S * 3);
  for (let y = 0; y < S; y++) for (let i = 0; i < S; i++) for (let c = 0; c < 3; c++)
    x[(y * S + i) * 3 + c] = 0.5 + 0.25 * Math.sin(i * 0.05 + c) * Math.cos(y * 0.037 - c) + 0.2 * (((i >> 5) ^ (y >> 5)) & 1);
  const xt = tf.tensor4d(x, [1, S, S, 3]);
  const outs = model.execute(xt); xt.dispose();
  const arr = Array.isArray(outs) ? outs : [outs];
  const lg = tfPick(arr, [1, 80, 8400]), bx = tfPick(arr, [1, 8400, 4]);
  const L = await lg.data(), B = await bx.data(); arr.forEach(t => t.dispose());
  let sum = 0, mx = 0;
  f.i.forEach((a, k) => { let m = -1e9; for (let c = 0; c < 80; c++) m = Math.max(m, L[c * 8400 + a]); const d = Math.abs(m - f.v[k]); sum += d; mx = d > mx || !(d === d) ? (d === d ? d : 1e9) : mx; });
  let bmx = 0;
  f.bi.forEach((a, k) => { for (let j = 0; j < 4; j++) { const d = Math.abs(B[a * 4 + j] - f.b[k][j]); bmx = d > bmx || !(d === d) ? (d === d ? d : 1e9) : bmx; } });
  const mean = sum / f.i.length;
  console.log('WebGL check', tag, 'mean', mean, 'max', mx, 'box', bmx);
  return {ok: mean < 0.6 && mx < 3 && bmx < 8 && !qs.has('failgl'), why: `DIFF ${mean.toFixed(1)}/${bmx.toFixed(0)}PX`};
}
function wantModel() {
  if (qs.get('model') in MODELS) return qs.get('model');
  if (settings.quality === 'fast') return 'n';
  if (settings.quality === 'accurate') return 's';
  return (gpuOk || useTf) && !slowSwitched ? 's' : 'n';
}
function setLoad(p, txt) { $('bar').firstElementChild.style.width = (p * 100).toFixed(1) + '%'; $('loadTxt').textContent = txt; }
let loading = null;
function ensureModel() {
  if (loading) return loading;
  $('load').hidden = false; showErr('');
  loading = (async () => {
    ort = await loadOrt();
    await gpuCheck();
    // On CPU, run the AI in a background worker so the picture and boxes stay smooth.
    if (!gpuOk && !qs.has('noproxy') && !store.get('safe', false)) ort.env.wasm.proxy = true;
    if (!gpuOk) useTf = await webglReady();
    await loadDetector(wantModel());
    setLoad(1, 'ready');
  })().catch(e => {
    loading = null; $('load').hidden = true;
    // If the speed-up modes (several cores / background worker) are what failed, fall back to the simple mode on the next load.
    const fancy = self.crossOriginIsolated || (ort && ort.env.wasm.proxy);
    if (fancy && !store.get('safe', false)) { store.set('safe', true); showErr('Switching to compatibility mode, reloading…'); setTimeout(() => location.reload(), 900); }
    else showErr('Something went wrong loading the model:\n' + (e && e.message || e) + '\nCheck your connection and try again.');
    throw Object.assign(new Error('model'), {handled: true});
  });
  return loading;
}
async function loadDetector(key) {
  if (useTf) {
    try { return await loadTfDetector(key); } catch (e) {
      console.warn('WebGL engine failed, using CPU', e);
      useTf = false; tfReason = 'WEBGL FAILED, USING CPU'; store.set('webglbad', tfReason);
      setLoad(0, 'using the CPU instead…');
    }
  }
  const m = MODELS[key];
  const bytes = await fetchCached(m.url, m.bytes, (p, b) => setLoad(p, `${(b / 1e6).toFixed(1)} / ${(m.bytes / 1e6).toFixed(0)} MB`));
  setLoad(1, 'starting engine…');
  const s = await makeSession(bytes, true);
  if (s.ep === 'webgpu' && qs.get('ep') !== 'webgpu' && !store.get('gpugood.' + key, false)) {
    // Some phones' WebGPU (e.g. Safari's experimental switch) returns wrong numbers. Check once against the CPU.
    setLoad(1, 'checking the graphics chip…');
    const v = await verifyGpu(s, bytes);
    if (!v.ok) {
      store.set('gpubad', `GPU GAVE WRONG RESULTS (${v.why}), USING CPU`);
      try { await s.release(); } catch {}
      setLoad(1, 'graphics chip unreliable, switching to CPU…');
      setTimeout(() => location.reload(), 600);
      await new Promise(() => {}); // wait for the reload
    }
    store.set('gpugood.' + key, true);
  }
  swapping = true; while (busy) await new Promise(r => setTimeout(r, 20));
  const old = det; det = s; swapping = false; modelKey = key; backend = s.ep.toUpperCase(); msEMA = 0; gpuRuns = 0;
  if (s.ep === 'wasm' && !whyCpu) whyCpu = 'CPU';
  try { await old?.release?.(); } catch {}
  imageDirty = true;
}
async function loadTfDetector(key) {
  const tag = TF_TAG[key];
  const model = await loadTfModel(tag, p => setLoad(p, `${Math.round(p * 100)}%`));
  setLoad(1, 'warming up the graphics chip…');
  if (qs.get('ep') !== 'webgl' && !store.get('webglgood.' + tag, false)) {
    const v = await verifyTf(model, tag);
    if (!v.ok) {
      store.set('webglbad', `WEBGL GAVE WRONG RESULTS (${v.why}), USING CPU`);
      model.dispose(); setLoad(1, 'graphics unreliable, switching to CPU…');
      setTimeout(() => location.reload(), 600); await new Promise(() => {});
    }
    store.set('webglgood.' + tag, true);
  } else { // first run compiles the shaders
    const z = tf.zeros([1, S, S, 3]); const o = model.execute(z); z.dispose(); await Promise.all([].concat(o).map(t => t.data())); [].concat(o).forEach(t => t.dispose());
  }
  swapping = true; while (busy) await new Promise(r => setTimeout(r, 20));
  const old = det; det = {tf: model, ep: 'webgl', release: async () => model.dispose()}; swapping = false;
  modelKey = key; backend = 'WEBGL'; msEMA = 0; gpuRuns = 0; whyCpu = '';
  try { await old?.release?.(); } catch {}
  imageDirty = true;
}
async function runMainTF(g) {
  const t0 = performance.now();
  const mask = tf.tensor3d(cocoMask.map(on => on ? 0 : -1e4), [1, 80, 1]);
  const [mv, am, bx] = tf.tidy(() => {
    const x = tf.browser.fromPixels(pre).toFloat().div(255).expandDims(0);
    const arr = [].concat(det.tf.execute(x));
    const lg = tfPick(arr, [1, 80, 8400]).add(mask), b = tfPick(arr, [1, 8400, 4]);
    return [lg.max(1), lg.argMax(1), b];
  });
  mask.dispose();
  const [M, A, B] = await Promise.all([mv.data(), am.data(), bx.data()]);
  mv.dispose(); am.dispose(); bx.dispose();
  const ms = performance.now() - t0; msEMA = msEMA ? msEMA * .8 + ms * .2 : ms;
  if (settings.quality === 'auto' && modelKey === 's' && ++gpuRuns >= 8 && msEMA > 450 && !slowSwitched && !qs.has('model')) { slowSwitched = true; setTimeout(() => loadDetector('n'), 0); }
  const thr = Math.min(0.9, Math.max(0.05, MODELS[modelKey].thr + thrShift())), lthr = Math.log(thr / (1 - thr));
  const dets = [];
  for (let a = 0; a < 8400; a++) {
    if (M[a] < lthr) continue;
    const c = A[a];
    const box = toSrc(g, B[a * 4], B[a * 4 + 1], B[a * 4 + 2], B[a * 4 + 3]);
    if (box[2] - box[0] < 2 || box[3] - box[1] < 2) continue;
    dets.push({box, score: 1 / (1 + Math.exp(-M[a])), label: COCO[c][0], group: COCO[c][1], src: 'p'});
  }
  return nms(dets, 0.6);
}
async function runExtraTF(g) {
  const t0 = performance.now();
  const [mv, am, bx] = tf.tidy(() => {
    const x = tf.browser.fromPixels(pre).toFloat().div(255).expandDims(0);
    const o = [].concat(extra.tf.execute(x))[0];
    const sc = tf.gather(o, tf.tensor1d(extraIdx.map(i => i + 4), 'int32'), 1);
    return [sc.max(1), sc.argMax(1), o.slice([0, 0, 0], [1, 4, 8400])];
  });
  const [M, A, B] = await Promise.all([mv.data(), am.data(), bx.data()]);
  mv.dispose(); am.dispose(); bx.dispose();
  const ms = performance.now() - t0; xmsEMA = xmsEMA ? xmsEMA * .7 + ms * .3 : ms;
  const thr = Math.min(0.9, Math.max(0.1, EXTRA.thr + thrShift())), dets = [];
  for (let a = 0; a < 8400; a++) {
    if (M[a] < thr) continue;
    const cx = B[a], cy = B[8400 + a], bw = B[16800 + a], bh = B[25200 + a];
    const box = toSrc(g, cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2);
    if ((box[2] - box[0]) * (box[3] - box[1]) > 0.8 * g.w * g.h) continue;
    dets.push({box, score: M[a], label: extraLab[A[a]].label, group: extraLab[A[a]].group, src: 'x'});
  }
  return nms(dets, 0.5).slice(0, 40);
}
let extrasLoading = null;
function loadExtras() {
  if (extrasLoading) return extrasLoading;
  extrasLoading = (async () => {
    if (settings.extras && !extra) {
      status = 'DOWNLOADING EXTRA OBJECTS';
      if (useTf) {
        const m = await loadTfModel('ye', p => { status = `EXTRA OBJECTS ${Math.round(p * 100)}%`; });
        extra = {tf: m, ep: 'webgl'};
      } else {
        const b = await fetchCached(EXTRA.url, EXTRA.bytes, (p) => { status = `EXTRA OBJECTS ${Math.round(p * 100)}%`; });
        status = 'STARTING EXTRA OBJECTS';
        extra = await makeSession(b, gpuOk);
      }
      buildExtraIdx(); imageDirty = true;
    }
    if (genderOn() && !gender) {
      status = 'DOWNLOADING PEOPLE MODEL';
      const b = await fetchCached(GENDER.url, GENDER.bytes, (p) => { status = `PEOPLE MODEL ${Math.round(p * 100)}%`; });
      gender = await makeSession(b, gpuOk); imageDirty = true;
    }
    status = '';
  })().catch(e => { console.warn(e); status = 'EXTRAS FAILED: ' + String(e.message || e).slice(0, 30).toUpperCase(); }).finally(() => { extrasLoading = null; });
  return extrasLoading;
}
function buildExtraIdx() {
  extraIdx = []; extraLab = [];
  cocoMask = COCO.map(([l, g]) => MODE_GROUPS[settings.mode].includes(g) && !settings.off.has(l));
  if (!settings.extras) return;
  O365_NAMES.forEach((n, i) => { const v = O365[n]; if (v && !settings.off.has(v[0]) && MODE_GROUPS[settings.mode].includes(v[1])) { extraIdx.push(i); extraLab.push({label: v[0], group: v[1]}); } });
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
  tracks = []; source = null; refThumb = null;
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

/* ---------- camera-motion compensation ----------
   Detection takes time, and in that time the phone moves. We keep a tiny greyscale copy of the frame each
   detection was made on, compare it with the live picture, and shift the boxes by the measured camera pan. */
const MC_W = 96;
const tcv = document.createElement('canvas'), tctx = tcv.getContext('2d', {willReadFrequently: true});
let refThumb = null, shift = [0, 0], lastMc = 0;
function grabThumb() {
  const [w, h] = srcSize(); if (!w) return null;
  const tw = MC_W, th = Math.max(8, Math.round(MC_W * h / w));
  if (tcv.width !== tw || tcv.height !== th) { tcv.width = tw; tcv.height = th; }
  tctx.drawImage(source.el, 0, 0, tw, th);
  const d = tctx.getImageData(0, 0, tw, th).data, g = new Uint8Array(tw * th);
  for (let i = 0, j = 0; i < g.length; i++, j += 4) g[i] = (d[j] * 77 + d[j + 1] * 150 + d[j + 2] * 29) >> 8;
  return {g, w: tw, h: th, sx: w / tw, sy: h / th};
}
// Best (dx, dy) in thumbnail pixels such that b(x+dx, y+dy) ≈ a(x, y).
function estimateShift(a, b) {
  if (!a || !b || a.w !== b.w || a.h !== b.h) return [0, 0];
  const W = a.w, H = a.h, R = 14, A = a.g, B = b.g;
  const cost = (dx, dy) => {
    let s = 0, n = 0;
    for (let y = R; y < H - R; y += 2) { const ya = y * W, yb = (y + dy) * W + dx; for (let x = R; x < W - R; x += 2) { const v = A[ya + x] - B[yb + x]; s += v < 0 ? -v : v; n++; } }
    return s / n;
  };
  const c0 = cost(0, 0); let best = c0, bx = 0, by = 0;
  for (let dy = -R + 2; dy <= R - 2; dy += 2) for (let dx = -R + 2; dx <= R - 2; dx += 2) { const c = cost(dx, dy); if (c < best) { best = c; bx = dx; by = dy; } }
  const cx = bx, cy = by;
  for (let dy = cy - 1; dy <= cy + 1; dy++) for (let dx = cx - 1; dx <= cx + 1; dx++) { if (Math.abs(dx) > R || Math.abs(dy) > R) continue; const c = cost(dx, dy); if (c < best) { best = c; bx = dx; by = dy; } }
  const res = best > c0 * 0.92 ? [0, 0] : [bx * a.sx, by * a.sy]; // no clear match (flat wall, blur): don't guess
  res.cost = best; return res;
}

/* ---------- inference ---------- */
const pre = document.createElement('canvas'); pre.width = pre.height = S;
const pctx = pre.getContext('2d', {willReadFrequently: true});
const inBuf = new Float32Array(3 * S * S);
function prepare() {
  const [w, h] = srcSize(); if (!w || !h) return null;
  const r = S / Math.max(w, h), nw = Math.round(w * r), nh = Math.round(h * r);
  const dx = Math.floor((S - nw) / 2), dy = Math.floor((S - nh) / 2);
  pctx.fillStyle = 'rgb(114,114,114)'; pctx.fillRect(0, 0, S, S);
  pctx.drawImage(source.el, dx, dy, nw, nh);
  if (!det.tf || (extra && !extra.tf)) {
    const d = pctx.getImageData(0, 0, S, S).data, A = S * S;
    for (let i = 0, j = 0; i < A; i++, j += 4) { inBuf[i] = d[j] / 255; inBuf[i + A] = d[j + 1] / 255; inBuf[i + 2 * A] = d[j + 2] / 255; }
  }
  return {r, dx, dy, w, h, thumb: source.kind === 'image' ? null : grabThumb()};
}
function iou(a, b) {
  const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]), x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
  const i = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-6);
}
function inside(a, b) { // share of the smaller box covered by the other
  const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]), x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
  const i = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  return i / (Math.min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])) + 1e-6);
}
const feed = buf => (ort.env.wasm.proxy ? buf.slice() : buf); // the background worker takes ownership of what it is given
const thrShift = () => (0.5 - settings.sens) * 0.36; // slider 0..1, 0.5 = model default
const toSrc = (g, x1, y1, x2, y2) => [Math.max(0, (x1 - g.dx) / g.r), Math.max(0, (y1 - g.dy) / g.r), Math.min(g.w, (x2 - g.dx) / g.r), Math.min(g.h, (y2 - g.dy) / g.r)];
let gpuRuns = 0;
async function runMain(g) {
  if (det.tf) return runMainTF(g);
  const t0 = performance.now();
  const out = await det.run({pixel_values: new ort.Tensor('float32', feed(inBuf), [1, 3, S, S])});
  const ms = performance.now() - t0; msEMA = msEMA ? msEMA * .8 + ms * .2 : ms;
  if (det.ep === 'webgpu' && ++gpuRuns >= 6 && msEMA > 1500) { whyCpu = 'GPU TOO SLOW'; gpuOk = false; setTimeout(() => loadDetector(settings.quality === 'accurate' ? 's' : 'n'), 0); }
  const L = out.logits.data, B = out.pred_boxes.data, Q = out.logits.dims[1], C = out.logits.dims[2];
  const thr = Math.min(0.9, Math.max(0.05, MODELS[modelKey].thr + thrShift())), lthr = Math.log(thr / (1 - thr));
  const dets = [];
  for (let q = 0; q < Q; q++) {
    let best = -1e9, bc = -1;
    for (let c = 0; c < C; c++) { const v = L[q * C + c]; if (v > best && cocoMask[c]) { best = v; bc = c; } }
    if (bc < 0 || best < lthr) continue;
    const cx = B[q * 4] * S, cy = B[q * 4 + 1] * S, bw = B[q * 4 + 2] * S, bh = B[q * 4 + 3] * S;
    const box = toSrc(g, cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2);
    if (box[2] - box[0] < 2 || box[3] - box[1] < 2) continue;
    dets.push({box, score: 1 / (1 + Math.exp(-best)), label: COCO[bc][0], group: COCO[bc][1], src: 'p'});
  }
  return nms(dets, 0.7);
}
async function runExtra(g) {
  if (extra.tf) return runExtraTF(g);
  const t0 = performance.now();
  const out = await extra.run({images: new ort.Tensor('float32', feed(inBuf), [1, 3, S, S])});
  const ms = performance.now() - t0; xmsEMA = xmsEMA ? xmsEMA * .7 + ms * .3 : ms;
  const o = out[extra.outputNames[0]], D = o.data, A = o.dims[2];
  const thr = Math.min(0.9, Math.max(0.1, EXTRA.thr + thrShift())), dets = [];
  for (let a = 0; a < A; a++) {
    let best = thr, bk = -1;
    for (let k = 0; k < extraIdx.length; k++) { const v = D[(4 + extraIdx[k]) * A + a]; if (v > best) { best = v; bk = k; } }
    if (bk < 0) continue;
    const cx = D[a], cy = D[A + a], bw = D[2 * A + a], bh = D[3 * A + a];
    const box = toSrc(g, cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2);
    if ((box[2] - box[0]) * (box[3] - box[1]) > 0.8 * g.w * g.h) continue;
    dets.push({box, score: best, label: extraLab[bk].label, group: extraLab[bk].group, src: 'x'});
  }
  return nms(dets, 0.5).slice(0, 40);
}
function nms(dets, t) {
  dets.sort((p, q) => q.score - p.score);
  const keep = [];
  for (const d of dets) {
    if (keep.some(k => (k.label === d.label && (iou(k.box, d.box) > t || inside(k.box, d.box) > 0.85)) || iou(k.box, d.box) > 0.9)) continue;
    keep.push(d); if (keep.length >= 80) break;
  }
  return keep;
}

/* ---------- man / woman guess, once per person ---------- */
const gcv = document.createElement('canvas'); gcv.width = gcv.height = 224;
const gctx = gcv.getContext('2d', {willReadFrequently: true});
const gBuf = new Float32Array(3 * 224 * 224);
async function guessGender(t) {
  const [x1, y1, x2, y2] = t.box, w = x2 - x1, h = y2 - y1;
  if (w < 24 || h < 40) return;
  const side = Math.min(w, h * 0.55), cx = (x1 + x2) / 2; // head and shoulders
  gctx.drawImage(source.el, cx - side / 2, y1, side, side, 0, 0, 224, 224);
  const d = gctx.getImageData(0, 0, 224, 224).data, A = 224 * 224;
  for (let i = 0, j = 0; i < A; i++, j += 4) { gBuf[i] = d[j] / 127.5 - 1; gBuf[i + A] = d[j + 1] / 127.5 - 1; gBuf[i + 2 * A] = d[j + 2] / 127.5 - 1; }
  const t0 = performance.now();
  const out = await gender.run({pixel_values: new ort.Tensor('float32', feed(gBuf), [1, 3, 224, 224])});
  const ms = performance.now() - t0; gmsEMA = gmsEMA ? gmsEMA * .7 + ms * .3 : ms;
  const [f, m] = out.logits.data, pm = 1 / (1 + Math.exp(f - m));
  t.gv = (t.gv || 0) + (pm - 0.5) * 2; t.gn = (t.gn || 0) + 1;
}
function personLabel(t) {
  if (!genderOn() || !t.gn) return 'PERSON';
  const avg = t.gv / t.gn; // -1 woman .. +1 man
  if (t.gn >= 1 && Math.abs(avg) >= 0.6) return avg > 0 ? 'MAN' : 'WOMAN';
  return 'PERSON';
}

/* ---------- tracking ---------- */
function updateTracks(dets, srcKind, now) {
  const pool = tracks.filter(t => t.src === srcKind);
  const used = new Set(), tUsed = new Set(), pairs = [];
  pool.forEach((t, ti) => dets.forEach((d, di) => { const v = iou(t.box, d.box); if (v > 0.25) pairs.push([v + (t.label === d.label ? 1 : 0), ti, di]); }));
  pairs.sort((a, b) => b[0] - a[0]);
  for (const [, ti, di] of pairs) {
    if (tUsed.has(ti) || used.has(di)) continue;
    tUsed.add(ti); used.add(di);
    const t = pool[ti], d = dets[di];
    for (const k in t.votes) t.votes[k] *= 0.6;
    t.votes[d.label] = (t.votes[d.label] || 0) + d.score;
    t.groups[d.label] = d.group;
    const top = Object.keys(t.votes).reduce((a, b) => t.votes[a] >= t.votes[b] ? a : b);
    t.label = top; t.group = t.groups[top];
    // follow the new box closely (camera motion is already compensated), just damp jitter
    for (let k = 0; k < 4; k++) t.box[k] += (d.box[k] - t.box[k]) * 0.7;
    t.score = t.score * .4 + d.score * .6; t.hits++; t.seen = now;
  }
  dets.forEach((d, di) => {
    if (used.has(di)) return;
    nextId.n = (nextId.n || 0) + 1;
    tracks.push({src: srcKind, label: d.label, group: d.group, votes: {[d.label]: d.score}, groups: {[d.label]: d.group}, box: d.box.slice(), score: d.score, hits: 1, seen: now, born: now, num: String(nextId.n % 1000).padStart(3, '0')});
  });
  const gap = 1000 / Math.max(fpsEMA || 3, 0.5);
  const life = source && source.kind === 'image' ? 1e12 : srcKind === 'p' ? Math.min(2500, Math.max(600, gap * 2.5)) : Math.max(1500, extraEvery() * gap * 1.4);
  tracks = tracks.filter(t => t.src !== srcKind || now - t.seen < life);
}
// how many main-detector frames pass between extra-object checks
function extraEvery() { if (!extra) return 1e9; if (extra.ep === 'webgpu') return 3; if (extra.ep === 'webgl') return 4; const gap = 1000 / Math.max(fpsEMA || 3, 0.5); return Math.max(3, Math.max(4500, xmsEMA * 6) / gap); }
function applyShift(dx, dy) { if (!dx && !dy) return; for (const t of tracks) { t.box[0] += dx; t.box[2] += dx; t.box[1] += dy; t.box[3] += dy; } }

async function loop(now) {
  if (!running) return;
  requestAnimationFrame(loop);
  if (source && source.kind !== 'image' && refThumb && now - lastMc > 30) { lastMc = now; const cur = grabThumb(); shift = estimateShift(refThumb, cur); }
  draw(now);
  if (!source || paused || busy || swapping || !det) return;
  if (source.kind === 'image' && !imageDirty) return;
  if (source.kind !== 'image' && source.el.readyState < 2) return;
  busy = true; imageDirty = false;
  try {
    const g = prepare();
    if (g) {
      const src = source;
      const dets = await runMain(g);
      if (source !== src) { busy = false; return; } // switched camera/file mid-frame: throw this result away
      const now2 = performance.now();
      const doExtra = extra && extraIdx.length && (source.kind === 'image' || (extra.ep === 'webgpu' ? cycles % 3 === 0 : extra.ep === 'webgl' ? cycles % 4 === 0 : now2 - lastExtra > Math.max(4500, xmsEMA * 6)));
      if (doExtra) lastExtra = now2;
      const xd = doExtra ? await runExtra(g) : null;
      if (source !== src) { busy = false; return; }
      const t = performance.now();
      // move existing boxes into the new frame's position before matching them
      if (g.thumb && refThumb) {
        const s = estimateShift(refThumb, g.thumb); applyShift(s[0], s[1]);
        if (s.cost > 35) tracks = tracks.filter(tr => tr.src === 'p'); // the view changed completely: drop the slower extra-object boxes
      }
      refThumb = g.thumb; shift = [0, 0];
      if (source.kind === 'image') tracks = [];
      updateTracks(dets, 'p', t);
      if (xd) updateTracks(xd, 'x', t);
      cycles++;
      if (cycles === (gpuOk ? 2 : 12)) loadExtras(); // extras + people model load in the background once things are running
      const dt = t - (lastInfer || t); lastInfer = t;
      if (dt > 0 && source.kind !== 'image') fpsEMA = fpsEMA ? fpsEMA * .8 + (1000 / dt) * .2 : 1000 / dt;
      if (gender && genderOn()) {
        const gpu = gender.ep === 'webgpu', gap = gpu ? 150 : Math.max(5000, gmsEMA * 5);
        const todo = tracks.filter(tr => tr.src === 'p' && tr.label === 'PERSON' && (tr.hits >= 2 || source.kind === 'image') && (tr.gn || 0) < (gpu ? 3 : 1) && tr.box[3] - tr.box[1] > 60).sort((a, b) => (a.gn || 0) - (b.gn || 0));
        if (source.kind === 'image') { for (const tr of todo.slice(0, 8)) await guessGender(tr); }
        else if (todo.length && t - lastGender > gap) { lastGender = t; await guessGender(todo[0]); }
      }
    }
  } catch (e) { console.error(e); showErr(String(e.message || e)); }
  busy = false;
}

/* ---------- naming that depends on neighbours ---------- */
function resolveNames(list) {
  const prim = list.filter(t => t.src === 'p'), xs = list.filter(t => t.src === 'x');
  const names = new Map(), hide = new Set();
  for (const t of prim) names.set(t, t.label === 'PERSON' ? personLabel(t) : t.label);
  for (const x of xs) {
    const ref = REFINES[x.label];
    let target = null, bestI = 0;
    for (const p of prim) { const v = iou(x.box, p.box); if (v > bestI) { bestI = v; target = p; } }
    if (ref && target && bestI > 0.35 && ref.includes(target.label)) { names.set(target, x.label); hide.add(x); continue; }
    if (target && (bestI > 0.6 || inside(x.box, target.box) > 0.9 && bestI > 0.4)) { hide.add(x); continue; } // same thing twice
    names.set(x, x.label);
  }
  const has = l => prim.some(p => p.label === l);
  for (const t of prim) {
    if (t.label === 'TV') {
      const near = prim.some(o => (o.label === 'KEYBOARD' || o.label === 'MOUSE') && (o.box[0] + o.box[2]) / 2 > t.box[0] - (t.box[2] - t.box[0]) && (o.box[0] + o.box[2]) / 2 < t.box[2] + (t.box[2] - t.box[0]) && o.box[1] > (t.box[1] + t.box[3]) / 2);
      names.set(t, near || has('LAPTOP') && has('KEYBOARD') ? 'MONITOR' : 'TV');
    }
    if (t.label === 'TABLE' && names.get(t) === 'TABLE') {
      const onTop = prim.some(o => DESK_TECH.has(names.get(o) || o.label) && (o.box[0] + o.box[2]) / 2 > t.box[0] && (o.box[0] + o.box[2]) / 2 < t.box[2] && o.box[3] > t.box[1] - 10 && o.box[3] < t.box[3]);
      if (onTop) names.set(t, 'DESK');
    }
  }
  return {names, hide};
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
  const sc = Math.max(cv.width / w, cv.height / h), ox = (cv.width - w * sc) / 2 + shift[0] * sc, oy = (cv.height - h * sc) / 2 + shift[1] * sc;
  if (source.kind === 'image') ctx.drawImage(source.el, ox, oy, w * sc, h * sc);
  const fs = Math.round(11 * dpr), pad = 4 * dpr, counts = {};
  ctx.textBaseline = 'top';
  const live = [];
  const gap = 1000 / Math.max(fpsEMA || 3, 0.5);
  for (const t of tracks) {
    if (source.kind !== 'image' && t.hits < 2 && t.score < (t.src === 'p' ? 0.5 : 0.55)) continue; // one-frame flickers
    const fade = t.src === 'p' ? Math.min(1800, Math.max(400, gap * 1.5)) : Math.max(1100, extraEvery() * gap * 1.1);
    const age = now - t.seen, alpha = source.kind === 'image' ? 1 : Math.max(0, Math.min(1, 1 - (age - fade) / 400));
    if (alpha > 0) live.push([t, alpha]);
  }
  const {names, hide} = resolveNames(live.map(x => x[0]));
  const shown = live.filter(([t]) => !hide.has(t));
  shown.sort((a, b) => (b[0].box[2] - b[0].box[0]) * (b[0].box[3] - b[0].box[1]) - (a[0].box[2] - a[0].box[0]) * (a[0].box[3] - a[0].box[1])); // big first, small on top
  for (const [t, alpha] of shown) {
    const name = names.get(t) || t.label;
    counts[name] = (counts[name] || 0) + 1;
    const x1 = ox + t.box[0] * sc, y1 = oy + t.box[1] * sc, x2 = ox + t.box[2] * sc, y2 = oy + t.box[3] * sc;
    const bw = x2 - x1, bh = y2 - y1, col = colorOf(t.group), L = Math.max(6 * dpr, Math.min(18 * dpr, bw / 4, bh / 4));
    ctx.globalAlpha = alpha * .35; ctx.strokeStyle = col; ctx.lineWidth = 1 * dpr; ctx.strokeRect(x1, y1, bw, bh);
    ctx.globalAlpha = alpha; ctx.lineWidth = 2.5 * dpr; ctx.beginPath();
    ctx.moveTo(x1, y1 + L); ctx.lineTo(x1, y1); ctx.lineTo(x1 + L, y1);
    ctx.moveTo(x2 - L, y1); ctx.lineTo(x2, y1); ctx.lineTo(x2, y1 + L);
    ctx.moveTo(x2, y2 - L); ctx.lineTo(x2, y2); ctx.lineTo(x2 - L, y2);
    ctx.moveTo(x1 + L, y2); ctx.lineTo(x1, y2); ctx.lineTo(x1, y2 - L); ctx.stroke();
    const sub = `${GROUPS[t.group]?.tag || 'OBJ'} ${t.num} // ${Math.round(t.score * 100)}%`;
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
    const eng = backend === 'WEBGPU' ? 'GPU' : backend === 'WEBGL' ? 'GPU·GL' : `CPU×${ort?.env.wasm.numThreads || 1}`;
    $('perf').append(sp, ` ${eng} // ${MODELS[modelKey].name} // ${f} // ${Math.round(msEMA)}MS`);
    const note = status || (backend === 'WASM' ? (tfReason || whyCpu) : '');
    $('note').textContent = note;
    const list = Object.entries(counts).sort((a, b) => b[1] - a[1]).slice(0, 7).map(([k, n]) => (n > 1 ? `${k} ×${n}` : k));
    $('counts').textContent = `${MODE_NAMES[settings.mode].toUpperCase()} // IN VIEW ${String(shown.length).padStart(2, '0')}` + (list.length ? '\n' + list.join('\n') : '');
  }
}

/* ---------- settings ---------- */
function allLabels() {
  const m = new Map();
  for (const [l, g] of COCO) if (l !== 'PERSON') m.set(l, g);
  for (const [l, g] of Object.values(O365)) if (!m.has(l)) m.set(l, g);
  return m;
}
function buildChips() {
  const box = $('groups'); box.textContent = '';
  const q = $('filter').value.trim().toLowerCase(), labels = allLabels();
  for (const [g, meta] of Object.entries(GROUPS)) {
    if (!MODE_GROUPS[settings.mode].includes(g)) continue;
    const items = [...labels].filter(([l, gg]) => gg === g && (!q || l.toLowerCase().includes(q))).map(([l]) => l);
    if (g === 'people' && (!q || 'person man woman'.includes(q))) items.unshift('PERSON');
    if (!items.length) continue;
    const sec = document.createElement('section'); sec.className = 'grp';
    const head = document.createElement('div'); head.className = 'grp-h';
    const nOn = items.filter(l => !settings.off.has(l)).length;
    const h = document.createElement('span'); h.textContent = `${meta.name} · ${nOn}/${items.length}`;
    const all = document.createElement('button'); all.className = 'mini'; all.textContent = nOn === items.length ? 'None' : 'All';
    all.onclick = () => { const on = nOn !== items.length; items.forEach(l => on ? settings.off.delete(l) : settings.off.add(l)); saveOff(); };
    head.append(h, all); sec.append(head);
    const chips = document.createElement('div'); chips.className = 'chips';
    for (const l of items) {
      const b = document.createElement('button');
      b.className = 'chip'; b.textContent = title(l); b.style.setProperty('--c', meta.c);
      b.setAttribute('aria-pressed', !settings.off.has(l));
      b.onclick = () => { settings.off.has(l) ? settings.off.delete(l) : settings.off.add(l); saveOff(); };
      chips.append(b);
    }
    sec.append(chips); box.append(sec);
  }
}
function saveOff() { store.set('off', [...settings.off]); buildChips(); buildExtraIdx(); tracks = []; imageDirty = true; }
function setMode(m) {
  settings.mode = m; store.set('mode', m);
  buildChips(); buildExtraIdx(); syncUi(); tracks = []; imageDirty = true;
}
function syncUi() {
  $('bMode').textContent = MODE_NAMES[settings.mode];
  for (const b of $('modeSeg').children) b.setAttribute('aria-pressed', b.dataset.m === settings.mode);
  for (const b of $('qSeg').children) b.setAttribute('aria-pressed', b.dataset.q === settings.quality);
  $('tExtras').checked = settings.extras; $('tGender').checked = genderOn();
  $('sens').value = settings.sens; $('sensV').textContent = settings.sens < 0.4 ? 'Strict' : settings.sens > 0.6 ? 'Loose' : 'Normal';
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
$('bMode').onclick = () => { const o = Object.keys(MODE_NAMES); setMode(o[(o.indexOf(settings.mode) + 1) % o.length]); };
$('modeSeg').onclick = e => { const b = e.target.closest('button'); if (b) setMode(b.dataset.m); };
$('qSeg').onclick = async e => {
  const b = e.target.closest('button'); if (!b) return;
  settings.quality = b.dataset.q; store.set('quality', settings.quality); syncUi();
  if (det && wantModel() !== modelKey) { status = 'SWITCHING MODEL'; try { await loadDetector(wantModel()); } catch (err) { showErr(String(err.message || err)); } status = ''; }
};
$('tExtras').onchange = e => { settings.extras = e.target.checked; store.set('extras', settings.extras); if (settings.extras && det) loadExtras(); if (!settings.extras) { tracks = tracks.filter(t => t.src !== 'x'); extraIdx = []; } else buildExtraIdx(); imageDirty = true; };
$('tGender').onchange = e => { settings.gender = e.target.checked; store.set('gender', settings.gender); if (settings.gender && det) loadExtras(); imageDirty = true; };
$('bSet').onclick = () => { $('sheet').classList.add('open'); };
$('bClose').onclick = () => $('sheet').classList.remove('open');
$('filter').oninput = () => buildChips();
$('sens').oninput = e => { settings.sens = +e.target.value; store.set('sens', settings.sens); syncUi(); imageDirty = true; };
buildChips(); buildExtraIdx(); syncUi();
document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'visible' && source) requestWake(); });
if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
  $('bCam').disabled = true; $('bCam').textContent = 'Camera needs an https link';
}
window.__oid = {get tracks() { return tracks; }, get backend() { return backend; }, get model() { return modelKey; }, get ms() { return msEMA; }, get xms() { return xmsEMA; }, get fps() { return fpsEMA; },
  get extra() { return !!extra; }, get gms() { return gmsEMA; }, get coi() { return self.crossOriginIsolated; }, get threads() { return ort && ort.env.wasm.numThreads; }, get proxy() { return ort && ort.env.wasm.proxy; }, get gender() { return !!gender; }, get status() { return status; }, get why() { return whyCpu; }, get tfReason() { return tfReason; }, get useTf() { return useTf; }, get shift() { return shift; },
  names() { const {names, hide} = resolveNames(tracks); return tracks.filter(t => !hide.has(t)).map(t => ({name: names.get(t) || t.label, box: t.box.map(Math.round), score: +t.score.toFixed(2), src: t.src, gn: t.gn || 0})); },
  ensureModel, startCamera, estimateShift, loadExtras};
}
