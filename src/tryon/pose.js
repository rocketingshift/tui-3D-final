// Lazy loader for the MediaPipe Pose Landmarker.
//
// The try-on preloads the WASM runtime and model in the background. The
// production build ships the runtime locally (see vite.config.js). The loader
// looks for local assets before falling back to public CDNs.

// Injected by vite.config.js from the installed package version.
// eslint-disable-next-line no-undef
const TASKS_VERSION = typeof __TASKS_VERSION__ !== 'undefined' ? __TASKS_VERSION__ : 'latest';
const abs = (p) => new URL(p, document.baseURI).href;
const BASE = import.meta.env.BASE_URL || './';
const WASM_SOURCES = [
  abs(`${BASE}mediapipe/wasm`),
  `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${TASKS_VERSION}/wasm`,
];
const GCS = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker';

/**
 * The "full" model is noticeably more accurate (especially for elbows, wrists
 * and hips) and still runs in real time on laptops. Phones and low-core
 * devices get the "lite" model for speed.
 */
export function preferredModel() {
  if (typeof window === 'undefined') return 'full';
  const smallScreen = window.matchMedia?.('(max-width: 700px)').matches;
  const fewCores = (navigator.hardwareConcurrency || 8) <= 4;
  return smallScreen || fewCores ? 'lite' : 'full';
}

function modelSources(kind) {
  const other = kind === 'full' ? 'lite' : 'full';
  return [
    abs(`${BASE}models/pose_landmarker_${kind}.task`),
    `${GCS}/pose_landmarker_${kind}/float16/latest/pose_landmarker_${kind}.task`,
    abs(`${BASE}models/pose_landmarker_${other}.task`),
    `${GCS}/pose_landmarker_${other}/float16/latest/pose_landmarker_${other}.task`,
  ];
}

async function firstReachable(urls, probe) {
  for (const u of urls) {
    try {
      const res = await fetch(probe(u), { method: 'HEAD' });
      // Dev servers answer unknown paths with index.html, so reject HTML.
      const type = res.headers.get('content-type') || '';
      if (res.ok && !type.includes('text/html')) return u;
    } catch {
      /* try next */
    }
  }
  return urls[urls.length - 1];
}

let landmarkerPromise = null;

let filesetPromise = null;
/** The MediaPipe vision WASM fileset (shared by the pose model and the skin segmenter). */
export function visionFileset() {
  filesetPromise ||= (async () => {
    const { FilesetResolver } = await import('@mediapipe/tasks-vision');
    const wasmBase = await wasmBaseUrl();
    return FilesetResolver.forVisionTasks(wasmBase);
  })();
  return filesetPromise;
}

/** The WASM runtime folder (local build copy, else the CDN). */
export const wasmBaseUrl = () => firstReachable(WASM_SOURCES, (u) => `${u}/vision_wasm_internal.js`);
/** The pose model URL for this device (see preferredModel). */
export const poseModelUrl = () => firstReachable(modelSources(preferredModel()), (u) => u);

export const POSE_OPTIONS = {
  runningMode: 'VIDEO',
  numPoses: 1,
  // Person mask, used to draw the arms back over the bag (occlusion).
  outputSegmentationMasks: true,
  minPoseDetectionConfidence: 0.6,
  minPosePresenceConfidence: 0.6,
  minTrackingConfidence: 0.6,
};

/**
 * Returns a PoseLandmarker in VIDEO mode. Rejects if the browser cannot load
 * WebAssembly or the model (the UI reports that tracking is unavailable).
 */
export function loadPoseLandmarker(onStatus = () => {}) {
  if (landmarkerPromise) return landmarkerPromise;
  landmarkerPromise = (async () => {
    onStatus('Loading body tracking…');
    const { PoseLandmarker } = await import('@mediapipe/tasks-vision');
    const modelUrl = await poseModelUrl();
    const fileset = await visionFileset();
    const make = (delegate) => PoseLandmarker.createFromOptions(fileset, { baseOptions: { modelAssetPath: modelUrl, delegate }, ...POSE_OPTIONS });
    // Prefer the GPU, but some drivers hang instead of failing: give it 8 s,
    // then fall back to the CPU (which runs the model in real time too).
    const timeout = (ms) => new Promise((_, reject) => setTimeout(() => reject(new Error('GPU init timed out')), ms));
    let lm;
    try {
      lm = await Promise.race([make('GPU'), timeout(8000)]);
      lm.delegate = 'GPU';
    } catch {
      lm = await make('CPU');
      lm.delegate = 'CPU';
    }
    onStatus('Body tracking ready');
    lm.modelName = modelUrl.includes('_full') ? 'full' : 'lite';
    return lm;
  })();
  landmarkerPromise.catch(() => {
    landmarkerPromise = null; // allow a retry later
  });
  return landmarkerPromise;
}

/**
 * Detect on a still image (uploaded photo). Switches mode temporarily.
 * `onMask(mask)` is called with the person mask while it is still valid.
 */
export async function detectOnImage(landmarker, image, onMask) {
  await landmarker.setOptions({ runningMode: 'IMAGE' });
  let res;
  try {
    res = landmarker.detect(image);
    const mask = res.segmentationMasks?.[0];
    if (mask && onMask) onMask(mask);
    return res.landmarks?.[0] || null;
  } finally {
    res?.close?.(); // masks are owned by the task until released
    await landmarker.setOptions({ runningMode: 'VIDEO' });
  }
}
