// Webcam + face tracking, all in the browser: frames never leave the device.
// MediaPipe Face Landmarker (the same 478-point mesh as filters/facemesh.py), loaded only when the
// camera is turned on. Landmarks are smoothed like facemesh.FaceTracker: more when the face is
// still (jitter), less when it moves.
const MP = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3';
const MODEL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task';
const SMOOTH = .5;

let landmarker = null;
let lastTs = -1;                 // the landmarker runs in VIDEO mode: timestamps must keep increasing
function nextTs() { lastTs = Math.max(performance.now(), lastTs + 1); return lastTs; }

async function loadLandmarker() {
  if (landmarker) return landmarker;
  const {FilesetResolver, FaceLandmarker} = await import(`${MP}/vision_bundle.mjs`);
  const files = await FilesetResolver.forVisionTasks(`${MP}/wasm`);
  const opts = {baseOptions: {modelAssetPath: MODEL, delegate: 'GPU'}, runningMode: 'VIDEO', numFaces: 1};
  try { landmarker = await FaceLandmarker.createFromOptions(files, opts); }
  catch { opts.baseOptions.delegate = 'CPU'; landmarker = await FaceLandmarker.createFromOptions(files, opts); }
  return landmarker;
}

// A still photo from the user's device -> 478 landmarks in its pixels, or null. Runs in the browser.
export async function detectFace(img) {
  await loadLandmarker();
  const res = landmarker.detectForVideo(img, nextTs());
  if (!res.faceLandmarks || !res.faceLandmarks.length) return null;
  const w = img.naturalWidth || img.width, h = img.naturalHeight || img.height;
  return res.faceLandmarks[0].map(p => [p.x * w, p.y * h]);
}

export class Camera {
  constructor() { this.video = null; this.stream = null; this.prev = null; }

  async start() {
    const [stream] = await Promise.all([
      navigator.mediaDevices.getUserMedia({video: {width: {ideal: 1280}, height: {ideal: 720}, facingMode: 'user'},
                                           audio: false}),
      loadLandmarker(),
    ]);
    this.stream = stream;
    this.video = document.createElement('video');
    this.video.playsInline = true;
    this.video.muted = true;
    this.video.srcObject = stream;
    await this.video.play();
    await new Promise(r => (this.video.videoWidth ? r() : this.video.addEventListener('loadeddata', r, {once: true})));
  }

  get width() { return this.video.videoWidth; }
  get height() { return this.video.videoHeight; }

  // -> 478 [x, y] landmarks in video pixels, or null
  face() {
    const res = landmarker.detectForVideo(this.video, nextTs());
    if (!res.faceLandmarks || !res.faceLandmarks.length) { this.prev = null; return null; }
    const w = this.width, h = this.height;
    let pts = res.faceLandmarks[0].map(p => [p.x * w, p.y * h]);
    if (this.prev) {
      const d = pts.map((p, i) => Math.hypot(p[0] - this.prev[i][0], p[1] - this.prev[i][1])).sort((a, b) => a - b);
      const eye = Math.max(Math.hypot(pts[33][0] - pts[263][0], pts[33][1] - pts[263][1]), 1);
      const a = SMOOTH * Math.min(1, Math.max(0, 1 - d[d.length >> 1] / eye * 20));
      pts = pts.map((p, i) => [a * this.prev[i][0] + (1 - a) * p[0], a * this.prev[i][1] + (1 - a) * p[1]]);
    }
    this.prev = pts;
    return pts;
  }

  stop() {
    if (this.stream) this.stream.getTracks().forEach(t => t.stop());
    this.stream = this.video = this.prev = null;
  }
}
