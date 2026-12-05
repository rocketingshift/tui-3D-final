// A simple drawn mannequin, so the try-on can be explored without a camera.
// Its landmark positions are known exactly, so no ML model is needed.

export const MANNEQUIN = { width: 640, height: 800 };

// Normalised landmark positions (MediaPipe indices), person facing the viewer.
// Person's right shoulder (12) is on image-left.
export function mannequinLandmarks() {
  const lm = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, visibility: 0 }));
  const set = (i, x, y) => (lm[i] = { x: x / MANNEQUIN.width, y: y / MANNEQUIN.height, visibility: 0.99 });
  set(0, 320, 150); // nose
  set(12, 250, 262); // right shoulder (image-left)
  set(11, 390, 262); // left shoulder (image-right)
  set(14, 210, 392); // right elbow
  set(13, 430, 392); // left elbow
  set(16, 195, 512); // right wrist
  set(15, 445, 512); // left wrist
  set(24, 268, 500); // right hip
  set(23, 372, 500); // left hip
  return lm;
}

export function mannequinSVG() {
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 800" width="640" height="800">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#efe9e1"/><stop offset="1" stop-color="#d9d0c4"/></linearGradient>
    <linearGradient id="skin" x1="0" x2="1"><stop offset="0" stop-color="#b9a28c"/><stop offset="0.5" stop-color="#d4bfa9"/><stop offset="1" stop-color="#b39b84"/></linearGradient>
  </defs>
  <rect width="640" height="800" fill="url(#bg)"/>
  <ellipse cx="320" cy="770" rx="170" ry="18" fill="#000" opacity="0.08"/>
  ${bodyShapes('url(#skin)')}
</svg>`;
}

// The figure itself, shared by the picture and its mask.
function bodyShapes(fill) {
  return `<rect x="296" y="196" width="48" height="60" rx="18" fill="${fill}"/>
  <ellipse cx="320" cy="150" rx="52" ry="64" fill="${fill}"/>
  <path d="M230,270 Q240,248 270,244 L370,244 Q400,248 410,270 L425,420 Q420,470 392,510 L398,770 L346,770 L330,560 L310,560 L294,770 L242,770 L248,510 Q220,470 215,420 Z" fill="${fill}"/>
  <path d="M232,272 Q206,300 196,380 L182,520 L206,526 L226,400 L240,330 Z M408,272 Q434,300 444,380 L458,520 L434,526 L414,400 L400,330 Z" fill="${fill}"/>`;
}

/** Person mask for the mannequin: the figure in white on transparent. */
export function mannequinMaskSVG() {
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 800" width="640" height="800">${bodyShapes('#fff')}</svg>`;
}

let maskPromise;
export function mannequinMaskImage() {
  if (!maskPromise) {
    maskPromise = new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = reject;
      img.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(mannequinMaskSVG())}`;
    });
  }
  return maskPromise;
}

let imgPromise;
export function mannequinImage() {
  if (!imgPromise) {
    imgPromise = new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = reject;
      img.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(mannequinSVG())}`;
    });
  }
  return imgPromise;
}
