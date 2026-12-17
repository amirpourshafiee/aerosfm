import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

const $ = (id) => document.getElementById(id);
const meta = JSON.parse($('meta').textContent);
const NONE = 0xFFFFFFFF;

function decodeBase64(text) {
  const bin = atob(text.trim());
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}
const bytes = decodeBase64($('blob').textContent);
$('blob').textContent = '';
function seg(name, Type) {
  const [offset, length] = meta.blob[name];
  return new Type(bytes.buffer, bytes.byteOffset + offset, length / Type.BYTES_PER_ELEMENT);
}
const fmt = (n) => n >= 1e6 ? (n / 1e6).toFixed(2) + 'M' : n >= 1e3 ? (n / 1e3).toFixed(1) + 'k' : String(n);
const unit = meta.units || 'm';

// ---------------------------------------------------------------- data
const sparsePos = seg('sparse_xyz', Float32Array);
const sparseRgb = seg('sparse_rgb', Uint8Array);
const sparseErr = seg('sparse_err', Float32Array);
const sparseTrack = seg('sparse_track', Uint16Array);
const nSparse = meta.sparse_count;
const hasDense = meta.dense_count > 0;
const densePos = hasDense ? seg('dense_xyz', Float32Array) : null;
const denseRgb = hasDense ? seg('dense_rgb', Uint8Array) : null;
const cams = meta.cameras;
const hasSurface = !!meta.surface;

function percentile(values, q) {
  const step = Math.max(1, Math.floor(values.length / 20000));
  const sample = [];
  for (let i = 0; i < values.length; i += step) sample.push(values[i]);
  sample.sort((a, b) => a - b);
  return sample[Math.min(sample.length - 1, Math.max(0, Math.round(q * (sample.length - 1))))];
}
function axis(pos, k) {
  const a = new Float32Array(pos.length / 3);
  for (let i = 0; i < a.length; i++) a[i] = pos[3 * i + k];
  return a;
}
const lo = [0, 1, 2].map((k) => percentile(axis(sparsePos, k), 0.01));
const hi = [0, 1, 2].map((k) => percentile(axis(sparsePos, k), 0.99));
const mid = [0, 1, 2].map((k) => (lo[k] + hi[k]) / 2);
const extent = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 1e-6);
const groundZ = lo[2];

// ---------------------------------------------------------------- renderer
const canvas = $('gl');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(50, 1, extent * 0.0008, extent * 30);
camera.up.set(0, 0, 1);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.12;
controls.screenSpacePanning = true;
controls.maxPolarAngle = Math.PI;
const THEMES = { dark: { bg: 0x0b0e14, grid: 0x2c3548, grid2: 0x1d2433 }, light: { bg: 0xeef1f6, grid: 0xb5bdcc, grid2: 0xd5dae4 } };
let theme = 'dark';

function resize() {
  const w = window.innerWidth, h = window.innerHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  if (selected >= 0) drawImagePanel();
}

// ---------------------------------------------------------------- colours
function turbo(t) {
  t = Math.min(1, Math.max(0, t));
  const r = 0.13572138 + t * (4.61539260 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))));
  const g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))));
  const b = 0.10667330 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))));
  return [Math.min(1, Math.max(0, r)), Math.min(1, Math.max(0, g)), Math.min(1, Math.max(0, b))];
}
const LUT = Array.from({ length: 256 }, (_, i) => turbo(i / 255));
function rgbFloat(rgb) {
  const out = new Float32Array(rgb.length);
  for (let i = 0; i < rgb.length; i++) out[i] = rgb[i] / 255;
  return out;
}
function mapped(values, lo_, hi_, n) {
  const out = new Float32Array(n * 3);
  const span = hi_ - lo_ || 1;
  for (let i = 0; i < n; i++) {
    const c = LUT[Math.max(0, Math.min(255, Math.round(((values[i] - lo_) / span) * 255)))];
    out[3 * i] = c[0]; out[3 * i + 1] = c[1]; out[3 * i + 2] = c[2];
  }
  return out;
}
const zs = (pos) => axis(pos, 2);
const colourCache = {};
const ranges = {};
function colours(layer, mode) {
  const key = layer + mode;
  if (colourCache[key]) return colourCache[key];
  const isDense = layer === 'dense';
  const pos = isDense ? densePos : sparsePos, n = isDense ? meta.dense_count : nSparse;
  let out, range;
  if (mode === 'rgb') out = rgbFloat(isDense ? denseRgb : sparseRgb);
  else if (mode === 'height') {
    const z = zs(pos); range = [percentile(z, 0.02), percentile(z, 0.98)];
    out = mapped(z, range[0], range[1], n);
  } else if (mode === 'error') { range = [0, 2]; out = mapped(sparseErr, 0, 2, n); }
  else { range = [2, Math.max(6, Math.round(percentile(sparseTrack, 0.98)))]; out = mapped(sparseTrack, range[0], range[1], n); }
  colourCache[key] = out; ranges[key] = range;
  return out;
}

// ---------------------------------------------------------------- point layers
function makePoints(pos, col, size) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('color', new THREE.BufferAttribute(col, 3));
  const m = new THREE.PointsMaterial({ size, sizeAttenuation: false, vertexColors: true });
  const p = new THREE.Points(g, m);
  p.frustumCulled = false;
  return p;
}
const sparse = makePoints(sparsePos, colours('sparse', 'rgb'), 3);
scene.add(sparse);
let dense = null;
if (hasDense) { dense = makePoints(densePos, colours('dense', 'rgb'), 1.5); scene.add(dense); }
let seenPoints = null;   // highlight of the selected image's 3D points

// ---------------------------------------------------------------- surface mesh
const toLinear = (c) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));
const LIN = Float32Array.from({ length: 256 }, (_, i) => toLinear(i / 255));
let surf = null, orthoImg = null, onOrthoLoaded = null;
let mesh = null, meshInfo = { vertices: 0, triangles: 0 };
const surfaceColours = {};
function surfaceColour(mode, rgb, zv) {
  if (surfaceColours[mode]) return surfaceColours[mode];
  const n = zv.length, out = new Float32Array(3 * n);
  if (mode === 'rgb' || mode === 'ortho') for (let i = 0; i < 3 * n; i++) out[i] = LIN[rgb[i]];
  else if (mode === 'grey') out.fill(LIN[168]);
  else {
    const lo_ = percentile(zv, 0.02), hi_ = percentile(zv, 0.98), span = hi_ - lo_ || 1;
    ranges.surfaceheight = [lo_, hi_];
    for (let i = 0; i < n; i++) {
      const c = LUT[Math.max(0, Math.min(255, Math.round(((zv[i] - lo_) / span) * 255)))];
      out[3 * i] = toLinear(c[0]); out[3 * i + 1] = toLinear(c[1]); out[3 * i + 2] = toLinear(c[2]);
    }
  }
  return (surfaceColours[mode] = out);
}
if (hasSurface) {
  const S = meta.surface, z = seg('surface_z', Float32Array), rgb8 = seg('surface_rgb', Uint8Array);
  surf = { S, z, rgb8 };
  const nx = S.nx, ny = S.ny, index = new Int32Array(nx * ny).fill(-1);
  let n = 0;
  for (let i = 0; i < z.length; i++) if (z[i] === z[i]) index[i] = n++;
  const pos = new Float32Array(3 * n), zv = new Float32Array(n), rgb = new Uint8Array(3 * n);
  for (let iy = 0; iy < ny; iy++) for (let ix = 0; ix < nx; ix++) {
    const i = iy * nx + ix, k = index[i];
    if (k < 0) continue;
    pos[3 * k] = S.x0 + (ix + 0.5) * S.cell; pos[3 * k + 1] = S.y0 + (iy + 0.5) * S.cell; pos[3 * k + 2] = z[i]; zv[k] = z[i];
    rgb[3 * k] = rgb8[3 * i]; rgb[3 * k + 1] = rgb8[3 * i + 1]; rgb[3 * k + 2] = rgb8[3 * i + 2];
  }
  let quads = 0;
  for (let iy = 0; iy < ny - 1; iy++) for (let ix = 0; ix < nx - 1; ix++) {
    const i = iy * nx + ix;
    if (index[i] >= 0 && index[i + 1] >= 0 && index[i + nx] >= 0 && index[i + nx + 1] >= 0) quads++;
  }
  const faces = new Uint32Array(6 * quads);
  let f = 0;
  for (let iy = 0; iy < ny - 1; iy++) for (let ix = 0; ix < nx - 1; ix++) {
    const i = iy * nx + ix, a = index[i], b = index[i + 1], c = index[i + nx], d = index[i + nx + 1];
    if (a < 0 || b < 0 || c < 0 || d < 0) continue;
    if (Math.abs(zv[a] - zv[d]) <= Math.abs(zv[b] - zv[c])) { faces.set([a, b, d, a, d, c], f); }
    else { faces.set([a, b, c, b, d, c], f); }
    f += 6;
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('color', new THREE.BufferAttribute(surfaceColour('rgb', rgb, zv), 3));
  g.setIndex(new THREE.BufferAttribute(faces, 1));
  g.computeVertexNormals();
  g.computeBoundingSphere();
  mesh = new THREE.Mesh(g, new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide }));
  mesh.userData = { rgb, zv };
  mesh.frustumCulled = false;
  scene.add(mesh);
  if (S.ortho) {
    const O = S.ortho, uv = new Float32Array(2 * n);
    for (let k = 0; k < n; k++) { uv[2 * k] = (pos[3 * k] - O.xmin) / (O.width * O.px); uv[2 * k + 1] = (O.ymax - pos[3 * k + 1]) / (O.height * O.px); }
    g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    const img = new Image();
    img.onload = () => {
      const tex = new THREE.Texture(img); tex.colorSpace = THREE.SRGBColorSpace; tex.flipY = false;
      tex.anisotropy = renderer.capabilities.getMaxAnisotropy(); tex.generateMipmaps = true; tex.minFilter = THREE.LinearMipmapLinearFilter;
      tex.needsUpdate = true;
      mesh.userData.orthoMat = new THREE.MeshBasicMaterial({ map: tex, side: THREE.DoubleSide });
      mesh.userData.vertexMat = mesh.material;
      orthoImg = img; if (onOrthoLoaded) onOrthoLoaded();
      redraw = true; applyColours();
    };
    img.src = URL.createObjectURL(new Blob([seg('ortho_jpg', Uint8Array)], { type: 'image/jpeg' }));
  }
  meshInfo = { vertices: n, triangles: faces.length / 3 };
  scene.add(new THREE.HemisphereLight(0xffffff, 0x556070, 1.35));
  const headlight = new THREE.DirectionalLight(0xffffff, 1.9);
  headlight.position.set(0.4, 0.6, 1); camera.add(headlight); headlight.target.position.set(0, 0, -1); camera.add(headlight.target);
  scene.add(camera);
}

// ---------------------------------------------------------------- cameras
const camCentre = cams.map((c) => new THREE.Vector3(...c.centre));
const camRot = cams.map((c) => new THREE.Matrix3().fromArray(c.rot).transpose());   // fromArray is column major
function spacing() {
  if (cams.length < 2) return extent * 0.05;
  const d = camCentre.map((p, i) => { let best = Infinity; camCentre.forEach((q, j) => { if (i !== j) best = Math.min(best, p.distanceTo(q)); }); return best; }).sort((a, b) => a - b);
  return d[Math.floor(d.length / 2)] || extent * 0.05;
}
const baseFrustum = Math.min(extent * 0.06, Math.max(extent * 0.008, spacing() * 0.45));
let frustumScale = 1;
const camLines = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0x7f93b8, transparent: true, opacity: 0.85 }));
camLines.frustumCulled = false;
scene.add(camLines);
function frustumCorners(i, depth) {
  const c = cams[i], hw = (c.width / 2 / c.focal) * depth, hh = (c.height / 2 / c.focal) * depth;
  return [[-hw, -hh, depth], [hw, -hh, depth], [hw, hh, depth], [-hw, hh, depth]].map(([x, y, z]) =>
    new THREE.Vector3(x, y, z).applyMatrix3(camRot[i]).add(camCentre[i]));
}
function frustumSegments(i, depth) {
  const k = frustumCorners(i, depth), o = camCentre[i], s = [];
  for (let a = 0; a < 4; a++) { s.push(o, k[a], k[a], k[(a + 1) % 4]); }
  const top = k[0].clone().lerp(k[1], 0.5), tip = top.clone().add(k[0].clone().sub(k[3]).multiplyScalar(0.25));
  s.push(k[0], tip, k[1], tip);                       // small roof marks the top of the image
  return s;
}
function rebuildFrustums() {
  const depth = baseFrustum * frustumScale, pts = [];
  cams.forEach((_, i) => pts.push(...frustumSegments(i, depth)));
  camLines.geometry.setFromPoints(pts);
  if (selected >= 0) buildSelectedFrustum();
}
const pathLine = new THREE.Line(new THREE.BufferGeometry().setFromPoints(camCentre), new THREE.LineBasicMaterial({ color: 0x4f6df5, transparent: true, opacity: 0.55 }));
scene.add(pathLine);

const selGroup = new THREE.Group(); scene.add(selGroup);
const textures = {};
function textureFor(i) {
  if (textures[i]) return textures[i];
  const c = cams[i]; if (!c.thumb) return null;
  const [o, l] = meta.blob[c.thumb];
  const url = URL.createObjectURL(new Blob([bytes.subarray(o, o + l)], { type: 'image/jpeg' }));
  const tex = new THREE.TextureLoader().load(url, () => { redraw = true; });
  tex.colorSpace = THREE.SRGBColorSpace;
  return (textures[i] = tex);
}
function buildSelectedFrustum() {
  selGroup.clear();
  const depth = baseFrustum * frustumScale, k = frustumCorners(selected, depth);
  const lines = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(frustumSegments(selected, depth)),
    new THREE.LineBasicMaterial({ color: 0xffb454 }));
  lines.frustumCulled = false; selGroup.add(lines);
  const tex = textureFor(selected);
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute([...k[0].toArray(), ...k[1].toArray(), ...k[2].toArray(), ...k[3].toArray()], 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute([0, 1, 1, 1, 1, 0, 0, 0], 2));
  g.setIndex([0, 1, 2, 0, 2, 3]);
  const mat = new THREE.MeshBasicMaterial({ map: tex, color: tex ? 0xffffff : 0xffb454, side: THREE.DoubleSide, transparent: true, opacity: tex ? 0.92 : 0.25 });
  const quad = new THREE.Mesh(g, mat); quad.frustumCulled = false; selGroup.add(quad);
}

// ---------------------------------------------------------------- ground
let grid = null, axes = null;
function buildGrid() {
  if (grid) { scene.remove(grid); grid.geometry.dispose(); }
  const size = Math.max(extent * 1.6, 1);
  const step = Math.pow(10, Math.floor(Math.log10(size / 12)));
  const n = Math.ceil(size / step / 2) * 2;
  grid = new THREE.GridHelper(n * step, n, THEMES[theme].grid, THEMES[theme].grid2);
  grid.rotation.x = Math.PI / 2;
  grid.position.set(mid[0], mid[1], groundZ - extent * 0.01);
  grid.visible = $('l-grid').checked;
  scene.add(grid);
  $('l-grid').closest('.row').querySelector('b').textContent = `Ground grid (${step >= 1 ? step : step.toFixed(2)} ${unit})`;
}

// ---------------------------------------------------------------- camera moves
let tween = null, redraw = true;
function flyTo(pos, target, fov) {
  tween = { t0: performance.now(), dur: 650, p0: camera.position.clone(), p1: pos, g0: controls.target.clone(), g1: target, f0: camera.fov, f1: fov || camera.fov };
}
function stepTween(now) {
  if (!tween) return;
  let u = Math.min(1, (now - tween.t0) / tween.dur); u = u * u * (3 - 2 * u);
  camera.position.lerpVectors(tween.p0, tween.p1, u);
  controls.target.lerpVectors(tween.g0, tween.g1, u);
  camera.fov = tween.f0 + (tween.f1 - tween.f0) * u; camera.updateProjectionMatrix();
  if (u >= 1) tween = null;
}
const centre = new THREE.Vector3(mid[0], mid[1], mid[2]);
function view(kind) {
  if (kind === 'map') {            // north up, nearly orthographic (narrow field of view), like a web map
    const fov = 9, d = (extent * 0.62) / Math.tan((fov / 2) * Math.PI / 180);
    flyTo(centre.clone().add(new THREE.Vector3(0, -0.0002, 1).normalize().multiplyScalar(d)), centre.clone(), fov);
    return;
  }
  const d = extent * 1.15;
  const dir = kind === 'top' ? new THREE.Vector3(0.0001, -0.0001, 1) : kind === 'side' ? new THREE.Vector3(0, -1, 0.12) : new THREE.Vector3(0.75, -1.05, 0.8);
  flyTo(centre.clone().add(dir.normalize().multiplyScalar(d)), centre.clone(), 50);
}
function lookThrough(i) {
  const c = cams[i], f = new THREE.Vector3(0, 0, 1).applyMatrix3(camRot[i]);
  const pid = seg(c.pid, Uint32Array); const depths = [];
  for (let k = 0; k < pid.length && depths.length < 4000; k++) {
    if (pid[k] === NONE) continue;
    const p = new THREE.Vector3(sparsePos[3 * pid[k]], sparsePos[3 * pid[k] + 1], sparsePos[3 * pid[k] + 2]);
    depths.push(p.sub(camCentre[i]).dot(f));
  }
  depths.sort((a, b) => a - b);
  const depth = depths.length ? Math.max(depths[Math.floor(depths.length / 2)], extent * 0.01) : extent * 0.3;
  const fov = Math.min(95, Math.max(25, (2 * Math.atan(c.height / 2 / c.focal) * 180) / Math.PI));
  flyTo(camCentre[i].clone(), camCentre[i].clone().add(f.multiplyScalar(depth)), fov);
}

// ---------------------------------------------------------------- selection and image panel
let selected = -1, markerPid = -1;
const marker = new THREE.Mesh(new THREE.SphereGeometry(1, 20, 14), new THREE.MeshBasicMaterial({ color: 0xffb454, depthTest: false }));
marker.visible = false; marker.renderOrder = 10; scene.add(marker);

function setSeen() {
  if (seenPoints) { scene.remove(seenPoints); seenPoints.geometry.dispose(); seenPoints = null; }
  if (selected < 0 || !$('k-seen').checked) return;
  const pid = seg(cams[selected].pid, Uint32Array), pos = new Float32Array(pid.length * 3), col = new Float32Array(pid.length * 3);
  let n = 0;
  for (let k = 0; k < pid.length; k++) {
    if (pid[k] === NONE) continue;
    pos.set(sparsePos.subarray(3 * pid[k], 3 * pid[k] + 3), 3 * n);
    col[3 * n] = 1; col[3 * n + 1] = 0.7; col[3 * n + 2] = 0.2; n++;
  }
  seenPoints = makePoints(pos.subarray(0, 3 * n), col.subarray(0, 3 * n), Number($('s-sparse').value) + 2);
  seenPoints.renderOrder = 5; seenPoints.material.depthTest = true;
  scene.add(seenPoints);
}
function select(i, fly = true) {
  if (i < 0 || i >= cams.length) return;
  selected = i; markerPid = -1; marker.visible = false;
  buildSelectedFrustum(); setSeen();
  $('right').hidden = false;
  const c = cams[i];
  $('r-name').textContent = c.name;
  $('r-sub').textContent = `image ${i + 1} of ${cams.length} · ${c.width}×${c.height} · focal ${c.focal.toFixed(0)} px`;
  $('kp-sub').textContent = `${fmt(c.keypoints)} found, ${fmt(c.triangulated)} have a 3D point`;
  $('kp-info').innerHTML = 'Click a green keypoint to find its 3D point.';
  document.querySelectorAll('.item').forEach((el) => el.classList.toggle('active', Number(el.dataset.i) === i));
  const active = document.querySelector('.item.active'); if (active) active.scrollIntoView({ block: 'nearest' });
  drawImagePanel();
  if (fly) lookThrough(i);
  redraw = true;
}
function deselect() {
  selected = -1; selGroup.clear(); marker.visible = false; setSeen();
  $('right').hidden = true;
  document.querySelectorAll('.item.active').forEach((el) => el.classList.remove('active'));
  redraw = true;
}
const thumbImages = {};
function thumbImage(i, done) {
  if (thumbImages[i]) return done(thumbImages[i]);
  const c = cams[i]; if (!c.thumb) return done(null);
  const [o, l] = meta.blob[c.thumb];
  const img = new Image();
  img.onload = () => { thumbImages[i] = img; done(img); };
  img.src = URL.createObjectURL(new Blob([bytes.subarray(o, o + l)], { type: 'image/jpeg' }));
}
let panelKeypoints = [];
function drawImagePanel() {
  if (selected < 0) return;
  const c = cams[selected], cv = $('img-canvas'), cssW = Math.max(120, $('right').clientWidth - 28);
  const ratio = window.devicePixelRatio || 1, aspect = c.height / c.width;
  cv.width = Math.round(cssW * ratio); cv.height = Math.round(cssW * aspect * ratio);
  const g = cv.getContext('2d');
  thumbImage(selected, (img) => {
    if (selected < 0 || cams[selected] !== c) return;
    g.fillStyle = '#10141c'; g.fillRect(0, 0, cv.width, cv.height);
    if (img) g.drawImage(img, 0, 0, cv.width, cv.height);
    const xy = seg(c.kp, Uint16Array), sx = cv.width / c.width, r = Math.max(1.6, 2.1 * ratio);
    panelKeypoints = [];
    if ($('k-show').checked) {
      const showUn = $('k-un').checked;
      const draw = (from, to, color) => {
        g.fillStyle = color; g.beginPath();
        for (let k = from; k < to; k++) { const x = xy[2 * k] * sx, y = xy[2 * k + 1] * sx; g.moveTo(x + r, y); g.arc(x, y, r, 0, 6.2832); }
        g.fill();
      };
      if (showUn) draw(c.triangulated, c.shown, 'rgba(255,180,84,.85)');
      draw(0, c.triangulated, 'rgba(61,220,151,.95)');
      for (let k = 0; k < c.triangulated; k++) panelKeypoints.push([xy[2 * k] * sx / ratio, xy[2 * k + 1] * sx / ratio, k]);
    }
    if (markerPid >= 0) {
      const pid = seg(c.pid, Uint32Array);
      for (let k = 0; k < pid.length; k++) if (pid[k] === markerPid) {
        g.strokeStyle = '#fff'; g.lineWidth = 2 * ratio; g.beginPath();
        g.arc(xy[2 * k] * sx, xy[2 * k + 1] * sx, 7 * ratio, 0, 6.2832); g.stroke();
      }
    }
  });
}
$('img-canvas').addEventListener('click', (e) => {
  if (selected < 0) return;
  const r = e.currentTarget.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
  let best = -1, bd = 14 * 14;
  for (const [px, py, k] of panelKeypoints) { const d = (px - x) ** 2 + (py - y) ** 2; if (d < bd) { bd = d; best = k; } }
  if (best < 0) return;
  const pid = seg(cams[selected].pid, Uint32Array)[best];
  showPoint(pid);
});
function showPoint(pid) {
  markerPid = pid;
  const p = new THREE.Vector3(sparsePos[3 * pid], sparsePos[3 * pid + 1], sparsePos[3 * pid + 2]);
  marker.position.copy(p); marker.scale.setScalar(extent * 0.004); marker.visible = true;
  const dist = selected >= 0 ? p.distanceTo(camCentre[selected]) : 0;
  $('kp-info').innerHTML = `<b>3D point #${pid}</b><br>seen in ${sparseTrack[pid]} images · reprojection error ${sparseErr[pid].toFixed(2)} px<br>${dist.toFixed(1)} ${unit} from this camera`;
  drawImagePanel(); redraw = true;
}

// ---------------------------------------------------------------- measuring
let measuring = false, measurePts = [];
const measureGroup = new THREE.Group(); scene.add(measureGroup);
const raycaster = new THREE.Raycaster();
function pick(ev) {
  const rect = canvas.getBoundingClientRect(), mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
  camera.updateMatrixWorld();
  if (mesh && mesh.visible) {
    raycaster.setFromCamera(new THREE.Vector2((mx / rect.width) * 2 - 1, -((my / rect.height) * 2 - 1)), camera);
    const hit = raycaster.intersectObject(mesh, false)[0];
    if (hit) return hit.point.clone();
  }
  const m = new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).elements;
  const R2 = 11 * 11; let bestW = Infinity, best = null;
  const layers = [];
  if (dense && dense.visible) layers.push(densePos);
  if (sparse.visible) layers.push(sparsePos);
  for (const pos of layers) {
    for (let i = 0, n = pos.length / 3; i < n; i++) {
      const x = pos[3 * i], y = pos[3 * i + 1], z = pos[3 * i + 2];
      const w = m[3] * x + m[7] * y + m[11] * z + m[15];
      if (w <= 0 || w >= bestW) continue;
      const sx = ((m[0] * x + m[4] * y + m[8] * z + m[12]) / w * 0.5 + 0.5) * rect.width;
      const sy = (1 - ((m[1] * x + m[5] * y + m[9] * z + m[13]) / w * 0.5 + 0.5)) * rect.height;
      if ((sx - mx) ** 2 + (sy - my) ** 2 < R2) { bestW = w; best = new THREE.Vector3(x, y, z); }
    }
  }
  return best;
}
function drawMeasure() {
  measureGroup.clear();
  const r = extent * 0.0035;
  for (const p of measurePts) {
    const s = new THREE.Mesh(new THREE.SphereGeometry(r, 16, 12), new THREE.MeshBasicMaterial({ color: 0xffffff, depthTest: false }));
    s.position.copy(p); s.renderOrder = 11; measureGroup.add(s);
  }
  if (measurePts.length === 2) {
    const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints(measurePts), new THREE.LineBasicMaterial({ color: 0xffffff, depthTest: false }));
    l.renderOrder = 11; measureGroup.add(l);
    const d = measurePts[0].distanceTo(measurePts[1]), dz = Math.abs(measurePts[1].z - measurePts[0].z), dh = Math.hypot(measurePts[1].x - measurePts[0].x, measurePts[1].y - measurePts[0].y);
    const el = $('measure-label'); el.hidden = false;
    el.innerHTML = `${d.toFixed(2)} ${unit}<small>horizontal ${dh.toFixed(2)} · vertical ${dz.toFixed(2)}</small>`;
  } else $('measure-label').hidden = true;
  redraw = true;
}
function placeMeasureLabel() {
  if (measurePts.length !== 2) return;
  const p = measurePts[0].clone().lerp(measurePts[1], 0.5).project(camera), el = $('measure-label');
  if (p.z > 1) { el.style.display = 'none'; return; }
  el.style.display = ''; el.style.left = ((p.x * 0.5 + 0.5) * window.innerWidth) + 'px'; el.style.top = ((1 - (p.y * 0.5 + 0.5)) * window.innerHeight) + 'px';
}
function setMeasure(on) {
  measuring = on; $('v-measure').classList.toggle('on', on);
  canvas.style.cursor = on ? 'crosshair' : '';
  if (!on) { measurePts = []; drawMeasure(); }
  hint(on ? 'Measure: click two points on the point cloud' : null);
}

// ---------------------------------------------------------------- canvas clicks
let down = null;
canvas.addEventListener('pointerdown', (e) => { down = { x: e.clientX, y: e.clientY, t: performance.now() }; });
canvas.addEventListener('pointerup', (e) => {
  if (!down || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 4 || performance.now() - down.t > 600) { down = null; return; }
  down = null;
  if (measuring) {
    const p = pick(e); if (!p) return;
    if (measurePts.length >= 2) measurePts = [];
    measurePts.push(p); drawMeasure(); return;
  }
  if (!$('l-cams').checked) return;
  const rect = canvas.getBoundingClientRect(); camera.updateMatrixWorld();
  let best = -1, bd = 16 * 16;
  camCentre.forEach((c, i) => {
    const p = c.clone().project(camera); if (p.z > 1) return;
    const dx = (p.x * 0.5 + 0.5) * rect.width - (e.clientX - rect.left), dy = (1 - (p.y * 0.5 + 0.5)) * rect.height - (e.clientY - rect.top);
    if (dx * dx + dy * dy < bd) { bd = dx * dx + dy * dy; best = i; }
  });
  if (best >= 0) select(best);
});

// ---------------------------------------------------------------- UI wiring
function legend(layer, mode) {
  const key = layer + mode, r = ranges[key], el = $('legend');
  if (!r) { el.hidden = true; return; }
  el.hidden = false;
  $('legend-bar').style.background = 'linear-gradient(90deg,' + Array.from({ length: 9 }, (_, i) => { const c = turbo(i / 8); return `rgb(${c.map((v) => Math.round(v * 255)).join(',')})`; }).join(',') + ')';
  const f = (v) => (mode === 'height' ? v + meta.origin[2] : v).toFixed(mode === 'track' ? 0 : 1);
  const label = { height: `height (${unit})`, error: 'reprojection error (px)', track: 'images per point' }[mode];
  $('lg-min').textContent = f(r[0]); $('lg-mid').textContent = label; $('lg-max').textContent = f(r[1]);
}
function applyColours() {
  const sm = $('c-sparse').value, dm = $('c-dense').value;
  sparse.geometry.attributes.color.array = colours('sparse', sm); sparse.geometry.attributes.color.needsUpdate = true;
  if (dense) { dense.geometry.attributes.color.array = colours('dense', dm); dense.geometry.attributes.color.needsUpdate = true; }
  const surfMode = $('c-surface').value;
  if (mesh && mesh.userData.orthoMat) mesh.material = surfMode === 'ortho' ? mesh.userData.orthoMat : mesh.userData.vertexMat;
  if (mesh && surfMode !== 'ortho') {
    mesh.geometry.attributes.color.array = surfaceColour(surfMode, mesh.userData.rgb, mesh.userData.zv);
    mesh.geometry.attributes.color.needsUpdate = true;
  }
  if (mesh && mesh.visible && surfMode === 'height') legend('surface', 'height');
  else if (dense && dense.visible && dm !== 'rgb') legend('dense', dm);
  else legend('sparse', sm);
  redraw = true;
}
function layerToggle(id, fn) { $(id).addEventListener('change', () => { fn($(id).checked); applyColours(); redraw = true; }); }
layerToggle('l-surface', (v) => { if (mesh) mesh.visible = v; });
layerToggle('l-sparse', (v) => { sparse.visible = v; if (seenPoints) seenPoints.visible = true; });
layerToggle('l-dense', (v) => { if (dense) dense.visible = v; });
layerToggle('l-cams', (v) => { camLines.visible = v; selGroup.visible = v; });
layerToggle('l-path', (v) => { pathLine.visible = v; });
layerToggle('l-grid', (v) => { grid.visible = v; });
$('c-sparse').addEventListener('change', applyColours);
$('c-surface').addEventListener('change', applyColours);
$('c-dense').addEventListener('change', applyColours);
$('s-sparse').addEventListener('input', () => { sparse.material.size = Number($('s-sparse').value); if (seenPoints) seenPoints.material.size = sparse.material.size + 2; redraw = true; });
$('s-dense').addEventListener('input', () => { if (dense) dense.material.size = Number($('s-dense').value); redraw = true; });
$('s-cam').addEventListener('input', () => { frustumScale = Number($('s-cam').value); rebuildFrustums(); redraw = true; });
$('v-fit').onclick = () => view('fit'); $('v-top').onclick = () => view('top'); $('v-map').onclick = () => view('map'); $('v-side').onclick = () => view('side');
$('v-measure').onclick = () => setMeasure(!measuring);
function setTheme(t) {
  theme = t; document.documentElement.dataset.theme = t; scene.background = new THREE.Color(THEMES[t].bg); buildGrid(); redraw = true;
}
$('v-theme').onclick = () => setTheme(theme === 'dark' ? 'light' : 'dark');
$('v-shot').onclick = () => {
  renderer.render(scene, camera);
  canvas.toBlob((b) => { const a = document.createElement('a'); a.href = URL.createObjectURL(b); a.download = `${meta.title || 'Ziggurat SFM'}_view.png`; a.click(); });
};
$('toggle-left').onclick = () => $('left').classList.toggle('collapsed');
$('r-close').onclick = deselect;
$('r-prev').onclick = () => select((selected - 1 + cams.length) % cams.length);
$('r-next').onclick = () => select((selected + 1) % cams.length);
$('r-look').onclick = () => lookThrough(selected);
['k-show', 'k-un'].forEach((id) => $(id).addEventListener('change', drawImagePanel));
$('k-seen').addEventListener('change', () => { setSeen(); redraw = true; });
window.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'SELECT' || e.metaKey || e.ctrlKey) return;
  const k = e.key.toLowerCase(), flip = (id) => { $(id).checked = !$(id).checked; $(id).dispatchEvent(new Event('change')); };
  if (k === 'f') view('fit'); else if (k === 'n') view('map'); else if (k === 't') view('top'); else if (k === 'y') view('side');
  else if (k === 'u' && mesh) flip('l-surface'); else if (k === 'd' && dense) flip('l-dense'); else if (k === 's') flip('l-sparse'); else if (k === 'c') flip('l-cams');
  else if (k === 'g') flip('l-grid'); else if (k === 'p') flip('l-path'); else if (k === 'm') setMeasure(!measuring);
  else if (k === 'k' && selected >= 0) { flip('k-show'); }
  else if (k === 'arrowright' && cams.length) select(selected < 0 ? 0 : (selected + 1) % cams.length);
  else if (k === 'arrowleft' && cams.length) select(selected < 0 ? 0 : (selected - 1 + cams.length) % cams.length);
  else if (k === '?' || k === '/') $('help').hidden = !$('help').hidden;
  else if (k === 'escape') { $('help').hidden = true; if (measuring && measurePts.length) { measurePts = []; drawMeasure(); } else if (measuring) setMeasure(false); else deselect(); }
});
function hint(text) {
  const el = $('hint'); if (text) { el.textContent = text; el.hidden = false; el.style.opacity = 1; }
  else el.style.opacity = 0;
}
controls.addEventListener('start', () => { tween = null; if (!measuring) hint(null); });


// ---------------------------------------------------------------- first person walk and minimap
// An observer stands on the surface (eye height above the surface grid) and looks around like a
// street view pegman: drag to look, double click the ground to walk there, W A S D or the arrow
// keys to move. The minimap shows where the observer is and which way it faces; click it to jump.
const walk = { on: false, armed: false, x: 0, y: 0, yaw: Math.PI / 2, pitch: -0.05, fov: 70, glide: null, saved: null };
const eyeDefault = unit === 'm' ? 1.7 : extent * 0.004;
$('s-eye').min = (eyeDefault * 0.3).toFixed(3); $('s-eye').max = (eyeDefault * 15).toFixed(3); $('s-eye').step = (eyeDefault * 0.05).toFixed(3); $('s-eye').value = eyeDefault;
const eyeHeight = () => Number($('s-eye').value);
const held = new Set();
let mmDirty = true, mmBase = null;

function groundAt(x, y) {
  if (!surf) return null;
  const { S, z } = surf, fx = (x - S.x0) / S.cell - 0.5, fy = (y - S.y0) / S.cell - 0.5;
  const ix = Math.floor(fx), iy = Math.floor(fy), ax = fx - ix, ay = fy - iy;
  let sum = 0, wsum = 0;
  for (let j = 0; j < 2; j++) for (let i = 0; i < 2; i++) {
    const cx = ix + i, cy = iy + j;
    if (cx < 0 || cy < 0 || cx >= S.nx || cy >= S.ny) continue;
    const v = z[cy * S.nx + cx]; if (v !== v) continue;
    const w = (i ? ax : 1 - ax) * (j ? ay : 1 - ay); sum += v * w; wsum += w;
  }
  return wsum > 0.25 ? sum / wsum : null;
}
// first point where a ray meets the surface grid, found by marching and then bisecting
function rayHit(o, d, maxDist = extent * 4) {
  if (!surf) return null;
  const base = surf.S.cell * 0.5;
  let t = 0, prev = 0;
  while (t < maxDist) {
    const x = o.x + d.x * t, y = o.y + d.y * t, h = groundAt(x, y);
    if (h !== null && o.z + d.z * t <= h) {
      let a = prev, b = t;
      for (let k = 0; k < 14; k++) { const m = (a + b) / 2, hm = groundAt(o.x + d.x * m, o.y + d.y * m); if (hm !== null && o.z + d.z * m <= hm) b = m; else a = m; }
      const px = o.x + d.x * b, py = o.y + d.y * b, hh = groundAt(px, py);
      return hh === null ? null : new THREE.Vector3(px, py, hh);
    }
    prev = t; t += Math.max(base, t * 0.002);
  }
  return null;
}
function mouseHit(e) {
  const r = canvas.getBoundingClientRect();
  camera.updateMatrixWorld();
  raycaster.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -(((e.clientY - r.top) / r.height) * 2 - 1)), camera);
  return rayHit(raycaster.ray.origin, raycaster.ray.direction);
}

const spot = new THREE.Mesh(new THREE.RingGeometry(0.62, 0.9, 40), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.9, depthTest: false, side: THREE.DoubleSide }));
spot.visible = false; spot.renderOrder = 12; scene.add(spot);

function applyWalkCamera() {
  const g = groundAt(walk.x, walk.y);
  const z = (g === null ? (walk.z ?? groundZ) : g) + eyeHeight(); walk.z = z - eyeHeight();
  const cp = Math.cos(walk.pitch);
  camera.position.set(walk.x, walk.y, z);
  camera.lookAt(walk.x + cp * Math.cos(walk.yaw), walk.y + cp * Math.sin(walk.yaw), z + Math.sin(walk.pitch));
  mmDirty = true; redraw = true;
}
function setWalkVisuals(on) {
  if (on) {
    walk.saved = { pos: camera.position.clone(), target: controls.target.clone(), fov: camera.fov, near: camera.near, bg: scene.background,
      vis: [camLines, selGroup, pathLine, grid, marker, sparse, dense].map((o) => (o ? o.visible : false)) };
    [camLines, selGroup, pathLine, grid, marker, sparse].forEach((o) => { o.visible = false; });
    if (dense) dense.visible = false;
    if (mesh) mesh.visible = true;
    camera.near = Math.max(extent * 0.00004, 0.03);
    scene.background = new THREE.Color(0xa9c4e4);
  } else if (walk.saved) {
    const sv = walk.saved;
    [camLines, selGroup, pathLine, grid, marker, sparse, dense].forEach((o, i) => { if (o) o.visible = sv.vis[i]; });
    camera.near = sv.near; scene.background = sv.bg; camera.fov = sv.fov; camera.up.set(0, 0, 1);
    camera.position.copy(sv.pos); controls.target.copy(sv.target); camera.lookAt(sv.target);
  }
  camera.updateProjectionMatrix();
}
function setObserver(x, y, yaw) {
  if (!surf || groundAt(x, y) === null) return false;
  walk.x = x; walk.y = y; if (yaw !== undefined) walk.yaw = yaw; walk.glide = null;
  if (!walk.on) {
    walk.on = true; walk.armed = false; setWalkVisuals(true);
    walk.panelWasOpen = !$('left').classList.contains('collapsed'); $('left').classList.add('collapsed');
    controls.enabled = false; tween = null;
    camera.fov = walk.fov; camera.updateProjectionMatrix();
    $('v-walk').classList.add('on'); $('minimap').hidden = false; canvas.style.cursor = 'grab';
    hint('Drag to look around · double click the ground to walk there · W A S D or arrows to move · wheel to zoom · Esc to leave');
    drawMinimapBase();
  }
  applyWalkCamera();
  return true;
}
function exitWalk() {
  if (!walk.on && !walk.armed) return;
  const wasOn = walk.on;
  walk.on = false; walk.armed = false; walk.glide = null; held.clear();
  if (wasOn) { setWalkVisuals(false); if (walk.panelWasOpen) $('left').classList.remove('collapsed'); }
  controls.enabled = true; controls.update();
  spot.visible = false; $('v-walk').classList.remove('on'); $('minimap').hidden = true; canvas.style.cursor = measuring ? 'crosshair' : '';
  hint(null); redraw = true;
}
function armWalk() {
  if (!surf) { hint('Walk mode needs a dense cloud (surface)'); return; }
  if (walk.on) { exitWalk(); return; }
  if (walk.armed) { exitWalk(); return; }
  walk.armed = true; if (measuring) setMeasure(false);
  $('v-walk').classList.add('on'); canvas.style.cursor = 'crosshair';
  hint('Click on the surface to put the observer there (Esc cancels)');
}
function glideTo(x, y) {
  if (groundAt(x, y) === null) return;
  const dist = Math.hypot(x - walk.x, y - walk.y);
  if (dist < 1e-6) return;
  const target = Math.atan2(y - walk.y, x - walk.x);
  walk.glide = { t0: performance.now(), dur: Math.min(2600, 350 + (dist / (eyeDefault * 3.2)) * 1000), x0: walk.x, y0: walk.y, x1: x, y1: y,
    yaw0: walk.yaw, dyaw: Math.atan2(Math.sin(target - walk.yaw), Math.cos(target - walk.yaw)) };
}
function walkStep(now, dt) {
  if (!walk.on) return;
  if (walk.glide) {
    const g = walk.glide, u = Math.min(1, (now - g.t0) / g.dur), e = u * u * (3 - 2 * u), turn = Math.min(1, u * 3);
    walk.x = g.x0 + (g.x1 - g.x0) * e; walk.y = g.y0 + (g.y1 - g.y0) * e; walk.yaw = g.yaw0 + g.dyaw * (turn * turn * (3 - 2 * turn));
    if (u >= 1) walk.glide = null;
    applyWalkCamera();
  }
  if (held.size && dt > 0) {
    let f = 0, s = 0, t = 0;
    if (held.has('w') || held.has('arrowup')) f += 1; if (held.has('s') || held.has('arrowdown')) f -= 1;
    if (held.has('d')) s += 1; if (held.has('a')) s -= 1;
    if (held.has('arrowright')) t -= 1; if (held.has('arrowleft')) t += 1;
    if (f || s || t) {
      walk.glide = null;
      const v = eyeDefault * 2.4 * (held.has('shift') ? 3 : 1) * dt, c = Math.cos(walk.yaw), sn = Math.sin(walk.yaw);
      const nx = walk.x + (c * f + sn * s) * v, ny = walk.y + (sn * f - c * s) * v;
      if (groundAt(nx, ny) !== null) { walk.x = nx; walk.y = ny; }
      walk.yaw += t * 1.4 * dt;
      applyWalkCamera();
    }
  }
}

// mouse: look around, double click to walk, hover shows where a double click would go
let look = null;
canvas.addEventListener('pointerdown', (e) => {
  if (!walk.on) return;
  look = { x: e.clientX, y: e.clientY }; canvas.setPointerCapture(e.pointerId); canvas.style.cursor = 'grabbing';
});
canvas.addEventListener('pointermove', (e) => {
  if (!walk.on) return;
  if (look) {
    const k = (camera.fov / 70) * 0.0042;
    walk.yaw -= (e.clientX - look.x) * k; walk.pitch = Math.max(-1.45, Math.min(1.45, walk.pitch + (e.clientY - look.y) * k));
    look.x = e.clientX; look.y = e.clientY; applyWalkCamera(); spot.visible = false; return;
  }
  const h = mouseHit(e);
  if (h) { const dist = camera.position.distanceTo(h); spot.position.set(h.x, h.y, h.z + dist * 0.002); spot.scale.setScalar(Math.max(eyeDefault * 0.25, dist * 0.022)); spot.visible = true; }
  else spot.visible = false;
  redraw = true;
});
canvas.addEventListener('pointerup', () => { if (walk.on) { look = null; canvas.style.cursor = 'grab'; } });
canvas.addEventListener('pointerleave', () => { if (walk.on && !look) { spot.visible = false; redraw = true; } });
canvas.addEventListener('dblclick', (e) => { if (!walk.on) return; const h = mouseHit(e); if (h) glideTo(h.x, h.y); });
canvas.addEventListener('wheel', (e) => {
  if (!walk.on) return; e.preventDefault();
  camera.fov = Math.max(25, Math.min(95, camera.fov + Math.sign(e.deltaY) * 4)); camera.updateProjectionMatrix(); mmDirty = true; redraw = true;
}, { passive: false });
// a plain click in bird view while the observer is being placed
canvas.addEventListener('pointerup', (e) => {
  if (!walk.armed || walk.on || !down || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 4) return;
  const h = mouseHit(e); if (!h) { hint('That spot is outside the surface. Click on the surface.'); return; }
  const d = new THREE.Vector3(); camera.getWorldDirection(d);
  const yaw = Math.hypot(d.x, d.y) > 0.2 ? Math.atan2(d.y, d.x) : Math.PI / 2;     // face where the bird view looks, north from straight above
  setObserver(h.x, h.y, yaw); down = null;
}, true);

// minimap
const mm = $('mm'), mmc = mm.getContext('2d');
function mmGeometry() {
  const S = surf.S, w = S.nx * S.cell, h = S.ny * S.cell, k = 210 / Math.max(w, h);
  return { S, w, h, k, W: Math.max(60, Math.round(w * k)), H: Math.max(60, Math.round(h * k)) };
}
function drawMinimapBase() {
  if (!surf) return;
  const g = mmGeometry(), dpr = Math.min(window.devicePixelRatio || 1, 2);
  mm.width = g.W * dpr; mm.height = g.H * dpr; mm.style.width = g.W + 'px'; mm.style.height = g.H + 'px';
  const base = document.createElement('canvas'); base.width = g.W * dpr; base.height = g.H * dpr;
  const b = base.getContext('2d');
  b.fillStyle = '#1b2230'; b.fillRect(0, 0, base.width, base.height);
  const { S, rgb8, z } = surf;
  // surface colours at low resolution first, the orthophoto on top once it has loaded
  const tmp = document.createElement('canvas'); tmp.width = S.nx; tmp.height = S.ny;
  const tc = tmp.getContext('2d'), id = tc.createImageData(S.nx, S.ny);
  for (let iy = 0; iy < S.ny; iy++) for (let ix = 0; ix < S.nx; ix++) {
    const i = iy * S.nx + ix, o = ((S.ny - 1 - iy) * S.nx + ix) * 4;     // north up
    if (z[i] === z[i]) { id.data[o] = rgb8[3 * i]; id.data[o + 1] = rgb8[3 * i + 1]; id.data[o + 2] = rgb8[3 * i + 2]; id.data[o + 3] = 255; }
  }
  tc.putImageData(id, 0, 0); b.imageSmoothingQuality = 'high'; b.drawImage(tmp, 0, 0, base.width, base.height);
  if (orthoImg && S.ortho) {
    const O = S.ortho, sx = base.width / g.w, sy = base.height / g.h;
    b.drawImage(orthoImg, (O.xmin - S.x0) * sx, (S.y0 + g.h - O.ymax) * sy, O.width * O.px * sx, O.height * O.px * sy);
  }
  mmBase = base; mmDirty = true;
}
onOrthoLoaded = () => { if (walk.on) drawMinimapBase(); };
function drawMinimap() {
  if (!walk.on || !mmBase) return;
  const g = mmGeometry(), c = mmc, dpr = mm.width / g.W;
  c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(0, 0, mm.width, mm.height); c.drawImage(mmBase, 0, 0);
  c.scale(dpr, dpr);
  const px = ((walk.x - g.S.x0) / g.w) * g.W, py = (1 - (walk.y - g.S.y0) / g.h) * g.H, ang = -walk.yaw, half = (camera.fov * camera.aspect * Math.PI / 180) / 2 * 0.62, R = 34;
  c.fillStyle = 'rgba(255,200,80,.38)'; c.beginPath(); c.moveTo(px, py); c.arc(px, py, R, ang - Math.min(half, 1.2), ang + Math.min(half, 1.2)); c.closePath(); c.fill();
  c.strokeStyle = 'rgba(255,200,80,.95)'; c.lineWidth = 1.2; c.stroke();
  c.fillStyle = '#fff'; c.strokeStyle = '#ff7a1a'; c.lineWidth = 2.5; c.beginPath(); c.arc(px, py, 4.5, 0, Math.PI * 2); c.fill(); c.stroke();
  c.fillStyle = 'rgba(255,255,255,.9)'; c.font = '700 10px sans-serif'; c.fillText('N', g.W - 12, 12);
  $('mm-info').textContent = `${walk.x.toFixed(0)}, ${walk.y.toFixed(0)} ${unit} · facing ${(((90 - walk.yaw * 180 / Math.PI) % 360 + 360) % 360).toFixed(0)}° · eye ${(walk.z + eyeHeight() - groundZ).toFixed(1)} ${unit} above the lowest point`;
  mmDirty = false;
}
function mmPoint(e) {
  const g = mmGeometry(), r = mm.getBoundingClientRect();
  return { x: g.S.x0 + ((e.clientX - r.left) / r.width) * g.w, y: g.S.y0 + (1 - (e.clientY - r.top) / r.height) * g.h };
}
let mmDrag = false;
mm.addEventListener('pointerdown', (e) => { if (!walk.on) return; mmDrag = true; mm.setPointerCapture(e.pointerId); const p = mmPoint(e); setObserver(p.x, p.y); });
mm.addEventListener('pointermove', (e) => { if (mmDrag && walk.on) { const p = mmPoint(e); setObserver(p.x, p.y); } });
mm.addEventListener('pointerup', () => { mmDrag = false; });
$('v-walk').onclick = armWalk;
$('s-eye').addEventListener('input', () => { if (walk.on) applyWalkCamera(); });
window.addEventListener('keydown', (e) => {
  if (e.metaKey || e.ctrlKey || e.target.tagName === 'SELECT') return;
  const k = e.key.toLowerCase();
  if (k === 'v') { armWalk(); e.stopImmediatePropagation(); return; }
  if (!walk.on) { if (k === 'escape' && walk.armed) { exitWalk(); e.stopImmediatePropagation(); } return; }
  if (k === 'escape') { exitWalk(); e.stopImmediatePropagation(); return; }
  if (['w', 'a', 's', 'd', 'arrowup', 'arrowdown', 'arrowleft', 'arrowright', 'shift'].includes(k)) { held.add(k); e.preventDefault(); e.stopImmediatePropagation(); }
}, true);
window.addEventListener('keyup', (e) => { held.delete(e.key.toLowerCase()); });
window.addEventListener('blur', () => held.clear());
let lastNow = 0;

// ---------------------------------------------------------------- build the page
document.title = `${meta.title} · Ziggurat SFM viewer`;
$('scene-title').textContent = meta.title;
const chips = [[fmt(nSparse), 'sparse points'], [String(cams.length), 'images'], [meta.mean_error.toFixed(2) + ' px', 'mean error']];
if (hasDense) chips.unshift([fmt(meta.dense_count), 'dense points']);
if (hasSurface) chips.unshift([fmt(meshInfo.triangles), 'surface triangles']);
$('chips').innerHTML = chips.map(([a, b]) => `<span class="chip"><b>${a}</b> ${b}</span>`).join('');
$('cam-sub').textContent = `${cams.length} registered images`;
$('img-count').textContent = `(${cams.length})`;
if (hasDense) $('dense-sub').textContent = meta.dense_total > meta.dense_count ? `${fmt(meta.dense_count)} of ${fmt(meta.dense_total)} points shown` : `${fmt(meta.dense_count)} points`;
else { $('l-dense').checked = false; $('l-dense').disabled = true; $('dense-sub').textContent = 'not exported (run with --dense)'; $('s-dense').disabled = true; $('c-dense').disabled = true; }
$('cam-list').innerHTML = cams.map((c, i) => `<div class="item" data-i="${i}"><span class="n">${i + 1}</span><span class="nm">${c.name}</span><small>${fmt(c.triangulated)}</small></div>`).join('');
$('cam-list').addEventListener('click', (e) => { const el = e.target.closest('.item'); if (el) select(Number(el.dataset.i)); });
if (!cams.some((c) => c.thumb)) $('kp-info').textContent = 'No photos were embedded, so keypoints are shown on a blank frame.';
if (hasDense) { $('l-sparse').checked = false; sparse.visible = false; }
if (hasSurface) {
  $('l-dense').checked = false; if (dense) dense.visible = false;
  if (meta.surface.ortho) $('c-surface').value = 'ortho'; else $('c-surface').querySelector('option[value=ortho]').remove();
  $('surface-sub').textContent = `${fmt(meshInfo.triangles)} triangles, ${meta.surface.cell.toFixed(2)} ${unit} cells`;
} else { $('l-surface').checked = false; $('l-surface').disabled = true; $('c-surface').disabled = true; $('surface-sub').textContent = 'needs a dense cloud'; }
if (window.innerWidth < 820) $('left').classList.add('collapsed');

camera.position.copy(centre).add(new THREE.Vector3(0.75, -1.05, 0.8).normalize().multiplyScalar(extent * 1.15));
controls.target.copy(centre);
controls.update();
setTheme('dark');
rebuildFrustums();
applyColours();
resize();
window.addEventListener('resize', resize);
setTimeout(() => hint(null), 9000);
$('loading').style.opacity = 0; setTimeout(() => ($('loading').style.display = 'none'), 450);

function frame(now) {
  const dt = lastNow ? Math.min(0.1, (now - lastNow) / 1000) : 0; lastNow = now;
  stepTween(now);
  walkStep(now, dt);
  const moved = walk.on ? false : controls.update();
  if (redraw || moved || tween) { renderer.render(scene, camera); redraw = false; }
  placeMeasureLabel();
  if (mmDirty) drawMinimap();
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
// Handles for automated checks
window.__viewer = { walk, setObserver, exitWalk, armWalk, groundAt, rayHit, glideTo, mesh: () => ({ ...meshInfo, visible: !!mesh && mesh.visible }), select, view, setMeasure, cams: () => cams, scene, camera, renderer, setTheme, showPoint, state: () => ({ selected, measuring, measurePts: measurePts.length }) };
