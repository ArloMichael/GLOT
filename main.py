#!/usr/bin/env python3
"""
Headless live ROI tracking using Picamera2 + MJPEG web UI.

Changes from the original OpenCV webcam/GUI version:
- Uses Picamera2 instead of cv2.VideoCapture
- Runs headless
- Streams the annotated display over MJPEG
- Provides a browser UI for:
    - live stream
    - ROI selection by click-drag
    - invert toggle
    - pause toggle
    - ROI reset
    - quit

Install:
    sudo apt install -y python3-picamera2
    pip install numpy opencv-python scipy flask pyfftw

Run:
    python3 tracker_picamera2_mjpeg.py --width 1280 --height 720 --host 0.0.0.0 --port 8000

Open:
    http://<raspberry-pi-ip>:8000
"""

from __future__ import annotations

import argparse
import math
import os
import signal
import threading
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import scipy.fft
from flask import Flask, Response, jsonify, render_template_string, request
from picamera2 import Picamera2


@dataclass
class PhaseCorrelationResult:
    dx: float
    dy: float
    peak_value: float
    psr: float
    corr_surface: np.ndarray


@dataclass
class RectF:
    x: float
    y: float
    w: float
    h: float

    def moved(self, dx: float, dy: float) -> "RectF":
        return RectF(self.x + dx, self.y + dy, self.w, self.h)

    def expanded(self, margin: float) -> "RectF":
        return RectF(self.x - margin, self.y - margin, self.w + 2 * margin, self.h + 2 * margin)

    def clamped(self, frame_w: int, frame_h: int) -> "RectF":
        w = min(self.w, frame_w)
        h = min(self.h, frame_h)
        x = min(max(self.x, 0.0), max(0.0, frame_w - w))
        y = min(max(self.y, 0.0), max(0.0, frame_h - h))
        return RectF(x, y, w, h)

    def as_int_xyxy(self) -> Tuple[int, int, int, int]:
        x1 = int(round(self.x))
        y1 = int(round(self.y))
        x2 = int(round(self.x + self.w))
        y2 = int(round(self.y + self.h))
        return x1, y1, x2, y2


_hann_cache: Dict[Tuple[int, int], np.ndarray] = {}


def json_safe_number(x):
    try:
        x = float(x)
    except Exception:
        return None
    return x if math.isfinite(x) else None


def configure_fft_backend() -> tuple[str, int | None]:
    workers = max(1, (os.cpu_count() or 1) - 1)
    try:
        import pyfftw
        import pyfftw.interfaces.cache
        import pyfftw.interfaces.scipy_fft

        pyfftw.interfaces.cache.enable()
        pyfftw.interfaces.cache.set_keepalive_time(10.0)
        pyfftw.config.NUM_THREADS = workers
        scipy.fft.set_global_backend(pyfftw.interfaces.scipy_fft, coerce=True)
        return "pyfftw", workers
    except Exception:
        return "scipy", workers


def hann_window_2d(shape: Tuple[int, int]) -> np.ndarray:
    cached = _hann_cache.get(shape)
    if cached is not None:
        return cached
    h, w = shape
    wy = np.hanning(h)
    wx = np.hanning(w)
    window = np.outer(wy, wx)
    _hann_cache[shape] = window
    return window


def bandpass_image(img: np.ndarray, low_sigma: float, high_sigma: float) -> np.ndarray:
    if low_sigma <= 0 and high_sigma <= 0:
        return img.copy()

    base = img.astype(np.float64, copy=False)
    low = cv2.GaussianBlur(base, (0, 0), low_sigma) if low_sigma > 0 else base
    high = cv2.GaussianBlur(base, (0, 0), high_sigma) if high_sigma > 0 else np.zeros_like(base)
    return low - high


def gradient_magnitude(img: np.ndarray, blur_sigma: float = 0.0) -> np.ndarray:
    work = img.astype(np.float64, copy=False)
    if blur_sigma > 0:
        work = cv2.GaussianBlur(work, (0, 0), blur_sigma)
    gx = cv2.Sobel(work, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(work, cv2.CV_64F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def feature_preprocess(
    img: np.ndarray,
    use_gradient: bool = False,
    gradient_blur_sigma: float = 0.0,
    bandpass_low_sigma: float = 0.0,
    bandpass_high_sigma: float = 0.0,
) -> np.ndarray:
    out = img.astype(np.float64, copy=False)

    if bandpass_low_sigma > 0 or bandpass_high_sigma > 0:
        out = bandpass_image(out, bandpass_low_sigma, bandpass_high_sigma)

    if use_gradient:
        out = gradient_magnitude(out, blur_sigma=gradient_blur_sigma)

    return out


def preprocess_for_phase_corr(img: np.ndarray, blur_sigma: float = 0.0) -> np.ndarray:
    out = img.astype(np.float64, copy=True)
    if blur_sigma > 0:
        out = cv2.GaussianBlur(out, (0, 0), blur_sigma)
    out -= np.mean(out)
    out *= hann_window_2d(out.shape)
    return out


def unwrap_peak_index(peak_y: int, peak_x: int, shape: Tuple[int, int]) -> Tuple[int, int]:
    h, w = shape
    if peak_x > w // 2:
        peak_x -= w
    if peak_y > h // 2:
        peak_y -= h
    return peak_y, peak_x


def quadratic_subpixel_1d(v_minus: float, v0: float, v_plus: float) -> float:
    denom = (v_minus - 2.0 * v0 + v_plus)
    if abs(denom) < 1e-12:
        return 0.0
    return 0.5 * (v_minus - v_plus) / denom


def refine_subpixel(corr: np.ndarray, peak_y: int, peak_x: int) -> Tuple[float, float]:
    h, w = corr.shape
    xm = (peak_x - 1) % w
    xp = (peak_x + 1) % w
    ym = (peak_y - 1) % h
    yp = (peak_y + 1) % h

    c = corr[peak_y, peak_x]
    dx_sub = quadratic_subpixel_1d(corr[peak_y, xm], c, corr[peak_y, xp])
    dy_sub = quadratic_subpixel_1d(corr[ym, peak_x], c, corr[yp, peak_x])
    return dy_sub, dx_sub


def compute_psr(corr: np.ndarray, peak_y: int, peak_x: int, guard_radius: int = 5) -> float:
    h, w = corr.shape
    yy, xx = np.ogrid[:h, :w]

    dy = np.minimum(np.abs(yy - peak_y), h - np.abs(yy - peak_y))
    dx = np.minimum(np.abs(xx - peak_x), w - np.abs(xx - peak_x))
    guard = (dy <= guard_radius) & (dx <= guard_radius)

    sidelobes = corr[~guard]
    if sidelobes.size == 0:
        return float("nan")

    mu = sidelobes.mean()
    sigma = sidelobes.std()
    if sigma < 1e-12:
        return float("inf")

    peak = corr[peak_y, peak_x]
    return float((peak - mu) / sigma)


def phase_correlation(
    img1_gray: np.ndarray,
    img2_gray: np.ndarray,
    eps: float = 1e-9,
    gamma: float = 1.0,
    blur_sigma: float = 0.0,
    subpixel: bool = True,
    fft_workers: int | None = None,
) -> PhaseCorrelationResult:
    if img1_gray.shape != img2_gray.shape:
        h = min(img1_gray.shape[0], img2_gray.shape[0])
        w = min(img1_gray.shape[1], img2_gray.shape[1])
        img1_gray = img1_gray[:h, :w]
        img2_gray = img2_gray[:h, :w]

    a = preprocess_for_phase_corr(img1_gray, blur_sigma=blur_sigma)
    b = preprocess_for_phase_corr(img2_gray, blur_sigma=blur_sigma)

    g = float(np.clip(gamma, 0.2, 1.0))

    F1 = scipy.fft.fft2(a, workers=fft_workers)
    F2 = scipy.fft.fft2(b, workers=fft_workers)
    C = F1 * np.conj(F2)
    R = C / ((np.abs(C) + eps) ** g)
    corr = np.abs(scipy.fft.ifft2(R, workers=fft_workers))

    peak_y, peak_x = np.unravel_index(np.argmax(corr), corr.shape)
    peak_value = float(corr[peak_y, peak_x])
    int_y, int_x = unwrap_peak_index(peak_y, peak_x, corr.shape)
    dx = float(int_x)
    dy = float(int_y)

    if subpixel:
        dy_sub, dx_sub = refine_subpixel(corr, peak_y, peak_x)
        dx += dx_sub
        dy += dy_sub

    psr = compute_psr(corr, peak_y, peak_x)
    return PhaseCorrelationResult(dx=dx, dy=dy, peak_value=peak_value, psr=psr, corr_surface=corr)


def crop_rect(img: np.ndarray, rect: RectF) -> np.ndarray:
    x1, y1, x2, y2 = rect.as_int_xyxy()
    return img[y1:y2, x1:x2]


def rect_is_valid(rect: RectF, min_size: int = 16) -> bool:
    return rect.w >= min_size and rect.h >= min_size


def draw_rect(img: np.ndarray, rect: RectF, color: Tuple[int, int, int], thickness: int = 2) -> None:
    x1, y1, x2, y2 = rect.as_int_xyxy()
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)


def bin_image_gray(img: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return img

    h, w = img.shape
    hb = h // factor
    wb = w // factor
    if hb < 1 or wb < 1:
        return img

    cropped = img[: hb * factor, : wb * factor]
    return cropped.reshape(hb, factor, wb, factor).mean(axis=(1, 3))


def reduce_tracking_resolution_gray(
    img: np.ndarray,
    bin_factor: int,
    track_scale: float,
    min_dim: int = 32,
) -> tuple[np.ndarray, float, str]:
    if bin_factor > 1:
        reduced = bin_image_gray(img, bin_factor)
        if reduced.shape[0] >= min_dim and reduced.shape[1] >= min_dim:
            return reduced, 1.0 / float(bin_factor), f"bin{bin_factor}"

    scale = float(np.clip(track_scale, 0.1, 1.0))
    scaled_h = max(1, int(round(img.shape[0] * scale)))
    scaled_w = max(1, int(round(img.shape[1] * scale)))

    if scale < 1.0 and scaled_h >= min_dim and scaled_w >= min_dim:
        reduced = cv2.resize(img, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA)
        return reduced, scale, "scale"

    return img, 1.0, "full"


def estimate_translation_only_gray(
    prev_crop_gray: np.ndarray,
    curr_crop_gray: np.ndarray,
    gamma: float,
    blur_sigma: float,
    use_gradient: bool,
    gradient_blur_sigma: float,
    bandpass_low_sigma: float,
    bandpass_high_sigma: float,
    subpixel: bool,
    fft_workers: int | None,
    invert: bool,
    track_scale: float = 1.0,
    bin_factor: int = 1,
) -> tuple[PhaseCorrelationResult, str, float]:
    prev_gray_reduced, effective_scale, reduce_mode = reduce_tracking_resolution_gray(
        prev_crop_gray, bin_factor=bin_factor, track_scale=track_scale
    )
    curr_gray_reduced, _, _ = reduce_tracking_resolution_gray(
        curr_crop_gray, bin_factor=bin_factor, track_scale=track_scale
    )

    prev_feat = feature_preprocess(
        prev_gray_reduced,
        use_gradient=use_gradient,
        gradient_blur_sigma=gradient_blur_sigma,
        bandpass_low_sigma=bandpass_low_sigma,
        bandpass_high_sigma=bandpass_high_sigma,
    )
    curr_feat = feature_preprocess(
        curr_gray_reduced,
        use_gradient=use_gradient,
        gradient_blur_sigma=gradient_blur_sigma,
        bandpass_low_sigma=bandpass_low_sigma,
        bandpass_high_sigma=bandpass_high_sigma,
    )

    if invert:
        pc = phase_correlation(
            curr_feat,
            prev_feat,
            gamma=gamma,
            blur_sigma=blur_sigma,
            subpixel=subpixel,
            fft_workers=fft_workers,
        )
    else:
        pc = phase_correlation(
            prev_feat,
            curr_feat,
            gamma=gamma,
            blur_sigma=blur_sigma,
            subpixel=subpixel,
            fft_workers=fft_workers,
        )

    if effective_scale != 1.0:
        inv_scale = 1.0 / effective_scale
        pc = PhaseCorrelationResult(
            dx=pc.dx * inv_scale,
            dy=pc.dy * inv_scale,
            peak_value=pc.peak_value,
            psr=pc.psr,
            corr_surface=pc.corr_surface,
        )

    return pc, reduce_mode, effective_scale


def result_to_forward_motion(pc: PhaseCorrelationResult, invert: bool) -> Tuple[float, float]:
    if invert:
        return pc.dx, pc.dy
    return -pc.dx, -pc.dy


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Headless ROI tracking using Picamera2 and MJPEG streaming."
    )

    p.add_argument("--width", type=int, default=1280, help="Capture width")
    p.add_argument("--height", type=int, default=720, help="Capture height")
    p.add_argument("--fps", type=int, default=30, help="Requested camera frame rate")
    p.add_argument("--expand", type=float, default=200.0, help="Expansion in pixels on each side")
    p.add_argument("--invert", action="store_true", help="Start in invert mode")

    p.add_argument("--blur", type=float, default=0.0, help="Gaussian blur sigma before phase correlation")
    p.add_argument("--gamma", type=float, default=1.0, help="Partial whitening exponent")
    p.add_argument("--use-gradient", action="store_true", help="Use gradient magnitude before registration")
    p.add_argument("--gradient-blur", type=float, default=0.0, help="Blur sigma before gradient magnitude")
    p.add_argument("--bandpass-low", type=float, default=0.0, help="Low-pass sigma for band-pass front end")
    p.add_argument("--bandpass-high", type=float, default=0.0, help="High-pass via subtraction sigma for band-pass front end")

    p.add_argument(
        "--track-scale",
        type=float,
        default=1.0,
        help="Scale factor for tracking crops when --bin=1 (0 < s <= 1). Smaller = faster.",
    )
    p.add_argument(
        "--bin",
        type=int,
        choices=[1, 2, 3],
        default=1,
        help="Software block binning factor for tracking crops.",
    )

    p.add_argument("--no-subpixel", action="store_true", help="Disable subpixel refinement")
    p.add_argument("--min-psr", type=float, default=-float("inf"), help="Only update bbox if PSR >= this")
    p.add_argument("--display-scale", type=float, default=1.0, help="Scale output stream")
    p.add_argument("--jpeg-quality", type=int, default=80, help="MJPEG JPEG quality")
    p.add_argument("--host", type=str, default="0.0.0.0", help="HTTP bind host")
    p.add_argument("--port", type=int, default=8000, help="HTTP bind port")
    p.add_argument("--roi-debug", action="store_true", help="Print ROI request/mapping debug logs")
    return p.parse_args()


class AppState:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.lock = threading.Lock()

        self.running = True
        self.roi_selected = False
        self.bbox: Optional[RectF] = None
        self.expanded: Optional[RectF] = None

        self.invert = args.invert
        self.paused = False

        self.prev_frame_bgr: Optional[np.ndarray] = None
        self.prev_frame_gray: Optional[np.ndarray] = None
        self.curr_frame_bgr: Optional[np.ndarray] = None
        self.curr_frame_gray: Optional[np.ndarray] = None

        self.last_dx = 0.0
        self.last_dy = 0.0
        self.last_psr = None
        self.last_peak = None
        self.last_processing_ms = 0.0
        self.last_fps = 0.0
        self.last_reduce_mode = "full"
        self.last_effective_scale = 1.0

        self.latest_jpeg: Optional[bytes] = None
        self.latest_jpeg_cond = threading.Condition()

        self.frame_w = 0
        self.frame_h = 0

        self.display_w = 0
        self.display_h = 0

        self.fft_backend, self.fft_workers = configure_fft_backend()

    def set_roi(self, rect: RectF) -> None:
        with self.lock:
            rect = rect.clamped(self.frame_w, self.frame_h)
            if not rect_is_valid(rect):
                raise ValueError("ROI too small.")
            self.bbox = rect
            self.expanded = rect.expanded(self.args.expand).clamped(self.frame_w, self.frame_h)
            self.roi_selected = True
            if self.curr_frame_bgr is not None and self.curr_frame_gray is not None:
                self.prev_frame_bgr = self.curr_frame_bgr.copy()
                self.prev_frame_gray = self.curr_frame_gray.copy()

    def clear_roi(self) -> None:
        with self.lock:
            self.roi_selected = False
            self.bbox = None
            self.expanded = None

    def toggle_invert(self) -> bool:
        with self.lock:
            self.invert = not self.invert
            return self.invert

    def toggle_pause(self) -> bool:
        with self.lock:
            self.paused = not self.paused
            return self.paused

    def stop(self) -> None:
        with self.lock:
            self.running = False


HTML_PAGE = """
<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Headless ROI Tracker</title>
<style>
body { font-family: sans-serif; margin: 16px; background: #111; color: #eee; }
.row { display: flex; gap: 16px; align-items: flex-start; flex-wrap: wrap; }
.panel { background: #1b1b1b; padding: 12px; border-radius: 8px; }
button { margin: 4px; padding: 8px 12px; cursor: pointer; }
#viewerWrap { position: relative; display: inline-block; overflow: hidden; }
#stream { display: block; max-width: 100%; height: auto; border: 1px solid #444; }
#overlay { position: absolute; left: 0; top: 0; z-index: 10; cursor: crosshair; }
pre { white-space: pre-wrap; }
</style>
</head>
<body>
<h2>Headless ROI Tracker</h2>
<div class="row">
  <div class="panel">
    <div id="viewerWrap">
      <img id="stream" src="/stream.mjpg" alt="stream">
      <canvas id="overlay"></canvas>
    </div>
    <div>
      <button onclick="togglePause()">Pause / Resume (p)</button>
      <button onclick="toggleInvert()">Invert (i)</button>
      <button onclick="resetROI()">Reset ROI (r)</button>
      <button onclick="quitApp()">Quit (q)</button>
    </div>
  </div>
  <div class="panel">
    <div><b>Instructions</b></div>
    <div>Drag on the image to set ROI.</div>
    <div>Keyboard: i, p, r, q</div>
    <pre id="status">loading...</pre>
  </div>
</div>

<script>
const img = document.getElementById("stream");
const canvas = document.getElementById("overlay");
const wrap = document.getElementById("viewerWrap");
const ctx = canvas.getContext("2d");
const statusEl = document.getElementById("status");

let dragging = false;
let sx = 0, sy = 0, ex = 0, ey = 0;

function syncCanvas() {
  const rect = img.getBoundingClientRect();
  if (rect.width < 2 || rect.height < 2) return;

  canvas.width = Math.round(rect.width);
  canvas.height = Math.round(rect.height);
  canvas.style.width = rect.width + "px";
  canvas.style.height = rect.height + "px";
  canvas.style.left = "0px";
  canvas.style.top = "0px";

  wrap.style.width = rect.width + "px";
  wrap.style.height = rect.height + "px";
}

function getPos(ev) {
  const r = canvas.getBoundingClientRect();
  return {
    x: Math.max(0, Math.min(r.width, ev.clientX - r.left)),
    y: Math.max(0, Math.min(r.height, ev.clientY - r.top)),
  };
}

function redrawOverlay() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!dragging) return;

  const x = Math.min(sx, ex);
  const y = Math.min(sy, ey);
  const w = Math.abs(ex - sx);
  const h = Math.abs(ey - sy);

  ctx.strokeStyle = "#00ff00";
  ctx.lineWidth = 2;
  ctx.strokeRect(x, y, w, h);
}

canvas.addEventListener("mousedown", ev => {
  syncCanvas();
  const p = getPos(ev);
  dragging = true;
  sx = ex = p.x;
  sy = ey = p.y;
  redrawOverlay();
});

window.addEventListener("mousemove", ev => {
  if (!dragging) return;
  const p = getPos(ev);
  ex = p.x;
  ey = p.y;
  redrawOverlay();
});

window.addEventListener("mouseup", async ev => {
  if (!dragging) return;

  const p = getPos(ev);
  ex = p.x;
  ey = p.y;
  dragging = false;
  redrawOverlay();

  const x = Math.min(sx, ex);
  const y = Math.min(sy, ey);
  const w = Math.abs(ex - sx);
  const h = Math.abs(ey - sy);

  if (w < 5 || h < 5) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    return;
  }

  const payload = {
    x: x / canvas.width,
    y: y / canvas.height,
    w: w / canvas.width,
    h: h / canvas.height
  };

  try {
    const resp = await fetch("/api/roi", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload)
    });
    const text = await resp.text();
    let data;
    try {
      data = JSON.parse(text);
    } catch {
      alert("Bad ROI response:\\n\\n" + text);
      return;
    }
    if (!data.ok) {
      alert(data.error || "ROI set failed");
      return;
    }
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  } catch (e) {
    alert("ROI request failed: " + e);
  }
});

async function togglePause() {
  await fetch("/api/toggle_pause", {method: "POST"});
}
async function toggleInvert() {
  await fetch("/api/toggle_invert", {method: "POST"});
}
async function resetROI() {
  await fetch("/api/reset_roi", {method: "POST"});
}
async function quitApp() {
  await fetch("/api/quit", {method: "POST"});
}

document.addEventListener("keydown", async ev => {
  if (ev.key === "p") await togglePause();
  else if (ev.key === "i") await toggleInvert();
  else if (ev.key === "r") await resetROI();
  else if (ev.key === "q") await quitApp();
});

async function pollStatus() {
  try {
    const resp = await fetch("/api/status");
    const text = await resp.text();
    let data;
    try {
      data = JSON.parse(text);
    } catch (e) {
      statusEl.textContent = "invalid JSON from /api/status:\\n\\n" + text;
      return;
    }
    statusEl.textContent = JSON.stringify(data, null, 2);
  } catch (e) {
    statusEl.textContent = "status fetch failed: " + e;
  }
}

setInterval(syncCanvas, 250);
window.addEventListener("resize", syncCanvas);
setInterval(pollStatus, 500);
setTimeout(syncCanvas, 250);
pollStatus();
</script>
</body>
</html>
"""


def create_app(state: AppState) -> Flask:
    app = Flask(__name__)

    @app.route("/")
    def index():
        return render_template_string(HTML_PAGE)

    @app.route("/stream.mjpg")
    def stream():
        def gen():
            while True:
                with state.latest_jpeg_cond:
                    state.latest_jpeg_cond.wait_for(
                        lambda: state.latest_jpeg is not None or not state.running,
                        timeout=1.0,
                    )
                    if not state.running:
                        break
                    frame = state.latest_jpeg
                if frame is None:
                    continue
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
                )

        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.route("/api/status")
    def status():
        with state.lock:
            bbox = None if state.bbox is None else {
                "x": json_safe_number(state.bbox.x),
                "y": json_safe_number(state.bbox.y),
                "w": json_safe_number(state.bbox.w),
                "h": json_safe_number(state.bbox.h),
            }
            expanded = None if state.expanded is None else {
                "x": json_safe_number(state.expanded.x),
                "y": json_safe_number(state.expanded.y),
                "w": json_safe_number(state.expanded.w),
                "h": json_safe_number(state.expanded.h),
            }
            return jsonify({
                "running": bool(state.running),
                "paused": bool(state.paused),
                "invert": bool(state.invert),
                "roi_selected": bool(state.roi_selected),
                "bbox": bbox,
                "expanded": expanded,
                "frame_size": [int(state.frame_w), int(state.frame_h)],
                "display_size": [int(state.display_w), int(state.display_h)],
                "dx": json_safe_number(state.last_dx),
                "dy": json_safe_number(state.last_dy),
                "psr": json_safe_number(state.last_psr),
                "peak": json_safe_number(state.last_peak),
                "fps": json_safe_number(state.last_fps),
                "processing_ms": json_safe_number(state.last_processing_ms),
                "reduce_mode": str(state.last_reduce_mode),
                "effective_scale": json_safe_number(state.last_effective_scale),
                "fft_backend": str(state.fft_backend),
                "fft_workers": None if state.fft_workers is None else int(state.fft_workers),
            })

    @app.route("/api/roi", methods=["POST"])
    def api_roi():
        try:
            data = request.get_json(force=True)
            with state.lock:
                fw, fh = state.frame_w, state.frame_h

            if state.args.roi_debug:
                print(f"ROI request raw={data} frame=({fw},{fh})")

            if fw <= 0 or fh <= 0:
                return jsonify({"ok": False, "error": "No frame available yet."}), 400

            rect = RectF(
                x=float(data["x"]) * fw,
                y=float(data["y"]) * fh,
                w=float(data["w"]) * fw,
                h=float(data["h"]) * fh,
            )

            if state.args.roi_debug:
                print(f"ROI mapped={rect}")

            state.set_roi(rect)
            return jsonify({"ok": True})
        except Exception as e:
            print(f"ROI error: {e}")
            return jsonify({"ok": False, "error": str(e)}), 400

    @app.route("/api/toggle_pause", methods=["POST"])
    def api_toggle_pause():
        return jsonify({"ok": True, "paused": state.toggle_pause()})

    @app.route("/api/toggle_invert", methods=["POST"])
    def api_toggle_invert():
        return jsonify({"ok": True, "invert": state.toggle_invert()})

    @app.route("/api/reset_roi", methods=["POST"])
    def api_reset_roi():
        state.clear_roi()
        return jsonify({"ok": True})

    @app.route("/api/quit", methods=["POST"])
    def api_quit():
        state.stop()
        return jsonify({"ok": True})

    return app


def put_status_text(display: np.ndarray, lines: list[str]) -> None:
    y = 25
    for line in lines:
        cv2.putText(
            display,
            line,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        y += 25


def encode_jpeg(img_bgr: np.ndarray, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


def tracking_loop(state: AppState, picam2: Picamera2) -> None:
    args = state.args
    subpixel = not args.no_subpixel
    gamma = float(np.clip(args.gamma, 0.2, 1.0))
    track_scale = float(np.clip(args.track_scale, 0.1, 1.0))
    bin_factor = int(args.bin)

    print(f"FFT backend: {state.fft_backend}")
    print(f"FFT workers: {state.fft_workers}")
    print(f"Expand margin: {args.expand}")
    print(f"Invert: {state.invert}")
    print(f"Track scale: {track_scale}")
    print(f"Bin factor: {bin_factor}")
    print(f"Open browser at: http://{args.host}:{args.port}")

    while True:
        with state.lock:
            if not state.running:
                break
            paused = state.paused
            roi_selected = state.roi_selected
            bbox = state.bbox
            invert = state.invert

        loop_t0 = time.perf_counter()

        try:
            frame_rgb = picam2.capture_array("main")
        except Exception as e:
            print(f"Camera read failed: {e}")
            break

        if frame_rgb.ndim == 3 and frame_rgb.shape[2] == 4:
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGBA2BGR)
        else:
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        frame_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
        frame_h, frame_w = frame_bgr.shape[:2]

        with state.lock:
            state.frame_w = frame_w
            state.frame_h = frame_h

            if state.curr_frame_bgr is None:
                state.curr_frame_bgr = frame_bgr.copy()
                state.curr_frame_gray = frame_gray.copy()
                state.prev_frame_bgr = frame_bgr.copy()
                state.prev_frame_gray = frame_gray.copy()

        if not paused and roi_selected and bbox is not None:
            with state.lock:
                prev_frame_gray = state.prev_frame_gray
                curr_frame_bgr = frame_bgr
                curr_frame_gray = frame_gray

                bbox = bbox.clamped(frame_w, frame_h)
                expanded = bbox.expanded(args.expand).clamped(frame_w, frame_h)

            if rect_is_valid(expanded):
                prev_crop_gray = crop_rect(prev_frame_gray, expanded)
                curr_crop_gray = crop_rect(curr_frame_gray, expanded)

                if prev_crop_gray.size > 0 and curr_crop_gray.size > 0:
                    try:
                        pc, reduce_mode, effective_scale = estimate_translation_only_gray(
                            prev_crop_gray=prev_crop_gray,
                            curr_crop_gray=curr_crop_gray,
                            gamma=gamma,
                            blur_sigma=args.blur,
                            use_gradient=args.use_gradient,
                            gradient_blur_sigma=args.gradient_blur,
                            bandpass_low_sigma=args.bandpass_low,
                            bandpass_high_sigma=args.bandpass_high,
                            subpixel=subpixel,
                            fft_workers=state.fft_workers,
                            invert=invert,
                            track_scale=track_scale,
                            bin_factor=bin_factor,
                        )

                        motion_dx, motion_dy = result_to_forward_motion(pc, invert)

                        with state.lock:
                            state.last_dx = motion_dx
                            state.last_dy = motion_dy
                            state.last_psr = pc.psr
                            state.last_peak = pc.peak_value
                            state.last_reduce_mode = reduce_mode
                            state.last_effective_scale = effective_scale

                            if np.isfinite(pc.psr) and pc.psr >= args.min_psr:
                                state.bbox = state.bbox.moved(motion_dx, motion_dy).clamped(frame_w, frame_h)
                            state.expanded = state.bbox.expanded(args.expand).clamped(frame_w, frame_h)

                            state.prev_frame_bgr = curr_frame_bgr.copy()
                            state.prev_frame_gray = curr_frame_gray.copy()
                            state.curr_frame_bgr = curr_frame_bgr.copy()
                            state.curr_frame_gray = curr_frame_gray.copy()
                    except Exception as e:
                        print(f"Estimation failed on frame pair: {e}")
                        with state.lock:
                            state.prev_frame_bgr = frame_bgr.copy()
                            state.prev_frame_gray = frame_gray.copy()
                            state.curr_frame_bgr = frame_bgr.copy()
                            state.curr_frame_gray = frame_gray.copy()
            else:
                with state.lock:
                    state.prev_frame_bgr = frame_bgr.copy()
                    state.prev_frame_gray = frame_gray.copy()
                    state.curr_frame_bgr = frame_bgr.copy()
                    state.curr_frame_gray = frame_gray.copy()
        else:
            with state.lock:
                state.curr_frame_bgr = frame_bgr.copy()
                state.curr_frame_gray = frame_gray.copy()
                if not paused:
                    state.prev_frame_bgr = frame_bgr.copy()
                    state.prev_frame_gray = frame_gray.copy()
                bbox = state.bbox
                expanded = state.expanded

        processing_ms = (time.perf_counter() - loop_t0) * 1000.0
        fps = 1000.0 / processing_ms if processing_ms > 0 else 0.0

        with state.lock:
            state.last_processing_ms = processing_ms
            state.last_fps = fps
            display = state.curr_frame_bgr.copy()
            bbox = state.bbox
            expanded = state.expanded
            invert = state.invert
            paused = state.paused
            roi_selected = state.roi_selected

            last_dx = state.last_dx
            last_dy = state.last_dy
            last_psr = state.last_psr
            last_peak = state.last_peak
            last_reduce_mode = state.last_reduce_mode
            last_effective_scale = state.last_effective_scale

        if expanded is not None:
            draw_rect(display, expanded, (255, 0, 0), 1)
        if bbox is not None:
            draw_rect(display, bbox, (0, 255, 0), 2)

        status1 = f"invert={'ON' if invert else 'OFF'}  paused={'YES' if paused else 'NO'}  roi={'YES' if roi_selected else 'NO'}"
        status2 = (
            "bbox=(none)" if bbox is None
            else f"bbox=({bbox.x:.1f},{bbox.y:.1f},{bbox.w:.1f},{bbox.h:.1f})  expand={args.expand:.1f}"
        )
        status3 = (
            f"dx={last_dx:.2f} dy={last_dy:.2f} "
            f"psr={float('nan') if last_psr is None else last_psr:.2f} "
            f"peak={float('nan') if last_peak is None else last_peak:.3f}"
        )
        status4 = (
            f"gamma={gamma:.2f} blur={args.blur:.2f} grad={args.use_gradient} "
            f"gblur={args.gradient_blur:.2f}"
        )
        status5 = (
            f"fps={fps:.2f} processing={processing_ms:.2f} ms "
            f"reduce={last_reduce_mode} eff_scale={last_effective_scale:.3f}"
        )

        put_status_text(display, [status1, status2, status3, status4, status5])

        if args.display_scale != 1.0:
            display = cv2.resize(
                display,
                None,
                fx=args.display_scale,
                fy=args.display_scale,
                interpolation=cv2.INTER_LINEAR,
            )

        display_h, display_w = display.shape[:2]
        with state.lock:
            state.display_w = display_w
            state.display_h = display_h

        try:
            jpeg = encode_jpeg(display, args.jpeg_quality)
            with state.latest_jpeg_cond:
                state.latest_jpeg = jpeg
                state.latest_jpeg_cond.notify_all()
        except Exception as e:
            print(f"JPEG encode failed: {e}")

    state.stop()
    with state.latest_jpeg_cond:
        state.latest_jpeg_cond.notify_all()


def main() -> None:
    args = parse_args()
    state = AppState(args)

    picam2 = Picamera2()
    config = picam2.create_video_configuration(
        main={"size": (args.width, args.height), "format": "RGB888"},
        controls={"FrameRate": float(args.fps)},
    )
    picam2.configure(config)
    picam2.start()

    time.sleep(0.5)

    app = create_app(state)

    def handle_signal(signum, frame):
        state.stop()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    worker = threading.Thread(target=tracking_loop, args=(state, picam2), daemon=True)
    worker.start()

    try:
        app.run(host=args.host, port=args.port, threaded=True, debug=False, use_reloader=False)
    finally:
        state.stop()
        worker.join(timeout=2.0)
        try:
            picam2.stop()
        except Exception:
            pass


if __name__ == "__main__":
    main()