"""
face_rppg_pos_gpu_v2.py
Jetson 기반 비접촉 실시간 심박 모니터링 - 안정성/신호품질 개선 버전

핵심 개선
- 불규칙한 프레임 타임스탬프를 균일한 시간축으로 보간
- POS 슬라이딩 윈도우를 벡터화하고 overlap-add 가중치 정규화
- GPU 호출/동기화 횟수 최소화: POS는 NumPy, FFT는 CuPy(가능 시)
- 얼굴 미검출/ROI 품질 저하 시 신호 수집 중단 및 오래된 BPM 폐기
- 피부 픽셀 비율, 신호 표준편차, 스펙트럼 피크 품질 검사
- FFT 피크의 포물선 보간으로 BPM 양자화 오차 완화
- 설정 검증, ROI 경계 검사, 카메라 종료/예외 처리 강화

주의: 연구/프로토타입용 rPPG 추정기이며 의료기기가 아닙니다.
"""

from __future__ import annotations

import collections
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Deque, Dict, Optional, Tuple

import cv2
import numpy as np
import yaml

try:
    import cupy as cp
    USE_GPU = True
except ImportError:
    cp = np  # type: ignore
    USE_GPU = False

LOGGER = logging.getLogger("rppg")


def load_config(path: str = "config.yaml") -> Dict[str, Any]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"설정 파일을 찾을 수 없습니다: {path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError("config.yaml 최상위 값은 YAML mapping이어야 합니다.")
    return cfg


def validate_config(cfg: Dict[str, Any]) -> None:
    required = ("camera", "rppg", "skin_mask", "ui")
    missing = [key for key in required if key not in cfg]
    if missing:
        raise ValueError(f"config.yaml 필수 섹션 누락: {', '.join(missing)}")

    r = cfg["rppg"]
    for key in ("buffer_size", "min_samples", "min_bpm", "max_bpm", "ema_alpha", "n_fft"):
        if key not in r:
            raise ValueError(f"rppg.{key} 설정이 필요합니다.")
    if int(r["buffer_size"]) < int(r["min_samples"]) or int(r["min_samples"]) < 16:
        raise ValueError("buffer_size는 min_samples 이상, min_samples는 16 이상이어야 합니다.")
    if float(r["min_bpm"]) <= 0 or float(r["max_bpm"]) <= float(r["min_bpm"]):
        raise ValueError("BPM 범위 설정이 올바르지 않습니다.")
    if not 0.0 < float(r["ema_alpha"]) <= 1.0:
        raise ValueError("ema_alpha는 0 초과 1 이하이어야 합니다.")


class FaceBoxKalmanTracker:
    """상태 [x,y,w,h,vx,vy,vw,vh]를 사용하는 얼굴 박스 추적기."""

    def __init__(self, max_prediction_frames: int = 5) -> None:
        self.kf = cv2.KalmanFilter(8, 4)
        self.kf.transitionMatrix = np.eye(8, dtype=np.float32)
        for i in range(4):
            self.kf.transitionMatrix[i, i + 4] = 1.0
        self.kf.measurementMatrix = np.zeros((4, 8), dtype=np.float32)
        self.kf.measurementMatrix[:, :4] = np.eye(4, dtype=np.float32)
        self.kf.processNoiseCov = np.eye(8, dtype=np.float32) * 1e-2
        self.kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * 2e-1
        self.kf.errorCovPost = np.eye(8, dtype=np.float32)
        self.initialized = False
        self.missed = 0
        self.max_prediction_frames = max_prediction_frames

    def reset(self) -> None:
        self.initialized = False
        self.missed = 0
        self.kf.statePost = np.zeros((8, 1), dtype=np.float32)
        self.kf.statePre = np.zeros((8, 1), dtype=np.float32)

    def update(self, box: Optional[Tuple[int, int, int, int]]) -> Optional[Tuple[int, int, int, int]]:
        if box is not None:
            x, y, w, h = box
            if w <= 0 or h <= 0:
                box = None
            else:
                measurement = np.array([[x], [y], [w], [h]], dtype=np.float32)
                if not self.initialized:
                    self.kf.statePost = np.zeros((8, 1), dtype=np.float32)
                    self.kf.statePost[:4] = measurement
                    self.initialized = True
                    self.missed = 0
                    return box
                self.kf.predict()
                result = self.kf.correct(measurement)
                self.missed = 0
                return self._to_box(result)

        if self.initialized:
            self.missed += 1
            if self.missed > self.max_prediction_frames:
                self.reset()
                return None
            return self._to_box(self.kf.predict())
        return None

    @staticmethod
    def _to_box(state: np.ndarray) -> Tuple[int, int, int, int]:
        x, y, w, h = state[:4, 0]
        return (max(0, int(x)), max(0, int(y)), max(1, int(w)), max(1, int(h)))


@dataclass
class Estimate:
    bpm: Optional[int]
    quality: float
    sample_rate: float
    reason: str = ""


class POSHeartRateEstimator:
    """POS rPPG + 균일 시간축 재표본화 + 스펙트럼 품질 평가."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.buffer_size = int(cfg["buffer_size"])
        self.min_samples = int(cfg["min_samples"])
        self.min_bpm = float(cfg["min_bpm"])
        self.max_bpm = float(cfg["max_bpm"])
        self.ema_alpha = float(cfg["ema_alpha"])
        self.n_fft = int(cfg["n_fft"])
        self.pos_window_sec = float(cfg.get("pos_window_sec", 1.6))
        self.target_fs = float(cfg.get("target_fs", 30.0))
        self.min_skin_ratio = float(cfg.get("min_skin_ratio", 0.08))
        self.min_signal_std = float(cfg.get("min_signal_std", 1e-4))
        self.min_quality = float(cfg.get("min_quality", 1.5))
        self.max_sample_gap = float(cfg.get("max_sample_gap", 0.25))

        self.rgb_buffer: Deque[Tuple[float, float, float]] = collections.deque(maxlen=self.buffer_size)
        self.time_buffer: Deque[float] = collections.deque(maxlen=self.buffer_size)
        self.smoothed_bpm: Optional[float] = None
        self.last_estimate = Estimate(None, 0.0, 0.0, "데이터 수집 중")

    def reset(self) -> None:
        self.rgb_buffer.clear()
        self.time_buffer.clear()
        self.smoothed_bpm = None
        self.last_estimate = Estimate(None, 0.0, 0.0, "초기화됨")

    def add_sample(self, roi_bgr: np.ndarray, skin_mask: np.ndarray, timestamp: float) -> bool:
        if roi_bgr is None or skin_mask is None or roi_bgr.size == 0 or skin_mask.size == 0:
            return False
        if roi_bgr.shape[:2] != skin_mask.shape[:2] or roi_bgr.ndim != 3:
            return False

        valid = skin_mask > 0
        count = int(np.count_nonzero(valid))
        ratio = count / float(valid.size)
        if count < 100 or ratio < self.min_skin_ratio:
            return False

        # 작은 ROI의 단일 프레임 평균은 cv2.mean이 GPU 왕복보다 효율적이다.
        b, g, r, _ = cv2.mean(roi_bgr, mask=skin_mask)
        sample = (float(r), float(g), float(b))
        if not np.all(np.isfinite(sample)):
            return False

        # 동일/역행 타임스탬프는 제거하여 보간 단계의 오류를 방지한다.
        if self.time_buffer and timestamp <= self.time_buffer[-1]:
            return False
        self.rgb_buffer.append(sample)
        self.time_buffer.append(float(timestamp))
        return True

    def get_progress(self) -> int:
        return min(100, int(100 * len(self.rgb_buffer) / self.min_samples))

    def _uniform_resample(self) -> Tuple[np.ndarray, float]:
        times = np.asarray(self.time_buffer, dtype=np.float64)
        rgb = np.asarray(self.rgb_buffer, dtype=np.float64)
        gaps = np.diff(times)
        if gaps.size == 0 or np.any(gaps <= 0):
            raise ValueError("타임스탬프가 유효하지 않습니다.")
        if float(np.max(gaps)) > self.max_sample_gap:
            raise ValueError("프레임 누락이 커 신호를 신뢰하기 어렵습니다.")

        # 실제 평균 FPS 대신 설정된 목표 샘플레이트로 등간격 보간한다.
        fs = min(self.target_fs, 1.0 / float(np.median(gaps)))
        if fs < 8.0:
            raise ValueError("유효 샘플레이트가 너무 낮습니다.")
        uniform_t = np.arange(times[0], times[-1], 1.0 / fs)
        if uniform_t.size < self.min_samples:
            raise ValueError("균일 재표본화 후 샘플 수가 부족합니다.")
        uniform_rgb = np.column_stack(
            [np.interp(uniform_t, times, rgb[:, channel]) for channel in range(3)]
        )
        return uniform_rgb, fs

    def _pos_signal(self, rgb: np.ndarray, fs: float) -> np.ndarray:
        n = rgb.shape[0]
        win_len = max(16, int(round(fs * self.pos_window_sec)))
        if n < win_len:
            raise ValueError("POS 윈도우보다 데이터가 짧습니다.")

        windows = np.lib.stride_tricks.sliding_window_view(rgb, win_len, axis=0)
        # sliding_window_view 결과 shape: (num_windows, 3, win_len)
        windows = np.moveaxis(windows, -1, 1)  # (num_windows, win_len, 3)
        means = np.mean(windows, axis=1, keepdims=True)
        normalized = windows / np.maximum(means, 1e-6)
        r, g, b = normalized[:, :, 0], normalized[:, :, 1], normalized[:, :, 2]
        s1 = g - b
        s2 = g + b - 2.0 * r
        std1 = np.std(s1, axis=1)
        std2 = np.std(s2, axis=1)
        alpha = np.divide(std1, std2, out=np.zeros_like(std1), where=std2 > 1e-8)
        h = s1 + alpha[:, None] * s2
        h -= np.mean(h, axis=1, keepdims=True)

        # Hann 가중 overlap-add 후 가중치 합으로 나누어 경계 과대/과소 누적을 방지.
        weight = np.hanning(win_len)
        out = np.zeros(n, dtype=np.float64)
        weight_sum = np.zeros(n, dtype=np.float64)
        for i in range(h.shape[0]):
            out[i:i + win_len] += h[i] * weight
            weight_sum[i:i + win_len] += weight
        return np.divide(out, weight_sum, out=np.zeros_like(out), where=weight_sum > 1e-8)

    @staticmethod
    def _parabolic_peak(y: np.ndarray, index: int) -> float:
        if index <= 0 or index >= len(y) - 1:
            return float(index)
        left, center, right = np.log(np.maximum(y[index - 1:index + 2], 1e-12))
        denom = left - 2.0 * center + right
        if abs(denom) < 1e-12:
            return float(index)
        return float(index) + 0.5 * (left - right) / denom

    def estimate(self) -> Estimate:
        n = len(self.rgb_buffer)
        if n < self.min_samples:
            self.last_estimate = Estimate(None, 0.0, 0.0, "데이터 수집 중")
            return self.last_estimate
        try:
            rgb, fs = self._uniform_resample()
            bvp = self._pos_signal(rgb, fs)
        except ValueError as exc:
            self.last_estimate = Estimate(None, 0.0, 0.0, str(exc))
            return self.last_estimate

        # 선형 추세 제거 + 표준화
        x = np.arange(len(bvp), dtype=np.float64)
        slope, intercept = np.polyfit(x, bvp, 1)
        detrended = bvp - (slope * x + intercept)
        std = float(np.std(detrended))
        if not np.isfinite(std) or std < self.min_signal_std:
            self.last_estimate = Estimate(None, 0.0, fs, "맥파 신호 변동이 부족함")
            return self.last_estimate
        signal = detrended / std
        windowed = signal * np.hamming(len(signal))

        # GPU는 FFT처럼 배치가 명확한 연산에만 사용한다.
        if USE_GPU:
            try:
                spectrum = cp.abs(cp.fft.rfft(cp.asarray(windowed), n=self.n_fft))
                spectrum = cp.asnumpy(spectrum)
            except Exception as exc:
                LOGGER.warning("CuPy FFT 실패, NumPy로 전환: %s", exc)
                spectrum = np.abs(np.fft.rfft(windowed, n=self.n_fft))
        else:
            spectrum = np.abs(np.fft.rfft(windowed, n=self.n_fft))

        freqs = np.fft.rfftfreq(self.n_fft, d=1.0 / fs)
        bpm_axis = freqs * 60.0
        band = (bpm_axis >= self.min_bpm) & (bpm_axis <= self.max_bpm)
        indices = np.flatnonzero(band)
        if indices.size < 3:
            self.last_estimate = Estimate(None, 0.0, fs, "유효 주파수 대역 부족")
            return self.last_estimate

        band_power = spectrum[indices]
        peak_local = int(np.argmax(band_power))
        peak_index = int(indices[peak_local])
        peak_bin = self._parabolic_peak(spectrum, peak_index)
        raw_bpm = peak_bin * fs / self.n_fft * 60.0

        # 품질값: 주 피크와 대역 중앙값의 비율. 임상적 신뢰도 점수는 아님.
        baseline = float(np.median(band_power)) + 1e-12
        quality = float(band_power[peak_local] / baseline)
        if not np.isfinite(raw_bpm) or quality < self.min_quality:
            self.last_estimate = Estimate(None, quality, fs, "스펙트럼 피크 품질 부족")
            return self.last_estimate

        if self.smoothed_bpm is None:
            self.smoothed_bpm = raw_bpm
        else:
            # 큰 순간 점프는 바로 반영하지 않아 움직임 노이즈에 의한 튐을 완화.
            if abs(raw_bpm - self.smoothed_bpm) > float( self.max_bpm - self.min_bpm) * 0.25:
                self.last_estimate = Estimate(None, quality, fs, "심박 추정값 급변 - 재측정")
                return self.last_estimate
            self.smoothed_bpm = (
                self.ema_alpha * raw_bpm + (1.0 - self.ema_alpha) * self.smoothed_bpm
            )
        self.last_estimate = Estimate(int(round(self.smoothed_bpm)), quality, fs, "정상")
        return self.last_estimate


def apply_clahe_lab(image: np.ndarray, clahe: cv2.CLAHE) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    enhanced = cv2.merge((clahe.apply(l_channel), a_channel, b_channel))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


def extract_skin_mask(
    roi: np.ndarray, lower: np.ndarray, upper: np.ndarray, kernel: np.ndarray
) -> np.ndarray:
    ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, lower, upper)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)



def load_face_cascade():
    import os
    import cv2

    cascade_filename = "haarcascade_frontalface_default.xml"

    candidate_paths = [
        os.path.join(
            getattr(getattr(cv2, "data", None), "haarcascades", ""),
            cascade_filename
        ),
        "/usr/share/opencv4/haarcascades/" + cascade_filename,
        "/usr/share/opencv/haarcascades/" + cascade_filename,
        "/usr/local/share/opencv4/haarcascades/" + cascade_filename,
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "models",
            cascade_filename
        ),
    ]

    for path in candidate_paths:
        if path and os.path.isfile(path):
            cascade = cv2.CascadeClassifier(path)

            if not cascade.empty():
                print(f"[INFO] Haar Cascade loaded: {path}")
                return cascade

    raise FileNotFoundError(
        "Haar Cascade 파일을 찾을 수 없습니다. "
        "sudo apt install opencv-data 명령으로 설치하세요."
    )



def clamp_box(box: Tuple[int, int, int, int], width: int, height: int):
    x, y, w, h = box
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(width, x + w), min(height, y + h)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2 - x1, y2 - y1


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config("config.yaml")
    validate_config(cfg)
    cam_cfg, skin_cfg, ui_cfg = cfg["camera"], cfg["skin_mask"], cfg["ui"]

    face_cascade = load_face_cascade()
    tracker = FaceBoxKalmanTracker(max_prediction_frames=int(cam_cfg.get("max_prediction_frames", 5)))
    estimator = POSHeartRateEstimator(cfg["rppg"])

    clahe = cv2.createCLAHE(
        clipLimit=float(cam_cfg.get("clahe_clip_limit", 2.0)),
        tileGridSize=tuple(cam_cfg.get("clahe_grid_size", [8, 8])),
    )
    lower = np.asarray(skin_cfg["ycrcb_lower"], dtype=np.uint8)
    upper = np.asarray(skin_cfg["ycrcb_upper"], dtype=np.uint8)
    kernel_size = int(skin_cfg.get("morph_kernel_size", 5))
    if kernel_size < 1:
        raise ValueError("morph_kernel_size는 1 이상이어야 합니다.")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    pipeline = cam_cfg["gstreamer_pipeline"]
    cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("CSI 카메라를 열 수 없습니다. GStreamer pipeline을 확인하세요.")

    window_name = ui_cfg.get("window_name", "Jetson rPPG Monitor")
    green = tuple(int(v) for v in ui_cfg.get("neon_green", [50, 255, 50]))
    red = tuple(int(v) for v in ui_cfg.get("pure_red", [0, 0, 255]))
    missed_frames = 0
    previous_time = time.perf_counter()
    fps = 0.0
    last_valid_bpm: Optional[int] = None
    last_valid_time = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                LOGGER.warning("카메라 프레임 수신 실패")
                break
            now = time.perf_counter()
            frame = cv2.flip(frame, int(cam_cfg.get("flip_code", 0)))
            height, width = frame.shape[:2]
            proc_w = int(cam_cfg.get("proc_width", 640))
            proc_h = int(cam_cfg.get("proc_height", 360))
            small = cv2.resize(frame, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
            detection_img = apply_clahe_lab(small, clahe)
            gray = cv2.cvtColor(detection_img, cv2.COLOR_BGR2GRAY)

            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=float(cam_cfg.get("face_scale_factor", 1.15)),
                minNeighbors=int(cam_cfg.get("face_min_neighbors", 5)),
                minSize=tuple(cam_cfg.get("face_min_size", [80, 80])),
            )
            detected = None
            if len(faces):
                fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                detected = (
                    int(fx * width / proc_w), int(fy * height / proc_h),
                    int(fw * width / proc_w), int(fh * height / proc_h),
                )

            tracked = tracker.update(detected)
            display = frame.copy()
            bpm_value = None

            # 실제 얼굴 검출이 없는 예측 프레임에서는 rPPG 샘플을 추가하지 않는다.
            if detected is None:
                missed_frames += 1
                if missed_frames > int(cam_cfg.get("signal_reset_after_misses", 10)):
                    estimator.reset()
                    last_valid_bpm = None
            else:
                missed_frames = 0

            if tracked is not None:
                clipped = clamp_box(tracked, width, height)
                if clipped is not None:
                    bx, by, bw, bh = clipped
                    rx1, rx2 = max(0, bx + int(bw * 0.20)), min(width, bx + int(bw * 0.80))
                    ry1, ry2 = max(0, by + int(bh * 0.15)), min(height, by + int(bh * 0.85))
                    roi = frame[ry1:ry2, rx1:rx2]
                    if detected is not None and roi.size:
                        mask = extract_skin_mask(roi, lower, upper, kernel)
                        estimate_added = estimator.add_sample(roi, mask, now)
                        if estimate_added:
                            result = estimator.estimate()
                            bpm_value = result.bpm
                            if bpm_value is not None:
                                last_valid_bpm = bpm_value
                                last_valid_time = now
                        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        cv2.drawContours(display[ry1:ry2, rx1:rx2], contours, -1, (255, 200, 0), 1)
                    cv2.rectangle(display, (bx, by), (bx + bw, by + bh), green, 2)

            # 품질 저하 시 과거 BPM을 계속 실시간 값처럼 보여주지 않는다.
            stale_sec = float(cfg["rppg"].get("display_stale_sec", 1.5))
            if last_valid_bpm is not None and now - last_valid_time <= stale_sec:
                shown = f"{last_valid_bpm} BPM"
                color = red
            else:
                shown = f"MEASURING {estimator.get_progress()}%"
                color = (0, 220, 255)
            cv2.putText(display, shown, (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(display, shown, (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)

            dt = now - previous_time
            previous_time = now
            if dt > 0:
                instantaneous = 1.0 / dt
                fps = instantaneous if fps <= 0 else 0.9 * fps + 0.1 * instantaneous

            result = estimator.last_estimate
            mode = "CuPy FFT" if USE_GPU else "NumPy FFT"
            hud = f"FPS {fps:.1f} | {mode} | Q:{result.quality:.1f} | {result.reason} | [R] Reset [Q] Quit"
            cv2.putText(display, hud, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(window_name, display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                estimator.reset()
                tracker.reset()
                missed_frames = 0
                last_valid_bpm = None

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
