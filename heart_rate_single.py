"""얼굴 피부 기반 비접촉 심박 모니터링 - 단일 파일 버전.

설정은 이 파일에 포함되어 있으며, Jetson에 설치된 OpenCV를 사용합니다.
기본 설정은 아래 Config 클래스에 들어 있습니다.
기본 카메라는 Jetson CSI이며, 사용자가 확인한 GStreamer 파이프라인을 사용합니다.

Jetson (기존 NumPy/OpenCV 사용):
    python3 -m pip install scipy
    python3 heart_rate_single.py

같은 파일에서 카메라만 확인:
    python3 heart_rate_single.py --camera-test

일반 PC / 웹캠:
    python -m pip install numpy scipy opencv-python
    python heart_rate_single.py --camera webcam --backend cpu

카메라 없이 합성 신호 계산:
    python heart_rate_single.py --demo

키: R 초기화 / Space 일시 정지·재시작 / S CSV 저장 / Q 또는 Esc 종료
Jetson GUI 호환성을 위해 창 상태값으로 자동 종료하지 않습니다. 종료는 Q/Esc를 사용하세요.
실행 기록과 오류는 같은 폴더의 heart_rate_error.log에 남깁니다.
기본 연산은 CPU이며, CuPy GPU 사용은 --backend gpu로 선택합니다.
SciPy나 얼굴 XML이 없더라도 카메라 영상은 표시하며, 심박 측정은 대기합니다.
Jetson에는 별도 opencv-python 설치 없이 JetPack의 OpenCV를 사용하세요.
교육용 추정값이며 실제 측정 정확도는 실행 기기에서 확인해야 합니다.
"""
from __future__ import annotations

import argparse
import csv
import logging
import math
import shutil
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

LOGGER = logging.getLogger("rppg")
Box = Tuple[int, int, int, int]  # x, y, width, height
signal = None
SCIPY_CHECKED = False
SCIPY_ERROR = None


def setup_logging(log_path: Optional[Path] = None) -> None:
    """터미널이 닫혀도 실행 기록과 예외를 확인할 수 있게 저장합니다."""
    if LOGGER.disabled:
        return
    for handler in list(LOGGER.handlers):
        if getattr(handler, "rppg_handler", False):
            LOGGER.removeHandler(handler)
            handler.close()
    formatter = logging.Formatter("%(asctime)s %(levelname)s: %(message)s")
    handlers = [logging.StreamHandler()]
    if log_path is None:
        folder = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
        log_path = folder / "heart_rate_error.log"
    try:
        handlers.append(logging.FileHandler(str(log_path), encoding="utf-8"))
    except OSError as error:
        print("로그 파일을 만들 수 없어 터미널에만 기록합니다: " + str(error), file=sys.stderr)
    for handler in handlers:
        handler.setFormatter(formatter)
        handler.rppg_handler = True
        LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False
    LOGGER.info("START: Jetson CSI / window-lifecycle fix")


def camera_status(frame: np.ndarray, message: str) -> np.ndarray:
    """심박 처리 오류가 나도 원본 영상을 계속 보여 줍니다."""
    display = frame.copy()
    cv2.putText(display, message, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(display, "See heart_rate_error.log | R retry | Q quit", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return display


def load_signal_library() -> None:
    """일반 실행에서는 카메라 창이 열린 뒤에만 SciPy를 초기화합니다."""
    global signal, SCIPY_CHECKED, SCIPY_ERROR
    if SCIPY_CHECKED:
        return
    SCIPY_CHECKED = True
    try:
        from scipy import signal as scipy_signal
        signal = scipy_signal
    except Exception as error:
        SCIPY_ERROR = str(error)


@dataclass
class Config:
    """파일 안의 기본 설정. 사용자가 확인한 Jetson CSI 카메라가 기본값."""

    camera: str = "jetson"
    camera_index: int = 0
    width: int = 1280
    height: int = 720
    target_fps: int = 30
    flip_code: Optional[int] = 1  # 1: 좌우, 0: 상하, -1: 양쪽, null: 반전 없음
    proc_width: int = 640
    gstreamer_pipeline: str = (
        "nvarguscamerasrc sensor-id=0 ! "
        "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
        "nvvidconv ! "
        "video/x-raw, format=BGRx ! "
        "videoconvert ! "
        "video/x-raw, format=BGR ! "
        "appsink"
    )
    cascade_path: str = ""
    backend: str = "cpu"
    window_seconds: float = 10.0
    buffer_size: int = 300
    min_samples: int = 150
    min_seconds: float = 5.0
    analysis_interval: float = 0.5
    max_gap_seconds: float = 0.30
    low_hz: float = 0.7
    high_hz: float = 3.5
    valid_min_bpm: float = 45.0
    valid_max_bpm: float = 200.0
    filter_order: int = 3
    n_fft: int = 2048
    ema_alpha: float = 0.25
    min_quality: float = 0.40
    hold_seconds: float = 2.5
    min_relative_std: float = 0.00001
    skin_lower: List[int] = field(default_factory=lambda: [0, 133, 77])
    skin_upper: List[int] = field(default_factory=lambda: [255, 173, 127])
    morph_kernel_size: int = 5
    min_skin_pixels: int = 150
    min_skin_fraction: float = 0.25
    min_face_size: int = 60
    association_iou: float = 0.20
    nms_iou: float = 0.40
    motion_center_fraction: float = 0.16
    motion_scale_fraction: float = 0.25
    settle_seconds: float = 0.7
    prediction_seconds: float = 0.3
    voice_enabled: bool = False
    voice_interval: float = 20.0
    window_name: str = "Camera Heart Rate Project"

    @classmethod
    def load(cls, path: Path) -> "Config":
        import yaml  # --config 옵션을 사용할 때만 필요한 선택 의존성

        with path.open(encoding="utf-8") as file:
            data = yaml.safe_load(file) or {}
        if not isinstance(data, dict):
            raise ValueError("config.yaml의 최상위 값은 Dictionary여야 합니다.")
        known = {item.name for item in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError("알 수 없는 설정: " + ", ".join(sorted(unknown)))
        cfg = cls(**data)
        if cfg.cascade_path and not Path(cfg.cascade_path).is_absolute():
            cfg.cascade_path = str((path.parent / cfg.cascade_path).resolve())
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.camera not in ("jetson", "webcam") or self.backend not in ("auto", "cpu", "gpu"):
            raise ValueError("camera는 jetson/webcam, backend는 auto/cpu/gpu입니다.")
        if not 30 <= self.min_samples <= self.buffer_size or self.n_fft < self.buffer_size:
            raise ValueError("30 <= min_samples <= buffer_size <= n_fft가 필요합니다.")
        if not 0 < self.min_seconds < self.window_seconds:
            raise ValueError("0 < min_seconds < window_seconds가 필요합니다.")
        if not 0 < self.low_hz < self.high_hz:
            raise ValueError("0 < low_hz < high_hz가 필요합니다.")
        if not self.low_hz * 60 <= self.valid_min_bpm < self.valid_max_bpm <= self.high_hz * 60:
            raise ValueError("유효 BPM 범위는 필터 대역 안에 있어야 합니다.")
        if not 0 < self.ema_alpha <= 1 or not 0 < self.min_quality <= 1:
            raise ValueError("ema_alpha와 min_quality는 0 초과 1 이하입니다.")
        if self.morph_kernel_size < 1 or self.morph_kernel_size % 2 == 0:
            raise ValueError("morph_kernel_size는 양의 홀수여야 합니다.")
        if self.flip_code not in (None, -1, 0, 1):
            raise ValueError("flip_code는 null, -1, 0, 1 중 하나입니다.")
        for key in ("width", "height", "target_fps", "proc_width", "min_face_size", "min_skin_pixels", "filter_order"):
            if getattr(self, key) <= 0:
                raise ValueError(key + "는 양수여야 합니다.")
        for key in ("analysis_interval", "max_gap_seconds", "hold_seconds", "settle_seconds", "prediction_seconds", "voice_interval", "min_relative_std"):
            if getattr(self, key) <= 0:
                raise ValueError(key + "는 양수여야 합니다.")
        for key in ("min_skin_fraction", "association_iou", "nms_iou", "motion_center_fraction", "motion_scale_fraction"):
            if not 0 < getattr(self, key) <= 1:
                raise ValueError(key + "는 0 초과 1 이하입니다.")
        if len(self.skin_lower) != 3 or len(self.skin_upper) != 3:
            raise ValueError("피부색 임계값은 Y, Cr, Cb 세 값입니다.")
        if any(not 0 <= low <= high <= 255 for low, high in zip(self.skin_lower, self.skin_upper)):
            raise ValueError("피부색 범위는 0 <= lower <= upper <= 255입니다.")


class ArrayBackend:
    """03의 NumPy/CuPy 배열 변환. GPU 사용 실패 시 auto 모드는 CPU로 전환."""

    def __init__(self, mode: str = "auto") -> None:
        self.mode = mode
        self.xp = np
        if mode != "cpu":
            try:
                import cupy as cp

                if cp.cuda.runtime.getDeviceCount() < 1:
                    raise RuntimeError("CUDA 장치가 없습니다.")
                # import 성공만으로 CUDA가 동작한다고 가정하지 않습니다.
                cp.fft.rfft(cp.arange(32, dtype=cp.float32))
                cp.cuda.Stream.null.synchronize()
                self.xp = cp
            except Exception as error:
                if mode == "gpu":
                    raise RuntimeError("CuPy/CUDA를 사용할 수 없습니다. --backend cpu로 실행하세요.") from error
                LOGGER.info("CPU 사용: %s", error)

    @property
    def name(self) -> str:
        return "CPU / NumPy" if self.xp is np else "GPU / CuPy"

    def _fallback(self, error: Exception) -> None:
        if self.mode == "gpu":
            raise RuntimeError("GPU 연산 실패") from error
        LOGGER.warning("GPU 연산 실패, 이후 CPU 사용: %s", error)
        self.xp = np

    def green_mean(self, frame: np.ndarray, mask: np.ndarray) -> float:
        # 02의 boolean mask/indexing. 영상 전체 대신 선택된 픽셀만 전송합니다.
        values = frame[:, :, 1][mask > 0]
        if values.size == 0:
            raise ValueError("선택된 피부 픽셀이 없습니다.")
        try:
            return float(self.xp.mean(self.xp.asarray(values, dtype=self.xp.float32)))
        except Exception as error:
            self._fallback(error)
            return float(np.mean(values, dtype=np.float64))

    def power_spectrum(self, values: np.ndarray, n_fft: int) -> np.ndarray:
        try:
            xp = self.xp
            wave = xp.asarray(values, dtype=xp.float64) * xp.hamming(len(values))
            power = xp.abs(xp.fft.rfft(wave, n=n_fft)) ** 2
            return power if xp is np else xp.asnumpy(power)
        except Exception as error:
            self._fallback(error)
            return np.abs(np.fft.rfft(values * np.hamming(len(values)), n=n_fft)) ** 2


def box_iou(first: Box, second: Box) -> float:
    """04: (x,y,w,h) 박스 사이 Intersection over Union."""
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    intersection = max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(0, min(ay + ah, by + bh) - max(ay, by))
    union = aw * ah + bw * bh - intersection
    return intersection / union if union > 0 else 0.0


def non_max_suppression(boxes: Sequence[Box], scores: Sequence[float], threshold: float) -> List[Box]:
    """04의 NMS: 점수가 높은 박스를 남기고 겹치는 후보를 제거합니다."""
    order = sorted(range(len(boxes)), key=lambda index: scores[index], reverse=True)
    kept = []
    while order:
        index = order.pop(0)
        kept.append(boxes[index])
        order = [other for other in order if box_iou(boxes[index], boxes[other]) <= threshold]
    return kept


def clip_box(box: Sequence[float], width: int, height: int) -> Optional[Box]:
    x, y, w, h = [int(round(value)) for value in box]
    left, top = max(0, x), max(0, y)
    right, bottom = min(width, x + w), min(height, y + h)
    if right - left < 2 or bottom - top < 2:
        return None
    return left, top, right - left, bottom - top


@dataclass
class FaceResult:
    box: Optional[Box]
    mask: np.ndarray
    rois: List[Tuple[str, Box]]
    ready: bool
    status: str
    skin_fraction: float = 0.0


class FaceROIDetector:
    """02: LAB-CLAHE, 얼굴 검출, 칼만 추적, YCrCb/모폴로지 피부 분리."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        if cfg.cascade_path:
            candidates = [Path(cfg.cascade_path)]
        else:
            # JetPack의 시스템 cv2에는 cv2.data가 없는 경우도 있습니다.
            cv_data = getattr(cv2, "data", None)
            candidates = []
            if cv_data is not None:
                candidates.append(Path(cv_data.haarcascades) / "haarcascade_frontalface_default.xml")
            candidates.extend([
                Path("/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml"),
                Path("/usr/share/opencv/haarcascades/haarcascade_frontalface_default.xml"),
                Path("/usr/local/share/opencv4/haarcascades/haarcascade_frontalface_default.xml"),
                Path("/usr/local/share/opencv/haarcascades/haarcascade_frontalface_default.xml"),
            ])
        cascade = next((path for path in candidates if path.is_file()), None)
        if cascade is None:
            raise RuntimeError("Haar XML을 찾지 못했습니다. config.yaml의 cascade_path에 XML 경로를 지정하세요.")
        self.cascade = cv2.CascadeClassifier(str(cascade))
        if self.cascade.empty():
            raise RuntimeError("얼굴 검출 XML 로드 실패: " + str(cascade))
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.morph_kernel_size, cfg.morph_kernel_size))
        self.reset()

    def reset(self) -> None:
        self.kalman = cv2.KalmanFilter(8, 4)
        self.kalman.measurementMatrix = np.eye(4, 8, dtype=np.float32)
        self.kalman.transitionMatrix = np.eye(8, dtype=np.float32)
        self.kalman.processNoiseCov = np.eye(8, dtype=np.float32) * 0.01
        self.kalman.measurementNoiseCov = np.eye(4, dtype=np.float32) * 1.5
        self.kalman.errorCovPost = np.eye(8, dtype=np.float32)
        self.initialized = False
        self.last_box = None  # type: Optional[Box]
        self.last_time = None  # type: Optional[float]
        self.last_seen = None  # type: Optional[float]
        self.stable_after = 0.0

    def _detect(self, frame: np.ndarray) -> List[Box]:
        height, width = frame.shape[:2]
        scale = min(1.0, self.cfg.proc_width / width)
        small = cv2.resize(frame, (round(width * scale), round(height * scale)))
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
        lightness, channel_a, channel_b = cv2.split(lab)
        enhanced = cv2.cvtColor(cv2.merge((self.clahe.apply(lightness), channel_a, channel_b)), cv2.COLOR_LAB2BGR)
        gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(self.cfg.min_face_size, self.cfg.min_face_size))
        boxes = [tuple(int(round(value / scale)) for value in box) for box in faces]
        # Haar는 이미 후보를 묶습니다. 이 NMS는 추가 중복 제거와 수업 개념 적용용입니다.
        # 면적 점수는 박스 선택용 순위이며 얼굴 검출 확률이 아닙니다.
        return non_max_suppression(boxes, [box[2] * box[3] for box in boxes], self.cfg.nms_iou)

    def skin_regions(self, frame: np.ndarray, box: Box) -> Tuple[np.ndarray, List[Tuple[str, Box]], float]:
        x, y, width, height = box
        mask_roi = np.zeros((height, width), dtype=np.uint8)
        regions = []
        # 얼굴 박스 기준 상대 좌표로 눈/입을 피합니다. 얼굴 랜드마크 방식은 아닙니다.
        for label, (left, top, right, bottom) in (
            ("FOREHEAD", (0.30, 0.14, 0.70, 0.30)),
            ("LEFT CHEEK", (0.13, 0.48, 0.40, 0.72)),
            ("RIGHT CHEEK", (0.60, 0.48, 0.87, 0.72)),
        ):
            lx, ty, rx, by = int(width * left), int(height * top), int(width * right), int(height * bottom)
            mask_roi[ty:by, lx:rx] = 255
            regions.append((label, (x + lx, y + ty, rx - lx, by - ty)))
        # Green 수집은 CLAHE 보정 전 원본 픽셀에서 수행합니다.
        crop = frame[y:y + height, x:x + width]
        ycrcb = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
        skin = cv2.inRange(ycrcb, np.array(self.cfg.skin_lower, dtype=np.uint8), np.array(self.cfg.skin_upper, dtype=np.uint8))
        skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, self.kernel)
        skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, self.kernel)
        skin = cv2.bitwise_and(skin, mask_roi)
        full_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        full_mask[y:y + height, x:x + width] = skin
        fraction = cv2.countNonZero(skin) / max(1, cv2.countNonZero(mask_roi))
        return full_mask, regions, fraction

    def update(self, frame: np.ndarray, now: float) -> FaceResult:
        height, width = frame.shape[:2]
        empty = np.zeros((height, width), dtype=np.uint8)
        dt = 1.0 / self.cfg.target_fps if self.last_time is None else max(0.001, min(now - self.last_time, 1.0))
        self.last_time = now
        prediction = None
        if self.initialized:
            transition = np.eye(8, dtype=np.float32)
            transition[:4, 4:] = np.eye(4, dtype=np.float32) * dt
            self.kalman.transitionMatrix = transition
            prediction = clip_box(self.kalman.predict()[:4, 0], width, height)
        boxes = self._detect(frame)
        detected = None
        if boxes and self.last_box is not None:
            reference = prediction if prediction is not None else self.last_box
            candidate = max(boxes, key=lambda box: box_iou(reference, box))
            if box_iou(reference, candidate) >= self.cfg.association_iou:
                detected = candidate
        elif boxes:
            detected = max(boxes, key=lambda box: box[2] * box[3])
        if detected is None:
            # 예측 박스를 표시하더라도 실제로 검출되지 않은 얼굴에서 신호를 수집하지 않습니다.
            if self.last_seen is None or now - self.last_seen > self.cfg.prediction_seconds:
                self.reset()
                prediction = None
            self.stable_after = now + self.cfg.settle_seconds
            return FaceResult(prediction, empty, [], False, "FACE NOT FOUND")
        detected = clip_box(detected, width, height)
        if detected is None:
            return FaceResult(None, empty, [], False, "FACE NOT FOUND")
        moving = False
        if self.last_box is not None:
            old_x, old_y, old_w, old_h = self.last_box
            x, y, face_w, face_h = detected
            center_move = math.hypot(x + face_w / 2 - old_x - old_w / 2, y + face_h / 2 - old_y - old_h / 2)
            center_move /= max(1.0, math.sqrt(old_w * old_h))
            scale_move = max(abs(face_w / old_w - 1), abs(face_h / old_h - 1))
            moving = center_move > self.cfg.motion_center_fraction or scale_move > self.cfg.motion_scale_fraction
        measurement = np.array(detected, dtype=np.float32).reshape(4, 1)
        if not self.initialized or moving:
            self.kalman.statePost = np.zeros((8, 1), dtype=np.float32)
            self.kalman.statePost[:4] = measurement
            self.kalman.errorCovPost = np.eye(8, dtype=np.float32)
            self.initialized = True
            tracked = detected
            self.stable_after = now + self.cfg.settle_seconds
        else:
            tracked = clip_box(self.kalman.correct(measurement)[:4, 0], width, height) or detected
        self.last_box = detected
        self.last_seen = now
        if moving or now < self.stable_after:
            return FaceResult(tracked, empty, [], False, "KEEP STILL")
        mask, rois, fraction = self.skin_regions(frame, tracked)
        enough = fraction >= self.cfg.min_skin_fraction and cv2.countNonZero(mask) >= self.cfg.min_skin_pixels
        return FaceResult(tracked, mask, rois, enough, "TRACKING" if enough else "LOW SKIN SIGNAL", fraction)


@dataclass
class Estimate:
    bpm: Optional[float] = None
    raw_bpm: Optional[float] = None
    quality: float = 0.0
    sample_rate: float = 0.0
    progress: float = 0.0
    status: str = "MEASURING"
    waveform: np.ndarray = field(default_factory=lambda: np.empty(0))


class RPPGSignalProcessor:
    """MD 필수: 시간 보간 → detrend → Butterworth → Hamming/FFT → EMA."""

    def __init__(self, cfg: Config, backend: Optional[ArrayBackend] = None) -> None:
        cfg.validate()
        load_signal_library()
        self.cfg = cfg
        self.backend = backend or ArrayBackend(cfg.backend)
        self.samples = deque(maxlen=cfg.buffer_size)  # type: Any
        self.reset()

    def reset(self) -> None:
        self.samples.clear()
        self.smoothed_bpm = None  # type: Optional[float]
        self.last_good_time = None  # type: Optional[float]
        self.last_analysis = -math.inf
        self.current = Estimate()

    def add_sample(self, green: float, timestamp: float) -> bool:
        if not math.isfinite(green) or not math.isfinite(timestamp):
            return False
        if self.samples:
            gap = timestamp - self.samples[-1][0]
            if gap <= 0:
                return False
            if gap > self.cfg.max_gap_seconds:
                self.reset()
        self.samples.append((timestamp, green))
        while self.samples and timestamp - self.samples[0][0] > self.cfg.window_seconds:
            self.samples.popleft()
        return True

    def _rejected(self, now: float, status: str, result: Estimate) -> Estimate:
        # 범위 밖 후보를 경계값으로 잘라 표시하지 않습니다. 이전 값도 잠깐만 유지합니다.
        fresh = self.last_good_time is not None and now - self.last_good_time <= self.cfg.hold_seconds
        if fresh:
            result.bpm = self.smoothed_bpm
            result.status = status + " / HOLD"
        else:
            self.smoothed_bpm = None
            result.status = status
        self.current = result
        return result

    def estimate(self, now: Optional[float] = None) -> Estimate:
        if signal is None:
            self.current = Estimate(status="SCIPY REQUIRED")
            return self.current
        if not self.samples:
            return self.current
        now = self.samples[-1][0] if now is None else now
        if now - self.samples[-1][0] > self.cfg.max_gap_seconds:
            self.reset()
            self.current.status = "STALE SIGNAL"
            return self.current
        timestamps, green = np.array(self.samples, dtype=np.float64).T
        duration = timestamps[-1] - timestamps[0]
        result = Estimate(progress=min(1.0, len(green) / self.cfg.min_samples, duration / self.cfg.min_seconds))
        if len(green) < self.cfg.min_samples or duration < self.cfg.min_seconds:
            self.current = result
            return result
        if now - self.last_analysis < self.cfg.analysis_interval:
            return self.current
        self.last_analysis = now
        fs = (len(green) - 1) / duration
        result.sample_rate = fs
        result.progress = 1.0
        if fs <= 2.0 * self.cfg.high_hz * 1.05:
            return self._rejected(now, "LOW FPS", result)
        # 프레임 드롭/처리 지연으로 시각이 불균일하므로 균일한 시간축으로 보간합니다.
        uniform_time = np.linspace(timestamps[0], timestamps[-1], len(green))
        uniform_green = np.interp(uniform_time, timestamps, green)
        mean_green = float(np.mean(uniform_green))
        if mean_green <= 1e-6:
            return self._rejected(now, "LOW SIGNAL", result)
        normalized = uniform_green / mean_green - 1.0
        detrended = signal.detrend(normalized, type="linear")
        if np.std(detrended) < self.cfg.min_relative_std:
            return self._rejected(now, "LOW SIGNAL", result)
        sos = signal.butter(self.cfg.filter_order, [self.cfg.low_hz, self.cfg.high_hz], btype="bandpass", fs=fs, output="sos")
        filtered = signal.sosfiltfilt(sos, detrended)
        result.waveform = filtered / max(float(np.std(filtered)), 1e-12)
        filtered_power = self.backend.power_spectrum(filtered, self.cfg.n_fft)
        original_power = self.backend.power_spectrum(detrended, self.cfg.n_fft)
        frequencies = np.fft.rfftfreq(self.cfg.n_fft, d=1.0 / fs)
        valid = (frequencies >= self.cfg.low_hz) & (frequencies <= self.cfg.high_hz)
        indices = np.flatnonzero(valid)
        if not len(indices):
            return self._rejected(now, "LOW FPS", result)
        peak = int(indices[np.argmax(filtered_power[valid])])
        # 제로 패딩은 관측 시간을 늘리지 않습니다. 인접 주파수 보간으로 표시의 계단 현상을 줄입니다.
        offset = 0.0
        if 0 < peak < len(filtered_power) - 1:
            left, center, right = np.log(np.maximum(filtered_power[peak - 1:peak + 2], 1e-30))
            denominator = left - 2 * center + right
            if abs(denominator) > 1e-12:
                offset = float(np.clip(0.5 * (left - right) / denominator, -0.5, 0.5))
        peak_hz = (peak + offset) * fs / self.cfg.n_fft
        result.raw_bpm = peak_hz * 60.0
        # 필터 전 전체 주파수 에너지를 기준으로 지배 피크 주변의 집중도를 평가합니다.
        half_width = max(0.10, 1.0 / duration)
        neighborhood = np.abs(frequencies - peak_hz) <= half_width
        total = float(np.sum(original_power[frequencies > 0]))
        result.quality = float(np.clip(np.sum(original_power[neighborhood]) / max(total, 1e-30), 0.0, 1.0))
        if result.quality < self.cfg.min_quality:
            return self._rejected(now, "LOW SIGNAL", result)
        if not self.cfg.valid_min_bpm <= result.raw_bpm <= self.cfg.valid_max_bpm:
            return self._rejected(now, "OUTLIER", result)
        if self.smoothed_bpm is None:
            self.smoothed_bpm = result.raw_bpm
        else:
            self.smoothed_bpm = self.cfg.ema_alpha * result.raw_bpm + (1 - self.cfg.ema_alpha) * self.smoothed_bpm
        self.last_good_time = now
        result.bpm = self.smoothed_bpm
        result.status = "STABLE"
        self.current = result
        return result


class HeartRateVisualizer:
    """02/04: Bounding Box, Contour, 텍스트 및 정제된 맥박 파형 overlay."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg

    @staticmethod
    def text(image: np.ndarray, text: str, position: Tuple[int, int], scale: float = 0.65, color: Tuple[int, int, int] = (255, 255, 255)) -> None:
        cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    def draw(self, frame: np.ndarray, face: FaceResult, result: Estimate, fps: float, backend: str, paused: bool = False) -> np.ndarray:
        display = frame.copy()
        height, width = display.shape[:2]
        if face.box is not None:
            x, y, box_w, box_h = face.box
            cv2.rectangle(display, (x, y), (x + box_w, y + box_h), (50, 255, 50), 2)
        if face.ready and not paused:
            selected = face.mask > 0
            display[selected] = (0.82 * display[selected] + 0.18 * np.array([40, 255, 180])).astype(np.uint8)
            contours, _ = cv2.findContours(face.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(display, contours, -1, (255, 220, 0), 1)
            for label, (x, y, roi_w, roi_h) in face.rois:
                cv2.rectangle(display, (x, y), (x + roi_w, y + roi_h), (255, 220, 0), 1)
                self.text(display, label, (x, max(15, y - 4)), 0.35)
        status = "PAUSED" if paused else (result.status if face.ready else face.status)
        bpm_text = "--" if result.bpm is None or not face.ready or paused else str(round(result.bpm))
        self.text(display, "HR: " + bpm_text + " BPM", (20, 45), 1.05, (30, 30, 255))
        progress = " " + str(int(result.progress * 100)) + "%" if status == "MEASURING" else ""
        self.text(display, status + progress, (20, 78), 0.7, (60, 240, 255))
        self.text(display, "FPS %.1f | %s | fs %.1f Hz | spectral %.0f%%" % (fps, backend, result.sample_rate, result.quality * 100), (20, 108), 0.5)
        self.text(display, "R reset | SPACE pause/start | S save CSV | Q quit", (20, 133), 0.5)
        graph_height = min(150, max(70, height // 4))
        top = height - graph_height
        display[top:] = (display[top:] * 0.15).astype(np.uint8)
        for level in (0.25, 0.5, 0.75):
            row = top + int(graph_height * level)
            cv2.line(display, (15, row), (width - 15, row), (65, 65, 65), 1)
        if face.ready and not paused and len(result.waveform) > 1:
            wave = np.clip(result.waveform, -3, 3)
            xs = np.linspace(15, width - 15, len(wave))
            ys = top + graph_height / 2 - wave * (graph_height - 35) / 6
            points = np.column_stack((xs, ys)).astype(np.int32)
            cv2.polylines(display, [points], False, (80, 255, 80), 1, cv2.LINE_AA)
        self.text(display, "FILTERED rPPG (relative amplitude)", (20, top + 18), 0.4)
        self.text(display, "EDUCATIONAL ESTIMATE", (max(20, width - 255), height - 10), 0.45)
        return display


class VoiceAnnouncer:
    """정리본의 선택 기능: 설치된 로컬 TTS로 결과를 읽되 영상 루프는 멈추지 않음."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.executable = None
        self.process = None  # type: Any
        self.last_spoken = -math.inf
        if cfg.voice_enabled:
            self.executable = shutil.which("espeak-ng") or shutil.which("espeak") or shutil.which("say")
            if not self.executable:
                LOGGER.warning("로컬 TTS를 찾지 못했습니다. 화면 출력으로 계속합니다.")

    def update(self, result: Estimate, now: float) -> None:
        if not self.executable or result.status != "STABLE" or result.bpm is None:
            return
        if now - self.last_spoken < self.cfg.voice_interval or (self.process and self.process.poll() is None):
            return
        message = "Estimated heart rate, %d beats per minute." % round(result.bpm)
        try:
            self.process = subprocess.Popen([self.executable, message], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.last_spoken = now
        except OSError as error:
            LOGGER.warning("TTS 실행 실패: %s", error)
            self.executable = None

    def close(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()


def save_csv(rows: Sequence[Dict[str, Any]], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=["elapsed_s", "green_mean", "bpm", "raw_bpm", "quality", "sample_rate_hz", "status"])
        writer.writeheader()
        writer.writerows(rows)


def open_camera(cfg: Config) -> Any:
    if cfg.camera == "jetson":
        # 사용자가 정상 동작을 확인한 연결 방식과 파이프라인을 그대로 사용합니다.
        capture = cv2.VideoCapture(cfg.gstreamer_pipeline, cv2.CAP_GSTREAMER)
    else:
        capture = cv2.VideoCapture(cfg.camera_index)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
        capture.set(cv2.CAP_PROP_FPS, cfg.target_fps)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError("카메라를 열 수 없습니다. camera/index, CSI 연결, OpenCV GStreamer 지원을 확인하세요.")
    return capture


def synthetic_demo(bpm: float = 72.0, seconds: float = 12.0, backend_mode: str = "cpu") -> Estimate:
    """카메라 없이 계산 검증. 합성 신호의 BPM이지 사람 측정 결과가 아닙니다."""
    cfg = Config(backend=backend_mode)
    processor = RPPGSignalProcessor(cfg)
    rng = np.random.default_rng(2026)
    timestamp = 0.0
    result = Estimate()
    while timestamp < seconds:
        timestamp += (1.0 / 30.0) * (1 + rng.uniform(-0.12, 0.12))
        green = 120 + 0.9 * math.sin(2 * math.pi * bpm / 60 * timestamp) + 0.025 * timestamp + rng.normal(0, 0.025)
        processor.add_sample(green, timestamp)
        result = processor.estimate(timestamp)
    return result


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="얼굴 피부의 Green 신호를 이용한 rPPG 수업 프로젝트")
    parser.add_argument("--config", type=Path, default=None, help="선택 사항: 별도 설정 파일. 생략하면 파일 안의 Config 사용")
    parser.add_argument("--camera", choices=("jetson", "webcam"))
    parser.add_argument("--index", type=int, help="일반 웹캠 장치 번호")
    parser.add_argument("--backend", choices=("auto", "cpu", "gpu"))
    parser.add_argument("--camera-test", action="store_true", help="얼굴 모델·GPU 초기화 없이 카메라 영상만 확인")
    parser.add_argument("--demo", action="store_true", help="카메라 없이 72 BPM 합성 신호 검증")
    args = parser.parse_args(argv)
    setup_logging()
    if args.demo:
        result = synthetic_demo(backend_mode=args.backend or "cpu")
        print("SYNTHETIC: expected 72 BPM, estimated %s BPM, status %s" % ("--" if result.bpm is None else "%.2f" % result.bpm, result.status))
        return
    cfg = Config.load(args.config) if args.config is not None else Config()
    if args.camera is not None:
        cfg.camera = args.camera
    if args.index is not None:
        cfg.camera_index = args.index
    if args.backend is not None:
        cfg.backend = args.backend
    cfg.validate()
    LOGGER.info("Python: %s", sys.executable)
    LOGGER.info("OpenCV: %s", cv2.__file__)
    LOGGER.info("카메라 연결: %s", cfg.camera)
    capture = open_camera(cfg)
    voice = None
    try:
        # 모델이나 GPU 초기화보다 먼저 카메라의 첫 프레임을 확인하고 표시합니다.
        ok, first_frame = capture.read()
        if not ok:
            raise RuntimeError("카메라는 열렸지만 첫 영상을 받지 못했습니다. 기존 카메라 테스트를 Q로 종료하고, 같은 Python 환경에서 실행하세요.")
        if cfg.flip_code is not None:
            first_frame = cv2.flip(first_frame, cfg.flip_code)
        cv2.imshow(cfg.window_name, first_frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            return
        if args.camera_test:
            LOGGER.info("카메라 테스트 모드입니다. Q로 종료합니다.")
            while True:
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError("카메라 영상 수신이 중단되었습니다.")
                if cfg.flip_code is not None:
                    frame = cv2.flip(frame, cfg.flip_code)
                cv2.imshow(cfg.window_name, frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
                # 일부 Jetson/GTK 환경은 열린 창에도 상태값 -1을 반환합니다.
                # 사용자가 확인한 테스트처럼 키 입력으로만 루프를 종료합니다.
            return

        backend = ArrayBackend(cfg.backend)
        detector_error = None
        try:
            detector = FaceROIDetector(cfg)
        except RuntimeError as error:
            detector = None
            detector_error = "FACE XML MISSING"
            LOGGER.error("얼굴 모델 초기화 실패: %s", error)
            LOGGER.error("카메라 영상은 계속 표시합니다. 얼굴 XML의 경로를 Config.cascade_path에 지정해야 심박 측정을 시작할 수 있습니다.")
        processor = RPPGSignalProcessor(cfg, backend)
        visualizer = HeartRateVisualizer(cfg)
        voice = VoiceAnnouncer(cfg)
        if signal is None:
            LOGGER.error("SciPy를 불러오지 못했습니다: %s", SCIPY_ERROR)
            LOGGER.error("카메라 영상은 표시하지만 심박 측정은 대기합니다. 같은 환경에서 python3 -m pip install scipy를 실행하세요.")
        rows = deque(maxlen=30000)  # 30fps에서 약 16분. 영상과 음성은 저장하지 않습니다.
        paused = False
        processing_failed = False
        fps = 0.0
        started = time.monotonic()
        previous = started
        LOGGER.info("%s / %s", cfg.camera, backend.name)
        while True:
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("카메라 영상 수신이 중단되었습니다. 연결을 확인하세요.")
            now = time.monotonic()
            if cfg.flip_code is not None:
                frame = cv2.flip(frame, cfg.flip_code)
            interval = now - previous
            previous = now
            if interval > 0:
                instant_fps = 1 / interval
                fps = instant_fps if fps == 0 else 0.9 * fps + 0.1 * instant_fps
            if processing_failed:
                display = camera_status(frame, "VIDEO ACTIVE / PROCESSING ERROR")
            else:
                try:
                    if detector is None:
                        face = FaceResult(None, np.zeros(frame.shape[:2], dtype=np.uint8), [], False, detector_error)
                    else:
                        face = detector.update(frame, now)
                    if paused or not face.ready:
                        processor.reset()
                        result = Estimate(status="PAUSED" if paused else face.status)
                    else:
                        green = backend.green_mean(frame, face.mask)
                        processor.add_sample(green, now)
                        result = processor.estimate(now)
                        rows.append({"elapsed_s": round(now - started, 4), "green_mean": round(green, 6), "bpm": result.bpm, "raw_bpm": result.raw_bpm, "quality": result.quality, "sample_rate_hz": result.sample_rate, "status": result.status})
                        voice.update(result, now)
                    display = visualizer.draw(frame, face, result, fps, backend.name, paused)
                except Exception:
                    # 예외를 숨기지 않고 전체 traceback을 남기며 카메라 루프는 유지합니다.
                    LOGGER.exception("심박 처리 오류. 원본 카메라 영상을 유지합니다. R로 재시도할 수 있습니다.")
                    processor.reset()
                    processing_failed = True
                    display = camera_status(frame, "VIDEO ACTIVE / PROCESSING ERROR")
            cv2.imshow(cfg.window_name, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                LOGGER.info("사용자 키 입력으로 종료합니다.")
                break
            if key == ord("r"):
                try:
                    if detector is not None:
                        detector.reset()
                    processor.reset()
                    processing_failed = False
                except Exception:
                    LOGGER.exception("초기화에 실패했습니다. 카메라 영상은 유지합니다.")
                    processing_failed = True
            elif key == ord(" "):
                paused = not paused
                processor.reset()
            elif key == ord("s"):
                filename = "rppg_" + time.strftime("%Y%m%d_%H%M%S") + ".csv"
                destination = Path.cwd() / "records" / filename
                save_csv(list(rows), destination)
                LOGGER.info("CSV 저장: %s (%d행)", destination, len(rows))
            # 창 상태값으로 종료하지 않습니다. 종료 키는 Q/Esc입니다.
    finally:
        capture.release()
        if voice is not None:
            voice.close()
        cv2.destroyAllWindows()
        LOGGER.info("카메라와 창을 정리했습니다.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        LOGGER.info("사용자 중단으로 종료합니다.")
    except Exception:
        LOGGER.exception("프로그램 실행 실패. 같은 폴더의 heart_rate_error.log를 확인하세요.")
        raise SystemExit(1)
