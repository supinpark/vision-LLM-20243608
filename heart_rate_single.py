"""Jetson CSI 카메라 기반 심박 추정기. 실행: python3 'heart_rate_single(2).py'

기존 JetPack의 OpenCV와 NumPy만 사용합니다. 추가 모델/패키지 다운로드 없음.
화면 상하 반전 유지. Q/Esc: 종료, R: 재측정.
정면의 얼굴을 밝고 일정한 조명에서 약 6~8초간 고정하세요.
먼저 잠정 추정값을 표시하고 최근 12초의 신호로 계속 보정합니다.
숫자는 카메라 영상에서 얻은 추정값이며, SIGNAL은 정확도 확률이 아닙니다.
실제 BPM 오차는 같은 시각의 접촉식 기준 장치와 비교해야 알 수 있습니다.

참고: Wang et al., Algorithmic Principles of Remote PPG (2017),
de Haan & Jeanne, Robust pulse rate from chrominance-based rPPG (2013).
"""
from collections import deque
from pathlib import Path
import time

import cv2
import numpy as np


PIPELINE = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
    "nvvidconv ! video/x-raw, format=BGRx ! "
    "videoconvert ! video/x-raw, format=BGR ! "
    "appsink max-buffers=1 drop=true sync=false"
)
FLIP_CODE = 0
WINDOW_SECONDS = 12.0
MIN_SECONDS = 6.0
MAX_GAP = 0.45
BPM_RANGE = (45.0, 200.0)
REGIONS = (
    (0.30, 0.13, 0.70, 0.29),   # forehead
    (0.12, 0.48, 0.40, 0.71),   # left cheek
    (0.60, 0.48, 0.88, 0.71),   # right cheek
)


def load_face_models():
    folders = [Path(__file__).resolve().parent]
    if hasattr(cv2, "data"):
        folders.append(Path(cv2.data.haarcascades))
    folders.extend(Path(p) for p in (
        "/usr/share/opencv4/haarcascades", "/usr/share/opencv/haarcascades",
        "/usr/local/share/opencv4/haarcascades", "/usr/local/share/opencv/haarcascades",
    ))
    models = []
    for filename in ("haarcascade_frontalface_alt2.xml", "haarcascade_frontalface_default.xml"):
        for folder in folders:
            path = folder / filename
            if path.is_file():
                model = cv2.CascadeClassifier(str(path))
                if not model.empty():
                    models.append(model)
                    break
    if not models:
        raise RuntimeError("얼굴 검출용 haarcascade_frontalface XML 파일을 찾지 못했습니다.")
    return models


def overlap(first, second):
    left, top = np.maximum(first[:2], second[:2])
    right, bottom = np.minimum(first[:2] + first[2:], second[:2] + second[2:])
    area = max(0.0, right - left) * max(0.0, bottom - top)
    return area / max(float(np.prod(first[2:]) + np.prod(second[2:]) - area), 1.0)


def transform_box(box, matrix):
    """중심/크기를 변환합니다. 작은 회전으로 사각형 크기가 계속 커지지 않게 합니다."""
    center = box[:2] + box[2:] / 2
    center = matrix[:, :2] @ center + matrix[:, 2]
    size = box[2:] * np.hypot(matrix[0, 0], matrix[1, 0])
    return np.r_[center - size / 2, size].astype(np.float32)


class FaceTracker:
    def __init__(self):
        self.models = load_face_models()
        self.clahe = cv2.createCLAHE(2.0, (8, 8))
        self.box = self.previous_gray = self.points = None
        self.last_detection = self.last_search = self.last_global = -np.inf
        self.last_frame = self.stable_after = 0.0
        self.frames = self.subject_id = 0

    def track_points(self, gray):
        if (self.box is None or self.points is None or len(self.points) < 8
                or self.previous_gray is None or self.previous_gray.shape != gray.shape):
            return None
        params = dict(winSize=(21, 21), maxLevel=3,
                      criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.02))
        moved, valid, _ = cv2.calcOpticalFlowPyrLK(self.previous_gray, gray, self.points, None, **params)
        if moved is None or valid is None:
            return None
        good = (valid.ravel() == 1) & np.isfinite(moved.reshape(-1, 2)).all(axis=1)
        before, after = self.points[good], moved[good]
        if len(after) < 8:
            return None
        backward, valid, _ = cv2.calcOpticalFlowPyrLK(gray, self.previous_gray, after, None, **params)
        if backward is None or valid is None:
            return None
        good = ((valid.ravel() == 1)
                & np.isfinite(backward.reshape(-1, 2)).all(axis=1)
                & (np.linalg.norm((backward - before).reshape(-1, 2), axis=1) < 1.2))
        if np.count_nonzero(good) < max(8, int(0.5 * len(self.points))):
            return None
        matrix, inliers = cv2.estimateAffinePartial2D(
            before[good], after[good], method=cv2.RANSAC,
            ransacReprojThreshold=1.8, maxIters=100, confidence=0.98)
        if matrix is None or inliers is None or not np.isfinite(matrix).all():
            return None
        keep = inliers.ravel().astype(bool)
        scale = np.hypot(matrix[0, 0], matrix[1, 0])
        angle = abs(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0])))
        if np.count_nonzero(keep) < 8 or keep.mean() < 0.65 or not 0.88 < scale < 1.12 or angle > 10:
            return None
        self.points = after[good][keep].astype(np.float32)
        return transform_box(self.box, matrix)

    def refresh_points(self, gray):
        x, y, w, h = self.box
        height, width = gray.shape
        mask = np.zeros_like(gray)
        left, right = max(0, int(x + 0.12 * w)), min(width, int(x + 0.88 * w))
        top, bottom = max(0, int(y + 0.15 * h)), min(height, int(y + 0.83 * h))
        if right > left and bottom > top:
            mask[top:bottom, left:right] = 255
        self.points = cv2.goodFeaturesToTrack(
            gray, maxCorners=80, qualityLevel=0.01, minDistance=5, mask=mask, blockSize=5)

    def detect(self, gray, reference, now):
        height, width = gray.shape
        searches = []
        if reference is not None:
            x, y, w, h = reference
            left, top = max(0, int(x - 0.35 * w)), max(0, int(y - 0.35 * h))
            right, bottom = min(width, int(x + 1.35 * w)), min(height, int(y + 1.35 * h))
            if right > left and bottom > top:
                searches.append((left, top, right, bottom))
        if reference is None or now - self.last_global >= 0.75:
            searches.append((0, 0, width, height))
            self.last_global = now
        for left, top, right, bottom in searches:
            image = self.clahe.apply(gray[top:bottom, left:right])
            minimum = 32 if reference is None else max(28, int(min(reference[2:]) * 0.65))
            faces = []
            for model in self.models:
                faces = model.detectMultiScale(image, scaleFactor=1.07, minNeighbors=4,
                                               minSize=(minimum, minimum))
                if len(faces):
                    break
            candidates = [np.array((x + left, y + top, w, h), np.float32) for x, y, w, h in faces]
            if reference is None and candidates:
                return max(candidates, key=lambda b: b[2] * b[3])
            matching = [b for b in candidates if overlap(reference, b) >= 0.25]
            if matching:
                return max(matching, key=lambda b: overlap(reference, b))
        return None

    def find(self, frame, now):
        height, width = frame.shape[:2]
        scale = min(1.0, 640.0 / width)
        small = cv2.resize(frame, (round(width * scale), round(height * scale)))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        self.frames += 1
        dt = max(1 / 60, now - self.last_frame) if self.last_frame else 1 / 30
        self.last_frame = now
        old = None if self.box is None else self.box.copy()
        # 오랫동안 재검출되지 않은 특징점과 이전 측정은 이어 쓰지 않습니다.
        expired = now - self.last_detection > 1.5
        tracked = None if expired or dt > MAX_GAP else self.track_points(gray)
        reference = tracked if tracked is not None else (None if expired else self.box)
        detected = None
        if now - self.last_search >= (0.22 if reference is not None else 0.12):
            self.last_search = now
            detected = self.detect(gray, reference, now)
        new_subject = detected is not None and reference is None
        if detected is not None:
            self.last_detection = now
            box = detected if tracked is None else 0.90 * tracked + 0.10 * detected
        else:
            box = tracked
        if box is None or now - self.last_detection > 1.5:
            if expired:
                self.box = None
            self.points = None
            self.previous_gray = gray
            return None, "FACE NOT FOUND"
        if new_subject:
            self.subject_id += 1
            self.stable_after = now + 0.5
        elif old is not None:
            distance = np.linalg.norm(box[:2] + box[2:] / 2 - old[:2] - old[2:] / 2)
            motion = distance / max(float(np.sqrt(np.prod(old[2:]))), 1.0)
            zoom = abs(np.log(max(float(box[2] / old[2]), 1e-6)))
            if motion > max(0.035, 0.65 * dt) or zoom > max(0.025, 0.45 * dt):
                self.stable_after = now + 0.5
        self.box = box
        if (new_subject or tracked is None or self.points is None
                or len(self.points) < 24 or self.frames % 15 == 0):
            self.refresh_points(gray)
        self.previous_gray = gray
        x, y, w, h = np.rint(box / scale).astype(int)
        x1, y1, x2, y2 = max(0, x), max(0, y), min(width, x + w), min(height, y + h)
        if x2 <= x1 or y2 <= y1 or x2 - x1 < 0.90 * w or y2 - y1 < 0.90 * h:
            return None, "CENTER YOUR FACE"
        if min(x2 - x1, y2 - y1) < 110:
            return (x1, y1, x2 - x1, y2 - y1), "MOVE CLOSER"
        return (x1, y1, x2 - x1, y2 - y1), "KEEP STILL" if now < self.stable_after else "READY"


def skin_samples(frame, box, kernel):
    """이마/양 볼을 따로 측정합니다. 검출용 보정 영상은 측정에 쓰지 않습니다."""
    x, y, w, h = box
    crop = frame[y:y + h, x:x + w]
    ycc = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    allowed = np.zeros((h, w), np.uint8)
    rectangles = []
    for left, top, right, bottom in REGIONS:
        rect = (int(w * left), int(h * top), int(w * right), int(h * bottom))
        rectangles.append(rect)
        a, b, c, d = rect
        allowed[b:d, a:c] = 255
    broad = ((ycc[:, :, 0] > 25) & (ycc[:, :, 0] < 235)
             & (ycc[:, :, 1] > 105) & (ycc[:, :, 1] < 190)
             & (ycc[:, :, 2] > 60) & (ycc[:, :, 2] < 155)
             & (hsv[:, :, 1] > 10) & (hsv[:, :, 1] < 235) & (allowed > 0))
    colors = ycc[:, :, 1:][broad].astype(float)
    mask = np.zeros((h, w), np.uint8)
    if len(colors) >= 120:
        center = np.median(colors, axis=0)
        spread = np.maximum(12.0, 3.5 * np.median(np.abs(colors - center), axis=0))
        mask[broad & (np.abs(ycc[:, :, 1:].astype(float) - center) <= spread).all(axis=2)] = 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.bitwise_and(mask, allowed)
    rgb = np.full((3, 3), np.nan)
    for index, (left, top, right, bottom) in enumerate(rectangles):
        selected = mask[top:bottom, left:right]
        area = max(1, selected.size)
        if cv2.countNonZero(selected) >= max(60, 0.30 * area):
            b, g, r, _ = cv2.mean(crop[top:bottom, left:right], mask=selected)
            rgb[index] = (r, g, b)
    level = float(np.median(ycc[:, :, 0][allowed > 0]))
    if level < 45:
        state = "ADD FRONT LIGHT"
    elif level > 220 or np.mean(ycc[:, :, 0][allowed > 0] >= 245) > 0.12:
        state = "AVOID STRONG LIGHT"
    elif np.isfinite(rgb).all(axis=1).sum() < 1:
        state = "SHOW FOREHEAD / CHEEKS"
    else:
        state = "READY"
    return rgb, mask, state


def detrend(values):
    values = np.asarray(values, dtype=np.float64)
    x = np.linspace(-1.0, 1.0, len(values))
    return values - values.mean() - x * np.dot(x, values) / max(np.dot(x, x), 1e-12)


def color_signals(rgb, fs):
    """POS/CHROM의 지역 정규화와 가중 overlap-add. 구형 NumPy에서도 동작."""
    length = min(len(rgb), max(8, round(1.6 * fs)))
    step = max(1, round(0.20 * fs))
    starts = list(range(0, len(rgb) - length + 1, step))
    if starts[-1] != len(rgb) - length:
        starts.append(len(rgb) - length)
    weight = np.hanning(length)
    totals = np.zeros((2, len(rgb)))
    weights = np.zeros(len(rgb))
    for start in starts:
        part = rgb[start:start + length]
        part = part / np.maximum(part.mean(axis=0), 1e-6) - 1.0
        r, g, b = part.T
        for index, (first, second, sign) in enumerate((
                (g - b, g + b - 2 * r, 1.0),
                (3 * r - 2 * g, 1.5 * r + g - 1.5 * b, -1.0))):
            alpha = min(10.0, first.std() / max(second.std(), 1e-10))
            pulse = first + sign * alpha * second
            totals[index, start:start + length] += (pulse - pulse.mean()) * weight
        weights[start:start + length] += weight
    return np.divide(totals, weights, out=np.zeros_like(totals), where=weights > 1e-8)


def periodicity(values, lag):
    lag = int(lag)
    if lag < 1 or lag >= len(values) - 2:
        return 0.0
    first, second = values[:-lag], values[lag:]
    return float(np.dot(first, second) / max(np.linalg.norm(first) * np.linalg.norm(second), 1e-15))


def pulse_band(values, fs):
    """Reflect-pad and taper the band edges to suppress drift and fast noise."""
    values = np.asarray(values, dtype=float)
    pad = min(len(values) - 1, round(2.0 * fs))
    padded = np.pad(values, (pad, pad), mode="reflect")
    freq = np.fft.rfftfreq(len(padded), 1 / fs)
    low = np.sin(np.pi / 2 * np.clip((freq - 0.50) / 0.20, 0, 1)) ** 2
    high = np.sin(np.pi / 2 * np.clip((3.75 - freq) / 0.30, 0, 1)) ** 2
    filtered = np.fft.irfft(np.fft.rfft(padded) * low * high, len(padded))
    return filtered[pad:pad + len(values)]


def clean_rgb(rgb, fs):
    """Repair isolated color spikes, then filter each normalized RGB channel."""
    baseline = np.maximum(rgb.mean(axis=0), 1e-6)
    normalized = rgb / baseline - 1.0
    if len(normalized) >= 5:
        middle = (normalized[:-2] + normalized[2:]) / 2
        residual = normalized[1:-1] - middle
        center = np.median(residual, axis=0)
        limit = np.maximum(0.006, 8 * 1.4826 * np.median(np.abs(residual - center), axis=0))
        isolated = ((np.abs(residual - center) > limit)
                    & (np.abs(normalized[2:] - normalized[:-2]) < 0.015))
        normalized[1:-1] = np.where(isolated, middle, normalized[1:-1])
    filtered = np.column_stack([pulse_band(detrend(normalized[:, channel]), fs) for channel in range(3)])
    return baseline * (1.0 + np.clip(filtered, -0.5, 0.5))


def spectral_estimate(values, fs):
    values = detrend(values)
    std = float(values.std())
    if not np.isfinite(std) or std < 1e-7 or len(values) < 40:
        return None
    nfft = max(2048, 1 << int(np.ceil(np.log2(len(values) * 4))))
    freq = np.fft.rfftfreq(nfft, 1 / fs)
    power = np.abs(np.fft.rfft(values / std * np.hanning(len(values)), nfft)) ** 2
    band = (freq >= BPM_RANGE[0] / 60) & (freq <= BPM_RANGE[1] / 60)
    search = (freq >= (BPM_RANGE[0] - 4) / 60) & (freq <= (BPM_RANGE[1] + 4) / 60)
    peaks = np.flatnonzero(search)
    peaks = peaks[(peaks > 0) & (peaks < len(power) - 1)]
    peaks = peaks[(power[peaks] >= power[peaks - 1]) & (power[peaks] >= power[peaks + 1])]
    if len(peaks) == 0:
        return None
    peaks = sorted(peaks, key=lambda index: power[index], reverse=True)[:4]
    duration = (len(values) - 1) / fs
    radius = max(0.10, 1.2 / duration)
    smooth = pulse_band(values, fs)
    options = []
    for peak in peaks:
        if power[peak] < 0.12 * power[peaks[0]]:
            continue
        left, center, right = np.log(np.maximum(power[peak - 1:peak + 2], 1e-30))
        divisor = left - 2 * center + right
        offset = 0.0 if abs(divisor) < 1e-12 else np.clip(0.5 * (left - right) / divisor, -0.5, 0.5)
        hz = (peak + offset) * fs / nfft
        if not BPM_RANGE[0] - 0.5 <= 60 * hz <= BPM_RANGE[1] + 0.5:
            continue
        expected = fs / hz
        lags = np.arange(max(1, int(expected * 0.85)), int(expected * 1.15) + 2)
        correlations = np.array([periodicity(smooth, lag) for lag in lags])
        best = int(lags[np.argmax(correlations)])
        correlation = float(correlations.max())
        a, b, c = (periodicity(smooth, best + shift) for shift in (-1, 0, 1))
        curvature = a - 2 * b + c
        shift = 0.0 if curvature >= -1e-10 else float(np.clip(0.5 * (a - c) / curvature, -0.5, 0.5))
        acf_bpm = 60 * fs / (best + shift)
        options.append(dict(hz=hz, peak=int(peak), periodicity=correlation, acf_bpm=acf_bpm))
    if not options:
        return None
    selected = options[0]
    for candidate in options[1:]:
        # Recover a supported fundamental rather than reporting its second harmonic.
        if (abs(2 * candidate["hz"] - selected["hz"]) < max(0.10, 1 / duration)
                and candidate["periodicity"] > max(0.50, selected["periodicity"] + 0.12)):
            selected = candidate
            break
    hz, peak = selected["hz"], selected["peak"]
    correlation, acf_bpm = selected["periodicity"], selected["acf_bpm"]
    near = band & (np.abs(freq - hz) <= radius)
    harmonic = band & (np.abs(freq - 2 * hz) <= radius)
    concentration = float(power[near | harmonic].sum() / max(power[band].sum(), 1e-30))
    noise = band & (np.abs(freq - hz) > 2 / duration) & (np.abs(freq - 2 * hz) > 2 / duration)
    noise_power = np.median(power[noise]) if np.any(noise) else power[band].mean()
    prominence = float(10 * np.log10(max(power[peak], 1e-30) / max(noise_power, 1e-30)))
    bpm = float(np.clip(60 * hz, *BPM_RANGE))
    if (concentration < 0.25 or prominence < 6.0 or correlation < 0.25
            or abs(acf_bpm - bpm) > max(12.0, 0.10 * bpm)):
        return None
    return dict(bpm=bpm, concentration=concentration, periodicity=correlation,
                prominence=prominence,
                score=float(0.6 * concentration + 0.4 * max(0, correlation)), wave=smooth)


def spatial_phase_coherence(signals, fs, hz):
    """A weak pooled peak needs matching phases across three physical regions."""
    if len(signals) < 3:
        return 0.0
    length = min(len(signal) for signal in signals)
    agreement = []
    for left, right in ((0, length // 2), (length // 2, length)):
        basis = np.hanning(right - left) * np.exp(-2j * np.pi * hz * np.arange(left, right) / fs)
        projections = np.array([np.dot(detrend(signal[left:right]), basis) for signal in signals])
        if np.min(np.abs(projections)) < 1e-9:
            return 0.0
        agreement.append(abs(np.mean(projections / np.abs(projections))))
    return float(min(agreement))


def analyse_window(times, colors, positions, previous_bpm=None):
    duration = times[-1] - times[0]
    fs = min(30.0, (len(times) - 1) / duration)
    if fs < 8.0:
        return None, "LOW FPS", None
    count = round(duration * fs) + 1
    grid = np.linspace(times[0], times[-1], count)
    fs = (count - 1) / duration
    margin = max(1, round(0.3 * fs))
    candidates, regions, region_signals = [], [], {}
    for region in range(3):
        valid = np.isfinite(colors[:, region]).all(axis=1)
        good_times = times[valid]
        if (valid.mean() < 0.75 or len(good_times) < 44
                or good_times[0] - times[0] > 0.30 or times[-1] - good_times[-1] > 0.30
                or np.max(np.diff(good_times)) > MAX_GAP):
            continue
        rgb = np.column_stack([np.interp(grid, good_times, colors[valid, region, channel])
                               for channel in range(3)])
        regions.append((region, clean_rgb(rgb, fs)))
    sources = list(regions)
    if len(regions) >= 2:
        # 영역 평균은 약한 신호의 대안이며, 별개의 피부 영역 표로 중복 집계하지 않습니다.
        pooled = np.mean([rgb / np.maximum(rgb.mean(axis=0), 1e-6) for _, rgb in regions], axis=0)
        sources.append((-1, pooled))
    for region, rgb in sources:
        pos, chrom = color_signals(rgb, fs)
        green = rgb[:, 1] / np.maximum(rgb.sum(axis=1), 1e-6)
        for method, values in (("POS", pos), ("CHROM", chrom), ("GREEN", green)):
            if region >= 0:
                region_signals[(region, method)] = values[margin:-margin]
            result = spectral_estimate(values[margin:-margin], fs)
            if result is not None:
                result.update(region=region, method=method)
                candidates.append(result)
    if not candidates:
        return None, "SIGNAL TOO WEAK", None
    tolerance = float(np.clip(60 / duration, 5, 9))
    groups = [[item for item in candidates if abs(item["bpm"] - center["bpm"]) <= tolerance]
              for center in candidates]

    def support(items):
        # 각 영역의 최선 후보만 표로 셉니다. 세 알고리즘을 독립 측정으로 취급하지 않습니다.
        unique = {}
        for item in items:
            region = item["region"]
            if region not in unique or item["score"] > unique[region]["score"]:
                unique[region] = item
        actual = [item for region, item in unique.items() if region >= 0]
        ranked = actual if actual else list(unique.values())
        weight = (sum(item["score"] for item in ranked)
                  + 0.10 * (len({item["method"] for item in items}) >= 2))
        if previous_bpm is not None:
            center = np.median([item["bpm"] for item in ranked])
            weight *= 1 + 0.10 * np.exp(-0.5 * ((center - previous_bpm) / 10) ** 2)
        return weight

    group = max(groups, key=support)
    unique = {}
    for item in group:
        region = item["region"]
        if region not in unique or item["score"] > unique[region]["score"]:
            unique[region] = item
    actual = [item for region, item in unique.items() if region >= 0]
    chosen = actual if actual else list(unique.values())
    methods = len({item["method"] for item in group})
    score = float(np.mean([item["score"] for item in chosen]))
    best = max(group, key=lambda item: item["score"])
    spatial_support = len(actual) >= 2 and score >= 0.40
    method_support = methods >= 2 and score >= 0.58 and best["periodicity"] >= 0.50
    single_strong = best["concentration"] >= 0.60 and best["periodicity"] >= 0.60
    pooled = [item for item in group if item["region"] == -1]
    coherent_pool = False
    for item in pooled:
        signals = [region_signals[(region, item["method"])] for region, _ in regions]
        if (item["score"] >= 0.40
                and spatial_phase_coherence(signals, fs, item["bpm"] / 60) >= 0.90):
            coherent_pool = True
            if not actual:
                chosen = [item]
            break
    if not (spatial_support or method_support or single_strong or coherent_pool):
        return None, "SIGNAL TOO WEAK", None
    bpm = float(np.average([item["bpm"] for item in chosen], weights=[item["score"] for item in chosen]))
    # 얼굴 이동의 주기와 심박 후보가 강하게 겹치면 동작 잡음을 의심합니다.
    for channel in range(3):
        motion = detrend(np.interp(grid, times, positions[:, channel]))[margin:-margin]
        if motion.std() < 0.0015:
            continue
        f = np.fft.rfftfreq(len(motion), 1 / fs)
        p = np.abs(np.fft.rfft(motion * np.hanning(len(motion)))) ** 2
        band = (f >= BPM_RANGE[0] / 60) & (f <= BPM_RANGE[1] / 60)
        match = band & (np.abs(f - bpm / 60) < max(0.12, 1 / duration))
        if p[match].sum() / max(p[band].sum(), 1e-30) > 0.55:
            return None, "KEEP STILL", None
    quality = "GOOD" if spatial_support and methods >= 2 and score >= 0.78 else "FAIR"
    if score < 0.58 or not spatial_support:
        quality = "WEAK"
    return (bpm, score), quality, best["wave"]


class PulseMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.samples = deque()
        self.candidates = deque(maxlen=3)
        self.bpm = self.waveform = None
        self.last_analysis = self.last_update = -np.inf
        self.status, self.quality, self.progress = "COLLECTING SIGNAL", "--", 0.0

    def add(self, rgb, now, position):
        rgb = np.asarray(rgb, float)
        if rgb.shape != (3, 3) or np.isfinite(rgb).all(axis=1).sum() < 1:
            return False
        valid = np.isfinite(rgb).all(axis=1)
        if np.any(rgb[valid] <= 0) or not np.isfinite(position).all() or not np.isfinite(now):
            return False
        if self.samples:
            previous_time, previous_rgb, _ = self.samples[-1]
            if now <= previous_time:
                return False
            common = valid & np.isfinite(previous_rgb).all(axis=1)
            light_jump = False
            if common.any():
                ratio = rgb[common] / np.maximum(previous_rgb[common], 1e-6)
                light_jump = abs(float(np.median(ratio)) - 1.0) > 0.08
            if now - previous_time > MAX_GAP or light_jump:
                self.reset()
                if light_jump:
                    self.status = "LIGHT CHANGED - RESTARTING"
        self.samples.append((now, rgb.copy(), np.asarray(position, float).copy()))
        while self.samples and now - self.samples[0][0] > WINDOW_SECONDS:
            self.samples.popleft()
        return True

    def pause(self, now, status, reset=False):
        if reset or (self.samples and now - self.samples[-1][0] > MAX_GAP):
            self.reset()
        self.status = status
        age = now - self.last_update
        if self.bpm is not None and age <= 2.5:
            self.status = "%s | LAST %.1fs" % (status, max(0.0, age))
            self.quality = "LAST"
            return self.bpm
        self.bpm = self.waveform = None
        self.quality = "--"
        return None

    def estimate(self, now):
        if not self.samples or now - self.samples[-1][0] > MAX_GAP:
            self.reset()
            return None
        times = np.array([sample[0] for sample in self.samples])
        duration = times[-1] - times[0]
        self.progress = min(1.0, duration / MIN_SECONDS, len(times) / 48)
        if self.progress < 1.0:
            self.status = "COLLECTING SIGNAL  %d%%" % round(100 * self.progress)
            return None
        if now - self.last_analysis >= 0.75:
            self.last_analysis = now
            colors = np.stack([sample[1] for sample in self.samples])
            positions = np.stack([sample[2] for sample in self.samples])
            prior = self.bpm if now - self.last_update <= 2.5 else None
            result, quality, wave = analyse_window(times, colors, positions, prior)
            if result is None:
                self.candidates.clear()
                self.status, self.quality = quality, "WEAK"
            else:
                raw, _ = result
                if self.candidates and abs(raw - np.median(self.candidates)) > 8:
                    self.candidates.clear()
                self.candidates.append(raw)
                self.status, self.quality = "MEASURING", quality
                # 초기 후보는 즉시 표시합니다. 큰 변화만 두 번 확인하고 평소에는 평활화합니다.
                accept = (self.bpm is None or abs(raw - self.bpm) <= 15
                          or (len(self.candidates) >= 2 and np.ptp(list(self.candidates)[-2:]) <= 8))
                if accept:
                    candidate = float(np.median(self.candidates))
                    if self.bpm is None or abs(candidate - self.bpm) > 12:
                        self.bpm = candidate
                    else:
                        gain = 0.18 if abs(candidate - self.bpm) < 2 else (0.40 if result[1] > 0.70 else 0.25)
                        self.bpm = (1 - gain) * self.bpm + gain * candidate
                    self.last_update = now
                    self.waveform = wave
                    self.status = "MEASURING - WEAK SIGNAL" if quality == "WEAK" else "MEASURING"
                else:
                    self.status = "CHECKING CHANGE"
        age = now - self.last_update
        if age > 2.5:
            self.bpm = None
            self.waveform = None
        elif self.bpm is not None and age >= 0.75:
            self.status = "LAST VALUE %.1fs - CHECK SIGNAL" % age
            self.quality = "LAST"
        return self.bpm


def draw_text(frame, text, position, color=(240, 240, 240), scale=0.6, thickness=1):
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, (8, 8, 8),
                thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_panel(display, meter, bpm, status, fps):
    height, width = display.shape[:2]
    panel_width = min(width, 510)
    overlay = display.copy()
    cv2.rectangle(overlay, (0, 0), (panel_width, 170), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.78, display, 0.22, 0, dst=display)
    color = (90, 230, 120) if bpm is not None and meter.quality in ("GOOD", "FAIR") else (80, 215, 255)
    draw_text(display, "HEART RATE", (18, 27), (185, 190, 200), 0.52)
    draw_text(display, "-- BPM" if bpm is None else "%d BPM" % round(bpm),
              (16, 80), color, 1.35, 2)
    draw_text(display, status, (18, 111), color, 0.54)
    draw_text(display, "SIGNAL: %s   |   FPS: %.1f" % (meter.quality, fps), (18, 140), scale=0.50)
    end = max(20, panel_width - 20)
    cv2.rectangle(display, (18, 151), (end, 156), (65, 65, 65), -1)
    if meter.progress > 0:
        cv2.rectangle(display, (18, 151), (18 + int((end - 18) * meter.progress), 156), color, -1)
    draw_text(display, "Q / ESC: Quit    R: Restart", (18, height - 17), scale=0.50)


def main():
    cap = cv2.VideoCapture(PIPELINE, cv2.CAP_GSTREAMER)
    try:
        if not cap.isOpened():
            raise RuntimeError("CSI 카메라를 열 수 없습니다. 다른 카메라 프로그램을 먼저 종료하세요.")
        tracker, meter = FaceTracker(), PulseMeter()
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        subject_id, fps, last_frame = 0, 0.0, time.monotonic()
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("카메라 프레임 수신이 중단되었습니다.")
            now = time.monotonic()
            frame = cv2.flip(frame, FLIP_CODE)
            dt = max(now - last_frame, 1e-6)
            fps = 1 / dt if fps == 0 else 0.90 * fps + 0.10 / dt
            last_frame = now
            box, state = tracker.find(frame, now)
            if tracker.subject_id != subject_id:
                meter.reset()
                subject_id = tracker.subject_id
            mask, bpm = None, None
            if box is not None and state == "READY":
                rgb, mask, state = skin_samples(frame, box, kernel)
                if state == "READY":
                    x, y, w, h = box
                    position = ((x + w / 2) / frame.shape[1], (y + h / 2) / frame.shape[0], w / frame.shape[1])
                    if meter.add(rgb, now, position):
                        bpm = meter.estimate(now)
                    else:
                        bpm = meter.pause(now, "CHECK SKIN SIGNAL")
                else:
                    bpm = meter.pause(now, state)
            else:
                bpm = meter.pause(now, state, reset=state == "KEEP STILL")
            # 표시용 도형과 글씨는 원본 신호에 섞이지 않습니다.
            display = frame.copy()
            if box is not None:
                x, y, w, h = box
                color = (60, 220, 100) if state == "READY" else (80, 215, 255)
                cv2.rectangle(display, (x, y), (x + w, y + h), color, 2)
                if mask is not None:
                    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
                    cv2.drawContours(display[y:y + h, x:x + w], contours, -1, (255, 210, 60), 1)
            draw_panel(display, meter, bpm, meter.status, fps)
            cv2.imshow("Heart Rate Monitor", display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                meter.reset()
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
