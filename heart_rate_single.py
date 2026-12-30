"""Jetson CSI 심박 측정 최종본. 실행: python3 heart_rate_single.py
화면은 자동으로 상하 반전됩니다. 종료: Q 또는 Esc.
POS/RGB 신호 분석, 피부 경계선 표시. 필요: 기존 JetPack OpenCV, NumPy.
최초 측정은 얼굴을 고정한 뒤 약 8~10초가 필요합니다. 교육용 추정기입니다.
진단: 20초 정도 실행한 뒤 Q로 종료하면 같은 폴더에 rppg_samples.csv를 저장합니다.
영상이 아니라 시간·피부 RGB 평균값·상태만 기록합니다.
"""
from collections import deque
from pathlib import Path
import csv
import time

import cv2
import numpy as np


PIPELINE = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
    "nvvidconv ! "
    "video/x-raw, format=BGRx ! "
    "videoconvert ! "
    "video/x-raw, format=BGR ! "
    "appsink"
)


def load_face_model():
    filename = "haarcascade_frontalface_default.xml"
    paths = [Path(folder) / filename for folder in (
        "/usr/share/opencv4/haarcascades", "/usr/share/opencv/haarcascades",
        "/usr/local/share/opencv4/haarcascades", "/usr/local/share/opencv/haarcascades",
    )]
    if hasattr(cv2, "data"):
        paths.insert(0, Path(cv2.data.haarcascades) / filename)
    for path in paths:
        if path.is_file():
            model = cv2.CascadeClassifier(str(path))
            if not model.empty():
                return model
    raise RuntimeError("얼굴 검출용 haarcascade_frontalface_default.xml을 찾지 못했습니다.")


class FaceTracker:
    """CLAHE로 얼굴을 검출하고 칼만 필터로 박스를 안정화합니다."""

    def __init__(self):
        self.model = load_face_model()
        self.clahe = cv2.createCLAHE(2.0, (8, 8))
        self.kf = cv2.KalmanFilter(8, 4)
        self.kf.measurementMatrix = np.eye(4, 8, dtype=np.float32)
        self.kf.processNoiseCov = np.eye(8, dtype=np.float32) * 0.01
        self.kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * 1.5
        self.box = None
        self.last_time = None
        self.stable_after = 0.0

    def find(self, frame, now):
        height, width = frame.shape[:2]
        scale = min(1.0, 640 / width)
        small = cv2.resize(frame, (round(width * scale), round(height * scale)))
        light, a, b = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2LAB))
        balanced = cv2.cvtColor(cv2.merge((self.clahe.apply(light), a, b)), cv2.COLOR_LAB2BGR)
        faces = self.model.detectMultiScale(cv2.cvtColor(balanced, cv2.COLOR_BGR2GRAY), 1.1, 5, minSize=(60, 60))
        if len(faces) == 0:
            if self.last_time is None or now - self.last_time > 0.30:
                self.box = None
            return None, "FACE NOT FOUND"
        raw = np.array(max(faces, key=lambda box: box[2] * box[3]), dtype=np.float32) / scale
        moved = False
        if self.box is not None:
            old = self.box
            distance = np.linalg.norm(raw[:2] + raw[2:] / 2 - old[:2] - old[2:] / 2)
            moved = distance / np.sqrt(old[2] * old[3]) > 0.16 or np.max(np.abs(raw[2:] / old[2:] - 1)) > 0.25
        if self.box is None or moved:
            self.kf.statePost = np.zeros((8, 1), dtype=np.float32)
            self.kf.statePost[:4, 0] = raw
            self.kf.errorCovPost = np.eye(8, dtype=np.float32)
            self.stable_after = now + 0.7
            tracked = raw
        else:
            transition = np.eye(8, dtype=np.float32)
            transition[:4, 4:] = np.eye(4, dtype=np.float32) * min(now - self.last_time, 1.0)
            self.kf.transitionMatrix = transition
            self.kf.predict()
            tracked = self.kf.correct(raw.reshape(4, 1))[:4, 0]
        self.box, self.last_time = raw, now
        x, y, w, h = np.rint(tracked).astype(int)
        x1, y1, x2, y2 = max(0, x), max(0, y), min(width, x + w), min(height, y + h)
        if x2 <= x1 or y2 <= y1:
            self.box = None
            return None, "FACE NOT FOUND"
        return (x1, y1, x2 - x1, y2 - y1), "KEEP STILL" if now < self.stable_after else "READY"


def skin_mask(frame, box, kernel):
    """원본 영상의 이마와 두 볼에서 피부 픽셀만 선택합니다."""
    x, y, w, h = box
    crop = frame[y:y + h, x:x + w]
    allowed = np.zeros((h, w), dtype=np.uint8)
    for left, top, right, bottom in (
        (0.30, 0.14, 0.70, 0.30), (0.13, 0.48, 0.40, 0.72), (0.60, 0.48, 0.87, 0.72),
    ):
        allowed[int(h * top):int(h * bottom), int(w * left):int(w * right)] = 255
    mask = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb), np.array([0, 133, 77], np.uint8), np.array([255, 173, 127], np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.bitwise_and(mask, allowed)
    enough = cv2.countNonZero(mask) >= 150 and cv2.countNonZero(mask) / max(1, cv2.countNonZero(allowed)) >= 0.25
    return crop, mask, enough


def pos_signal(rgb, fs):
    """친구 코드의 POS 투영과 가중 overlap-add 정규화를 적용합니다."""
    length = max(8, round(1.6 * fs))
    windows = np.lib.stride_tricks.sliding_window_view(rgb, length, axis=0)
    windows = np.moveaxis(windows, -1, 1)
    normalized = windows / np.maximum(windows.mean(axis=1, keepdims=True), 1e-6)
    r, g, b = normalized[:, :, 0], normalized[:, :, 1], normalized[:, :, 2]
    first, second = g - b, g + b - 2 * r
    std1, std2 = first.std(axis=1), second.std(axis=1)
    alpha = np.divide(std1, std2, out=np.zeros_like(std1), where=std2 > 1e-8)
    pulses = first + alpha[:, None] * second
    pulses -= pulses.mean(axis=1, keepdims=True)
    weight = np.hanning(length)
    total, weights = np.zeros(len(rgb)), np.zeros(len(rgb))
    for index, pulse in enumerate(pulses):
        total[index:index + length] += pulse * weight
        weights[index:index + length] += weight
    return np.divide(total, weights, out=np.zeros_like(total), where=weights > 1e-8)


def spectral_bpm(values, fs):
    """심박 대역의 피크 선명도와 반복성을 검사합니다. 조건 불충족 시 숫자를 만들지 않습니다."""
    values = np.asarray(values, dtype=np.float64)
    x = np.linspace(-1, 1, len(values))
    values = values - values.mean() - x * np.dot(x, values) / np.dot(x, x)
    std = values.std()
    if not np.isfinite(std) or std < 1e-6:
        return None
    spectrum = np.fft.rfft(values / std * np.hamming(len(values)), n=2048)
    power = np.abs(spectrum) ** 2
    frequencies = np.fft.rfftfreq(2048, 1 / fs)
    band = (frequencies >= 0.7) & (frequencies <= 3.5)
    indices = np.flatnonzero(band)
    peak = int(indices[np.argmax(power[band])])
    left, center, right = np.log(np.maximum(power[peak - 1:peak + 2], 1e-30))
    denominator = left - 2 * center + right
    offset = 0.0 if abs(denominator) < 1e-12 else np.clip(0.5 * (left - right) / denominator, -0.5, 0.5)
    peak_hz = (peak + offset) * fs / 2048
    duration = (len(values) - 1) / fs
    near = (np.abs(frequencies - peak_hz) <= max(0.10, 1 / duration)) & band
    background = band & (np.abs(frequencies - peak_hz) > 2 / duration)
    fraction = power[near].sum() / max(power[band].sum(), 1e-30)
    noise = np.median(power[background]) if np.any(background) else power[band].mean()
    snr = 10 * np.log10(max(power[peak], 1e-30) / max(noise, 1e-30))
    if fraction < 0.45 or snr < 12 or not 45 <= peak_hz * 60 <= 200:
        return None
    # 주파수 대역 밖 성분을 제거한 신호에서 한 박동·두 박동 뒤의 반복성도 확인합니다.
    wave = np.fft.irfft(spectrum * band, n=2048)[:len(values)]
    for beat, minimum in ((1, 0.35), (2, 0.20)):
        lag = max(1, round(beat * fs / peak_hz))
        first, second = wave[:-lag], wave[lag:]
        correlation = np.dot(first, second) / max(np.linalg.norm(first) * np.linalg.norm(second), 1e-30)
        if correlation < minimum:
            return None
    return float(peak_hz * 60)


class PulseMeter:
    """실제 시간 보간, POS 추출, 연속 피크 확인과 EMA를 담당합니다."""

    def __init__(self):
        self.samples = deque(maxlen=300)
        self.reset()

    def reset(self):
        self.samples.clear()
        self.bpm = self.candidate = None
        self.confirmations = 0
        self.last_analysis = self.last_good = -np.inf
        self.status = "MEASURING 0%"

    def add(self, rgb, now):
        if not np.all(np.isfinite(rgb)) or np.any(np.asarray(rgb) <= 0):
            return
        if self.samples and now <= self.samples[-1][0]:
            return
        if self.samples and now - self.samples[-1][0] > 0.30:
            self.reset()
        self.samples.append((now, *rgb))
        while self.samples and now - self.samples[0][0] > 10:
            self.samples.popleft()

    def estimate(self, now):
        if not self.samples or now - self.samples[-1][0] > 0.30:
            self.reset()
            return None, "MEASURING 0%"
        data = np.asarray(self.samples, dtype=np.float64)
        duration = data[-1, 0] - data[0, 0]
        progress = min(1.0, len(data) / 80, duration / 8)
        if progress < 1:
            return None, "MEASURING %d%%" % (progress * 100)
        if now - self.last_analysis >= 0.5:
            self.last_analysis = now
            fs = min(30.0, (len(data) - 1) / duration)
            if fs < 8:
                return None, "LOW FPS"
            count = round(duration * fs) + 1
            times = np.linspace(data[0, 0], data[-1, 0], count)
            fs = (count - 1) / duration
            rgb = np.column_stack([np.interp(times, data[:, 0], data[:, channel]) for channel in (1, 2, 3)])
            margin = max(1, round(0.15 * fs))
            candidates = (pos_signal(rgb, fs), rgb[:, 1] / np.maximum(rgb.sum(axis=1), 1e-6))
            raw_bpm = None
            for values in candidates:
                raw_bpm = spectral_bpm(values[margin:-margin], fs)
                if raw_bpm is not None:
                    break
            if raw_bpm is None:
                self.confirmations = 0
                self.status = "LOW SIGNAL"
            else:
                self.confirmations = self.confirmations + 1 if self.candidate is not None and abs(raw_bpm - self.candidate) < 8 else 1
                self.candidate = raw_bpm
                self.status = "MEASURING"
                if self.confirmations >= 2:
                    self.bpm = raw_bpm if self.bpm is None else 0.25 * raw_bpm + 0.75 * self.bpm
                    self.last_good = now
        if now - self.last_good > 1.5:
            self.bpm = None
        return self.bpm, self.status


def draw_text(frame, text, y, color=(255, 255, 255), scale=0.65):
    cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def main():
    cap = cv2.VideoCapture(PIPELINE, cv2.CAP_GSTREAMER)
    records = deque(maxlen=1200)
    started = time.monotonic()
    try:
        if not cap.isOpened():
            raise RuntimeError("CSI 카메라를 열 수 없습니다. 기존 카메라 테스트를 먼저 종료하세요.")
        tracker = FaceTracker()
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        meter = PulseMeter()
        bpm, status, fps = None, "MEASURING 0%", 0.0
        last_frame = time.monotonic()
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            now = time.monotonic()
            frame = cv2.flip(frame, 0)  # 실행하면 바로 위아래 반전
            interval = max(now - last_frame, 1e-6)
            fps = 1 / interval if fps == 0 else 0.9 * fps + 0.1 / interval
            last_frame = now
            box, state = tracker.find(frame, now)
            mask = None
            rgb = (None, None, None)
            if box is not None and state == "READY":
                crop, mask, enough = skin_mask(frame, box, kernel)
                if enough:
                    b, g, r, _ = cv2.mean(crop, mask=mask)
                    rgb = (r, g, b)
                    meter.add(rgb, now)
                    bpm, status = meter.estimate(now)
                else:
                    if meter.samples and now - meter.samples[-1][0] > 0.30:
                        meter.reset()
                    bpm, status = None, "LOW SKIN SIGNAL"
            else:
                if state == "KEEP STILL" or (meter.samples and now - meter.samples[-1][0] > 0.30):
                    meter.reset()
                bpm, status = None, state
            records.append((round(now - started, 6), *rgb, round(fps, 2), status))
            display = frame.copy()  # 화면에 그리는 내용이 원본 측정 픽셀에 섞이지 않게 합니다.
            if box is not None:
                x, y, w, h = box
                cv2.rectangle(display, (x, y), (x + w, y + h), (50, 255, 50), 2)
                if mask is not None:
                    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(display[y:y + h, x:x + w], contours, -1, (255, 220, 0), 1)
            draw_text(display, "BPM: " + ("--" if bpm is None else str(round(bpm))), 40, (0, 0, 255), 1.0)
            draw_text(display, status, 75, (60, 240, 255))
            draw_text(display, "FPS: %.1f | Q / ESC: Quit" % fps, 105, scale=0.55)
            cv2.imshow("Heart Rate Monitor", display)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if records:
            destination = Path(__file__).resolve().with_name("rppg_samples.csv")
            with destination.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(("time_s", "r", "g", "b", "fps", "state"))
                writer.writerows(records)
            print("신호 진단 파일 저장:", destination)


if __name__ == "__main__":
    main()
