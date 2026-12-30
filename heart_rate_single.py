"""Jetson CSI 심박 측정. 실행: python3 heart_rate_single.py
화면은 자동으로 상하 반전됩니다. 종료: Q 또는 Esc.
필요 라이브러리: 기존 JetPack OpenCV, NumPy, SciPy.
"""
from collections import deque
from pathlib import Path
import time

import cv2
import numpy as np
from scipy import signal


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


def estimate_bpm(samples):
    """실제 시간 보간 → detrend → Butterworth → FFT → 품질 검사."""
    if len(samples) < 2:
        return None, "MEASURING 0%"
    timestamps, green = np.array(samples, dtype=np.float64).T
    duration = timestamps[-1] - timestamps[0]
    progress = min(1.0, len(green) / 150, duration / 5)
    if progress < 1:
        return None, "MEASURING %d%%" % (progress * 100)
    fs = (len(green) - 1) / duration
    if fs <= 7.35:
        return None, "LOW FPS"
    uniform = np.interp(np.linspace(timestamps[0], timestamps[-1], len(green)), timestamps, green)
    mean = float(np.mean(uniform))
    if mean <= 1e-6:
        return None, "LOW SIGNAL"
    detrended = signal.detrend(uniform / mean - 1)
    if np.std(detrended) < 0.00001:
        return None, "LOW SIGNAL"
    sos = signal.butter(3, [0.7, 3.5], btype="bandpass", fs=fs, output="sos")
    filtered = signal.sosfiltfilt(sos, detrended)
    window = np.hamming(len(green))
    power = np.abs(np.fft.rfft(filtered * window, n=2048)) ** 2
    raw_power = np.abs(np.fft.rfft(detrended * window, n=2048)) ** 2
    frequencies = np.fft.rfftfreq(2048, 1 / fs)
    band = np.flatnonzero((frequencies >= 0.7) & (frequencies <= 3.5))
    peak = int(band[np.argmax(power[band])])
    offset = 0.0
    if 0 < peak < len(power) - 1:
        left, center, right = np.log(np.maximum(power[peak - 1:peak + 2], 1e-30))
        denominator = left - 2 * center + right
        if abs(denominator) > 1e-12:
            offset = float(np.clip(0.5 * (left - right) / denominator, -0.5, 0.5))
    peak_hz = (peak + offset) * fs / 2048
    near_peak = np.abs(frequencies - peak_hz) <= max(0.10, 1 / duration)
    quality = np.sum(raw_power[near_peak]) / max(np.sum(raw_power[frequencies > 0]), 1e-30)
    if quality < 0.40:
        return None, "LOW SIGNAL"
    bpm = peak_hz * 60
    return (float(bpm), "MEASURING") if 45 <= bpm <= 200 else (None, "OUTLIER")


def draw_text(frame, text, y, color=(255, 255, 255), scale=0.65):
    cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def main():
    cap = cv2.VideoCapture(PIPELINE, cv2.CAP_GSTREAMER)
    try:
        if not cap.isOpened():
            raise RuntimeError("CSI 카메라를 열 수 없습니다. 기존 카메라 테스트를 먼저 종료하세요.")
        tracker = FaceTracker()
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        samples = deque(maxlen=300)
        bpm, status, fps = None, "MEASURING 0%", 0.0
        last_frame, last_analysis = time.monotonic(), -1.0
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
            if box is not None and state == "READY":
                crop, mask, enough = skin_mask(frame, box, kernel)
                if enough:
                    if samples and now - samples[-1][0] > 0.30:
                        samples.clear()
                        bpm = None
                    samples.append((now, float(np.mean(crop[:, :, 1][mask > 0]))))
                    while samples and now - samples[0][0] > 10:
                        samples.popleft()
                    if now - last_analysis >= 0.5:
                        raw_bpm, status = estimate_bpm(samples)
                        bpm = None if raw_bpm is None else raw_bpm if bpm is None else 0.25 * raw_bpm + 0.75 * bpm
                        last_analysis = now
                else:
                    samples.clear()
                    bpm, status = None, "LOW SKIN SIGNAL"
            else:
                samples.clear()
                bpm, status = None, state
            display = frame.copy()  # 화면에 그리는 내용이 원본 측정 픽셀에 섞이지 않게 합니다.
            if box is not None:
                x, y, w, h = box
                cv2.rectangle(display, (x, y), (x + w, y + h), (50, 255, 50), 2)
            draw_text(display, "BPM: " + ("--" if bpm is None else str(round(bpm))), 40, (0, 0, 255), 1.0)
            draw_text(display, status, 75, (60, 240, 255))
            draw_text(display, "FPS: %.1f | Q / ESC: Quit" % fps, 105, scale=0.55)
            cv2.imshow("Heart Rate Monitor", display)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
