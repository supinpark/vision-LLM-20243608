"""
air_drawing.py
Jetson 기반 실시간 허공(Air) 드로잉 시스템 (검지 손가락 추적)
- 'p': 펜 그리기 모드 활성화 (검은색 잉크) / 지우개에서 펜으로 복귀
- 'e': 지우개 모드 전환
- 'c': 전체 캔버스 초기화
- 'q': 프로그램 종료
"""

import time
from enum import Enum, auto
from typing import Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np


class AppMode(Enum):
    IDLE = auto()
    DRAW_PEN = auto()
    ERASER = auto()


class Config:
    FRAME_WIDTH: int = 1280
    FRAME_HEIGHT: int = 720
    PROC_WIDTH: int = 640
    PROC_HEIGHT: int = 360

    # object_tracking.py와 100% 동일한 검증된 파이프라인
    GSTREAMER_PIPELINE: str = (
        "nvarguscamerasrc sensor-id=0 ! "
        "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
        "nvvidconv ! "
        "video/x-raw, format=BGRx ! "
        "videoconvert ! "
        "video/x-raw, format=BGR ! "
        "queue leaky=downstream max-size-buffers=1 ! "
        "appsink drop=true max-buffers=1 sync=false"
    )

    FLIP_CODE: int = -1  # 상하(0) + 좌우 거울 반전

    # MediaPipe Hands 설정
    MP_MAX_NUM_HANDS: int = 1
    MP_MODEL_COMPLEXITY: int = 0
    MP_MIN_DETECTION_CONF: float = 0.6
    MP_MIN_TRACKING_CONF: float = 0.6
    INDEX_FINGER_TIP_ID: int = 8

    # 스무딩 및 이상치 필터
    EMA_ALPHA: float = 0.50
    MIN_MOVE_DIST: float = 3.0
    MAX_JUMP_DIST: float = 180.0

    # 펜 및 지우개 설정
    PEN_COLOR: Tuple[int, int, int] = (0, 0, 0)
    PEN_THICKNESS: int = 6
    ERASER_RADIUS: int = 32

    WINDOW_NAME: str = "Jetson Air Drawing System"


class IndexFingerTracker:
    def __init__(self) -> None:
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=Config.MP_MAX_NUM_HANDS,
            model_complexity=Config.MP_MODEL_COMPLEXITY,
            min_detection_confidence=Config.MP_MIN_DETECTION_CONF,
            min_tracking_confidence=Config.MP_MIN_TRACKING_CONF,
        )
        self.smoothed_pos: Optional[Tuple[float, float]] = None

    def reset_filter(self) -> None:
        self.smoothed_pos = None

    def detect(self, frame: np.ndarray) -> Optional[Tuple[int, int]]:
        small_frame = cv2.resize(
            frame, (Config.PROC_WIDTH, Config.PROC_HEIGHT), interpolation=cv2.INTER_LINEAR
        )
        rgb_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False

        results = self.hands.process(rgb_frame)

        if not results.multi_hand_landmarks:
            self.reset_filter()
            return None

        hand_landmarks = results.multi_hand_landmarks[0]
        index_tip = hand_landmarks.landmark[Config.INDEX_FINGER_TIP_ID]

        raw_x = float(np.clip(index_tip.x * Config.FRAME_WIDTH, 0, Config.FRAME_WIDTH - 1))
        raw_y = float(np.clip(index_tip.y * Config.FRAME_HEIGHT, 0, Config.FRAME_HEIGHT - 1))

        if self.smoothed_pos is None:
            self.smoothed_pos = (raw_x, raw_y)
        else:
            prev_x, prev_y = self.smoothed_pos
            alpha = Config.EMA_ALPHA
            self.smoothed_pos = (
                alpha * raw_x + (1.0 - alpha) * prev_x,
                alpha * raw_y + (1.0 - alpha) * prev_y,
            )

        return (int(round(self.smoothed_pos[0])), int(round(self.smoothed_pos[1])))

    def release(self) -> None:
        self.hands.close()


class DrawingCanvas:
    def __init__(self, width: int, height: int) -> None:
        self.canvas: np.ndarray = np.full((height, width, 3), 255, dtype=np.uint8)
        self.ink_mask: np.ndarray = np.zeros((height, width), dtype=np.uint8)
        self.prev_point: Optional[Tuple[int, int]] = None

    def break_stroke(self) -> None:
        self.prev_point = None

    def clear_all(self) -> None:
        self.canvas.fill(255)
        self.ink_mask.fill(0)
        self.break_stroke()

    def draw_stroke(self, current_point: Optional[Tuple[int, int]]) -> None:
        if current_point is None:
            self.break_stroke()
            return

        if self.prev_point is None:
            self.prev_point = current_point
            return

        dist = float(np.hypot(
            current_point[0] - self.prev_point[0],
            current_point[1] - self.prev_point[1]
        ))

        if dist < Config.MIN_MOVE_DIST:
            return

        if dist > Config.MAX_JUMP_DIST:
            self.prev_point = current_point
            return

        cv2.line(
            self.canvas,
            self.prev_point,
            current_point,
            Config.PEN_COLOR,
            Config.PEN_THICKNESS,
            lineType=cv2.LINE_AA,
        )
        cv2.line(
            self.ink_mask,
            self.prev_point,
            current_point,
            255,
            Config.PEN_THICKNESS,
            lineType=cv2.LINE_8,
        )
        self.prev_point = current_point

    def erase_at(self, center: Optional[Tuple[int, int]]) -> None:
        self.break_stroke()
        if center is None:
            return

        cv2.circle(self.canvas, center, Config.ERASER_RADIUS, (255, 255, 255), -1)
        cv2.circle(self.ink_mask, center, Config.ERASER_RADIUS, 0, -1)

    def composite(self, camera_frame: np.ndarray) -> np.ndarray:
        inv_mask = cv2.bitwise_not(self.ink_mask)
        bg = cv2.bitwise_and(camera_frame, camera_frame, mask=inv_mask)
        fg = cv2.bitwise_and(self.canvas, self.canvas, mask=self.ink_mask)
        return cv2.add(bg, fg)


def render_cursor(frame: np.ndarray, mode: AppMode, pos: Optional[Tuple[int, int]]) -> None:
    if pos is None:
        return

    if mode == AppMode.IDLE:
        cv2.circle(frame, pos, 8, (180, 180, 180), 2, lineType=cv2.LINE_AA)
        cv2.circle(frame, pos, 2, (255, 255, 255), -1)
    elif mode == AppMode.DRAW_PEN:
        cv2.circle(frame, pos, Config.PEN_THICKNESS, Config.PEN_COLOR, -1, lineType=cv2.LINE_AA)
        cv2.circle(frame, pos, Config.PEN_THICKNESS + 2, (255, 255, 255), 1, lineType=cv2.LINE_AA)
    elif mode == AppMode.ERASER:
        cv2.circle(frame, pos, Config.ERASER_RADIUS, (255, 255, 255), -1)
        cv2.circle(frame, pos, Config.ERASER_RADIUS, (0, 0, 255), 2, lineType=cv2.LINE_AA)


def render_hud(frame: np.ndarray, mode: AppMode, fps: float, hand_detected: bool) -> None:
    overlay = frame.copy()
    cv2.rectangle(overlay, (15, 15), (490, 115), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    if mode == AppMode.IDLE:
        mode_text = "MODE: IDLE (Hover)"
        mode_color = (200, 200, 200)
    elif mode == AppMode.DRAW_PEN:
        mode_text = "MODE: PEN (BLACK)"
        mode_color = (0, 255, 120)
    else:
        mode_text = "MODE: ERASER"
        mode_color = (80, 120, 255)

    track_status = "INDEX FINGER TRACKED" if hand_detected else "NO HAND"
    track_color = (0, 255, 0) if hand_detected else (0, 100, 255)

    cv2.putText(frame, mode_text, (28, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.8, mode_color, 2)
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}  |  {track_status}",
        (28, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        track_color,
        1,
    )
    cv2.putText(
        frame,
        "[P] Pen   [E] Eraser   [C] Clear   [Q] Quit",
        (28, 103),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (230, 230, 230),
        1,
    )


def main() -> None:
    # 1. MediaPipe 및 캔버스를 카메라 오픈보다 먼저 초기화 (컨텍스트 충돌 방지)
    tracker = IndexFingerTracker()
    canvas = DrawingCanvas(Config.FRAME_WIDTH, Config.FRAME_HEIGHT)

    # 2. object_tracking.py와 동일한 방식으로 카메라 오픈
    cap = cv2.VideoCapture(Config.GSTREAMER_PIPELINE, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        print("[ERROR] GStreamer 카메라 파이프라인을 열 수 없습니다.")
        tracker.release()
        return

    mode = AppMode.IDLE
    prev_time = time.monotonic()
    fps = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("p"):
                if mode != AppMode.DRAW_PEN:
                    mode = AppMode.DRAW_PEN
                    canvas.break_stroke()
            elif key == ord("e"):
                if mode != AppMode.ERASER:
                    mode = AppMode.ERASER
                    canvas.break_stroke()
            elif key == ord("c"):
                canvas.clear_all()

            frame = cv2.flip(frame, Config.FLIP_CODE)

            # 검지 끝 추적 및 캔버스 업데이트
            finger_pos = tracker.detect(frame)

            if mode == AppMode.DRAW_PEN:
                canvas.draw_stroke(finger_pos)
            elif mode == AppMode.ERASER:
                canvas.erase_at(finger_pos)
            else:
                canvas.break_stroke()

            output_frame = canvas.composite(frame)
            render_cursor(output_frame, mode, finger_pos)

            now = time.monotonic()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                inst_fps = 1.0 / dt
                fps = 0.9 * fps + 0.1 * inst_fps if fps > 0 else inst_fps

            render_hud(output_frame, mode, fps, finger_pos is not None)
            cv2.imshow(Config.WINDOW_NAME, output_frame)

    finally:
        tracker.release()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
