"""
air_drawing.py
Jetson 기반 실시간 허공(Air) 드로잉 시스템
- 'p': 펜 그리기 모드 활성화 / 지우개에서 펜으로 복귀
- 'e': 지우개 모드 전환
- 's': 멈춤(일시정지/이동) 모드 전환
- 'c': 전체 캔버스 초기화
- '1': 빨간색 / '2': 노란색 / '3': 초록색 / '4': 파란색 / '0': 검은색
- 'q': 프로그램 종료
"""

import time
from enum import Enum, auto
from typing import Dict, Optional, Tuple

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np


class AppMode(Enum):
    IDLE = auto()
    DRAW_PEN = auto()
    ERASER = auto()


class Config:
    # 정상 작동 확인된 로컬 모델 경로
    MODEL_PATH: str = "src/models/MediaPipe/hand_landmarker.task"

    # 정상 작동 확인된 Jetson CSI 카메라 GStreamer 파이프라인
    GSTREAMER_PIPELINE: str = (
        "nvarguscamerasrc sensor-id=0 ! "
        "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
        "nvvidconv ! video/x-raw, format=BGRx ! "
        "videoconvert ! video/x-raw, format=BGR ! "
        "queue leaky=downstream max-size-buffers=1 ! "
        "appsink drop=true max-buffers=1 sync=false"
    )

    # 기존 카메라 방향 보정 (정상 작동 코드 기준: 0)
    FLIP_CODE: int = 0

    # 검지 끝 랜드마크 및 검출 민감도 (손 일부/검지만 나와도 인식되도록 임계값 하향)
    INDEX_FINGER_TIP_ID: int = 8
    MIN_DETECTION_CONF: float = 0.2
    MIN_PRESENCE_CONF: float = 0.2
    MIN_TRACKING_CONF: float = 0.2

    # 스무딩 및 이상치 필터
    EMA_ALPHA: float = 0.50
    MIN_MOVE_DIST: float = 3.0
    MAX_JUMP_DIST: float = 180.0

    # 펜 색상 팔레트 (키보드 키 -> (색상 이름, BGR 튜플))
    COLOR_PALETTE: Dict[int, Tuple[str, Tuple[int, int, int]]] = {
        ord("0"): ("BLACK", (0, 0, 0)),
        ord("1"): ("RED", (0, 0, 255)),
        ord("2"): ("YELLOW", (0, 255, 255)),
        ord("3"): ("GREEN", (0, 255, 0)),
        ord("4"): ("BLUE", (255, 0, 0)),
    }

    DEFAULT_COLOR_NAME: str = "BLACK"
    DEFAULT_PEN_COLOR: Tuple[int, int, int] = (0, 0, 0)
    PEN_THICKNESS: int = 6
    ERASER_RADIUS: int = 25

    WINDOW_NAME: str = "Jetson Air Drawing System"


class DrawingCanvas:
    """잉크 궤적과 투명 마스크를 분리 관리하는 캔버스"""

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

    def draw_stroke(
        self,
        current_point: Optional[Tuple[int, int]],
        pen_color: Tuple[int, int, int],
    ) -> None:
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
            pen_color,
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


def render_cursor(
    frame: np.ndarray,
    mode: AppMode,
    pos: Optional[Tuple[int, int]],
    pen_color: Tuple[int, int, int],
) -> None:
    if pos is None:
        return

    if mode == AppMode.IDLE:
        cv2.circle(frame, pos, 8, (180, 180, 180), 2, lineType=cv2.LINE_AA)
        cv2.circle(frame, pos, 3, pen_color, -1, lineType=cv2.LINE_AA)
    elif mode == AppMode.DRAW_PEN:
        cv2.circle(frame, pos, Config.PEN_THICKNESS, pen_color, -1, lineType=cv2.LINE_AA)
        cv2.circle(frame, pos, Config.PEN_THICKNESS + 2, (255, 255, 255), 1, lineType=cv2.LINE_AA)
    elif mode == AppMode.ERASER:
        cv2.circle(frame, pos, Config.ERASER_RADIUS, (255, 255, 255), -1)
        cv2.circle(frame, pos, Config.ERASER_RADIUS, (0, 0, 255), 2, lineType=cv2.LINE_AA)


def render_hud(
    frame: np.ndarray,
    mode: AppMode,
    fps: float,
    hand_detected: bool,
    color_name: str,
    pen_color: Tuple[int, int, int],
) -> None:
    overlay = frame.copy()
    cv2.rectangle(overlay, (15, 15), (610, 140), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    if mode == AppMode.IDLE:
        mode_text = f"MODE: STOP ({color_name})"
        mode_color = (200, 200, 200)
    elif mode == AppMode.DRAW_PEN:
        mode_text = f"MODE: PEN ({color_name})"
        mode_color = (0, 255, 120)
    else:
        mode_text = "MODE: ERASER"
        mode_color = (80, 120, 255)

    track_status = "INDEX FINGER TRACKED" if hand_detected else "NO FINGER"
    track_color = (0, 255, 0) if hand_detected else (0, 100, 255)

    cv2.putText(frame, mode_text, (28, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.8, mode_color, 2)

    # 현재 선택된 색상 견본 박스(Swatch) 표시
    cv2.rectangle(frame, (410, 26), (442, 52), pen_color, -1)
    cv2.rectangle(frame, (410, 26), (442, 52), (255, 255, 255), 1)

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
        "[P] Pen   [E] Eraser   [S] Stop   [C] Clear   [Q] Quit",
        (28, 104),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (230, 230, 230),
        1,
    )
    cv2.putText(
        frame,
        "Color: [1] Red  [2] Yellow  [3] Green  [4] Blue  [0] Black",
        (28, 128),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (200, 230, 255),
        1,
    )


# 1. HandLandmarker(민감도 상향 설정) 및 카메라 초기화
options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=Config.MODEL_PATH),
    num_hands=1,
    min_hand_detection_confidence=Config.MIN_DETECTION_CONF,
    min_hand_presence_confidence=Config.MIN_PRESENCE_CONF,
    min_tracking_confidence=Config.MIN_TRACKING_CONF,
)
detector = vision.HandLandmarker.create_from_options(options)
cap = cv2.VideoCapture(Config.GSTREAMER_PIPELINE, cv2.CAP_GSTREAMER)

canvas: Optional[DrawingCanvas] = None
mode: AppMode = AppMode.IDLE
current_color_name: str = Config.DEFAULT_COLOR_NAME
current_pen_color: Tuple[int, int, int] = Config.DEFAULT_PEN_COLOR
smoothed_pos: Optional[Tuple[float, float]] = None
prev_time: float = time.monotonic()
fps: float = 0.0

try:
    if not cap.isOpened():
        raise RuntimeError("Camera open failed")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 기존 카메라 방향 보정
        frame = cv2.flip(frame, Config.FLIP_CODE)
        h, w = frame.shape[:2]

        if canvas is None or canvas.canvas.shape[:2] != (h, w):
            canvas = DrawingCanvas(w, h)

        # 검지만 화면에 들어와도 정밀하게 잡히도록 원본 해상도 그대로 추론
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = detector.detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        )

        finger_pos: Optional[Tuple[int, int]] = None

        if result.hand_landmarks:
            hand = result.hand_landmarks[0]
            tip = hand[Config.INDEX_FINGER_TIP_ID]

            raw_x = float(max(0, min(w - 1, tip.x * w)))
            raw_y = float(max(0, min(h - 1, tip.y * h)))

            if smoothed_pos is None:
                smoothed_pos = (raw_x, raw_y)
            else:
                alpha = Config.EMA_ALPHA
                smoothed_pos = (
                    alpha * raw_x + (1.0 - alpha) * smoothed_pos[0],
                    alpha * raw_y + (1.0 - alpha) * smoothed_pos[1],
                )

            finger_pos = (int(round(smoothed_pos[0])), int(round(smoothed_pos[1])))
        else:
            smoothed_pos = None

        # 상태 머신(IDLE / DRAW_PEN / ERASER)에 따른 캔버스 동작
        if mode == AppMode.DRAW_PEN:
            canvas.draw_stroke(finger_pos, current_pen_color)
        elif mode == AppMode.ERASER:
            canvas.erase_at(finger_pos)
        else:
            canvas.break_stroke()

        # 잉크 궤적 합성 및 UI 렌더링
        display = canvas.composite(frame)
        render_cursor(display, mode, finger_pos, current_pen_color)

        now = time.monotonic()
        dt = now - prev_time
        prev_time = now
        if dt > 0:
            inst_fps = 1.0 / dt
            fps = 0.9 * fps + 0.1 * inst_fps if fps > 0 else inst_fps

        render_hud(
            display,
            mode,
            fps,
            finger_pos is not None,
            current_color_name,
            current_pen_color,
        )
        cv2.imshow(Config.WINDOW_NAME, display)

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
        elif key == ord("s"):
            if mode != AppMode.IDLE:
                mode = AppMode.IDLE
                canvas.break_stroke()
        elif key == ord("c"):
            canvas.clear_all()
        elif key in Config.COLOR_PALETTE:
            current_color_name, current_pen_color = Config.COLOR_PALETTE[key]
            canvas.break_stroke()

finally:
    cap.release()
    detector.close()
    cv2.destroyAllWindows()
