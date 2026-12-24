import time
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np


# ==========================================
# 1. 환경 설정 및 상수 (Config)
# ==========================================
@dataclass(frozen=True)
class AppConfig:
    # 카메라 및 GStreamer 설정
    SENSOR_ID: int = 0
    CAPTURE_WIDTH: int = 1280
    CAPTURE_HEIGHT: int = 720
    FRAMERATE: int = 30
    FLIP_CODE: int = 0  # 상하 반전 유지 (거울 모드 필요시 -1로 변경)
    MAX_RECONNECT_ATTEMPTS: int = 5
    RECONNECT_DELAY_SEC: float = 1.0

    # 추론 최적화 설정
    INFER_WIDTH: int = 640
    INFER_HEIGHT: int = 360
    MAX_NUM_HANDS: int = 2
    MIN_DETECTION_CONFIDENCE: float = 0.6
    MIN_TRACKING_CONFIDENCE: float = 0.5

    # 게임 로직 및 타이머 설정 (초 단위)
    STABLE_HAND_DURATION: float = 0.5       # IDLE -> COUNTDOWN 진입 대기 시간
    COUNTDOWN_SECONDS: int = 3              # 3 -> 2 -> 1 카운트다운
    RESULT_DISPLAY_DURATION: float = 3.0    # 결과 배너 표시 시간
    MIN_HAND_X_GAP_RATIO: float = 0.12      # 두 손 중심 X좌표 최소 이격 비율

    # UI 색상 (BGR)
    COLOR_LEFT: Tuple[int, int, int] = (255, 180, 0)     # 하늘색 계열
    COLOR_RIGHT: Tuple[int, int, int] = (0, 165, 255)    # 주황색 계열
    COLOR_TEXT: Tuple[int, int, int] = (255, 255, 255)   # 흰색
    COLOR_ALERT: Tuple[int, int, int] = (0, 0, 255)      # 빨간색
    COLOR_WIN: Tuple[int, int, int] = (0, 255, 0)        # 초록색
    COLOR_BG_OVERLAY: Tuple[int, int, int] = (30, 30, 30)

    @property
    def gstreamer_pipeline(self) -> str:
        return (
            f"nvarguscamerasrc sensor-id={self.SENSOR_ID} ! "
            f"video/x-raw(memory:NVMM), width={self.CAPTURE_WIDTH}, height={self.CAPTURE_HEIGHT}, "
            f"framerate={self.FRAMERATE}/1 ! "
            "nvvidconv ! "
            "video/x-raw, format=BGRx ! "
            "videoconvert ! "
            "video/x-raw, format=BGR ! "
            "queue leaky=downstream max-size-buffers=1 ! "
            "appsink drop=true max-buffers=1 sync=false"
        )


# ==========================================
# 2. 데이터 모델 및 카메라 스트림 / 손 분류기
# ==========================================
class Gesture(Enum):
    ROCK = "ROCK"
    PAPER = "PAPER"
    SCISSORS = "SCISSORS"
    UNKNOWN = "UNKNOWN"


@dataclass
class HandInfo:
    center: Tuple[int, int]                 # 원본 해상도 기준 손 중심 좌표
    bbox: Tuple[int, int, int, int]         # (x_min, y_min, x_max, y_max)
    gesture: Gesture
    landmarks_px: List[Tuple[int, int]]     # 시각화용 21개 관절 좌표


class CameraStream:
    """GStreamer 기반 CSI 카메라 스트림 및 재연결 예외 처리 클래스"""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.cap: Optional[cv2.VideoCapture] = None
        self._connect()

    def _connect(self) -> bool:
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(self.config.gstreamer_pipeline, cv2.CAP_GSTREAMER)
        return self.cap.isOpened()

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self.cap is None or not self.cap.isOpened():
            if not self._reconnect():
                return False, None

        ret, frame = self.cap.read()
        if not ret or frame is None:
            if self._reconnect():
                ret, frame = self.cap.read()
            else:
                return False, None

        if ret and frame is not None:
            frame = cv2.flip(frame, self.config.FLIP_CODE)
        return ret, frame

    def _reconnect(self) -> bool:
        for _ in range(self.config.MAX_RECONNECT_ATTEMPTS):
            time.sleep(self.config.RECONNECT_DELAY_SEC)
            if self._connect():
                return True
        return False

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class HandClassifier:
    """MediaPipe Hands 기반 경량 추론 및 벡터 각도 제스처 분류기"""

    WRIST = 0
    THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
    INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
    MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
    RING_MCP, RING_PIP, RING_TIP = 13, 14, 16
    PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=config.MAX_NUM_HANDS,
            model_complexity=0,
            min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
        )

    def detect_and_classify(self, frame: np.ndarray) -> List[HandInfo]:
        orig_h, orig_w = frame.shape[:2]

        # 추론 해상도 축소 (1280x720 -> 640x360)
        small_frame = cv2.resize(
            frame,
            (self.config.INFER_WIDTH, self.config.INFER_HEIGHT),
            interpolation=cv2.INTER_LINEAR,
        )
        rgb_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)

        detected_hands: List[HandInfo] = []
        if not results.multi_hand_landmarks:
            return detected_hands

        for hand_lms in results.multi_hand_landmarks:
            landmarks_px: List[Tuple[int, int]] = []
            xs: List[int] = []
            ys: List[int] = []

            for lm in hand_lms.landmark:
                px = int(lm.x * orig_w)
                py = int(lm.y * orig_h)
                landmarks_px.append((px, py))
                xs.append(px)
                ys.append(py)

            x_min, x_max = max(0, min(xs)), min(orig_w, max(xs))
            y_min, y_max = max(0, min(ys)), min(orig_h, max(ys))
            center = ((x_min + x_max) // 2, (y_min + y_max) // 2)

            gesture = self._classify_gesture(hand_lms.landmark)
            detected_hands.append(
                HandInfo(
                    center=center,
                    bbox=(x_min, y_min, x_max, y_max),
                    gesture=gesture,
                    landmarks_px=landmarks_px,
                )
            )

        # 왼쪽(작은 X) -> 오른쪽(큰 X) 순서로 정렬
        detected_hands.sort(key=lambda h: h.center[0])
        return detected_hands

    @staticmethod
    def _calc_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        ba = a - b
        bc = c - b
        norm_product = np.linalg.norm(ba) * np.linalg.norm(bc)
        if norm_product == 0:
            return 0.0
        cos_angle = np.clip(np.dot(ba, bc) / norm_product, -1.0, 1.0)
        return float(np.degrees(np.arccos(cos_angle)))

    def _classify_gesture(self, landmarks) -> Gesture:
        pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)

        finger_indices = [
            (self.INDEX_MCP, self.INDEX_PIP, self.INDEX_TIP),
            (self.MIDDLE_MCP, self.MIDDLE_PIP, self.MIDDLE_TIP),
            (self.RING_MCP, self.RING_PIP, self.RING_TIP),
            (self.PINKY_MCP, self.PINKY_PIP, self.PINKY_TIP),
        ]
        extended_fingers = [
            self._calc_angle(pts[mcp], pts[pip], pts[tip]) > 150.0
            for mcp, pip, tip in finger_indices
        ]
        index_open, middle_open, ring_open, pinky_open = extended_fingers

        thumb_angle = self._calc_angle(
            pts[self.THUMB_CMC], pts[self.THUMB_MCP], pts[self.THUMB_IP]
        )
        thumb_to_pinky = np.linalg.norm(pts[self.THUMB_TIP][:2] - pts[self.PINKY_MCP][:2])
        mcp_width = np.linalg.norm(pts[self.INDEX_MCP][:2] - pts[self.PINKY_MCP][:2])
        thumb_open = (thumb_angle > 145.0) and (thumb_to_pinky > mcp_width * 1.1)

        if not any(extended_fingers) and not thumb_open:
            return Gesture.ROCK
        if index_open and middle_open and not ring_open and not pinky_open:
            return Gesture.SCISSORS
        if all(extended_fingers) and thumb_open:
            return Gesture.PAPER

        return Gesture.UNKNOWN

    def close(self) -> None:
        self.hands.close()


# ==========================================
# 3. 상태 머신 및 승패 판정 엔진 (FSM)
# ==========================================
class GameState(Enum):
    IDLE = "WAITING"
    COUNTDOWN = "COUNTDOWN"
    RESULT = "RESULT"


@dataclass
class GameSnapshot:
    state: GameState
    status_text: str
    banner_text: str
    alert_text: str
    left_hand: Optional[HandInfo]
    right_hand: Optional[HandInfo]
    locked_left_gesture: Optional[Gesture]
    locked_right_gesture: Optional[Gesture]


class GameEngine:
    """비블로킹 타이머(time.monotonic) 기반 2인 가위바위보 상태 머신"""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.state: GameState = GameState.IDLE
        self.stable_start_time: Optional[float] = None
        self.countdown_start_time: Optional[float] = None
        self.result_start_time: Optional[float] = None

        self.banner_text: str = ""
        self.alert_text: str = ""
        self.locked_left: Optional[Gesture] = None
        self.locked_right: Optional[Gesture] = None

    def reset(self, alert_msg: str = "") -> None:
        self.state = GameState.IDLE
        self.stable_start_time = None
        self.countdown_start_time = None
        self.result_start_time = None
        self.banner_text = ""
        self.alert_text = alert_msg
        self.locked_left = None
        self.locked_right = None

    def _validate_two_hands(
        self, hands: List[HandInfo], frame_width: int
    ) -> Tuple[bool, Optional[HandInfo], Optional[HandInfo], str]:
        if len(hands) < 2:
            return False, None, None, "Show 2 hands to play"
        if len(hands) > 2:
            return False, None, None, "Too many hands detected"

        left_hand, right_hand = hands[0], hands[1]
        min_gap_px = frame_width * self.config.MIN_HAND_X_GAP_RATIO

        if (right_hand.center[0] - left_hand.center[0]) < min_gap_px:
            return False, left_hand, right_hand, "Keep distance between hands!"

        return True, left_hand, right_hand, ""

    @staticmethod
    def _judge_winner(left: Gesture, right: Gesture) -> str:
        if left == right:
            return "DRAW!"
        win_pairs = {
            (Gesture.ROCK, Gesture.SCISSORS),
            (Gesture.SCISSORS, Gesture.PAPER),
            (Gesture.PAPER, Gesture.ROCK),
        }
        return "LEFT WIN!" if (left, right) in win_pairs else "RIGHT WIN!"

    def update(self, hands: List[HandInfo], frame_width: int) -> GameSnapshot:
        now = time.monotonic()
        is_valid, left_hand, right_hand, validation_msg = self._validate_two_hands(
            hands, frame_width
        )

        if self.state == GameState.IDLE:
            if not is_valid:
                self.stable_start_time = None
                self.alert_text = validation_msg
            else:
                self.alert_text = ""
                if self.stable_start_time is None:
                    self.stable_start_time = now
                elif (now - self.stable_start_time) >= self.config.STABLE_HAND_DURATION:
                    self.state = GameState.COUNTDOWN
                    self.countdown_start_time = now

            status_text = "WAITING"

        elif self.state == GameState.COUNTDOWN:
            if not is_valid:
                self.reset(alert_msg=f"Cancelled: {validation_msg}")
                status_text = "WAITING"
            else:
                elapsed = now - (self.countdown_start_time or now)
                remaining = self.config.COUNTDOWN_SECONDS - int(elapsed)

                if remaining > 0:
                    status_text = f"COUNTDOWN: {remaining}"
                    self.banner_text = str(remaining)
                else:
                    assert left_hand is not None and right_hand is not None
                    if (
                        left_hand.gesture == Gesture.UNKNOWN
                        or right_hand.gesture == Gesture.UNKNOWN
                    ):
                        self.reset(alert_msg="Unclear gesture! Try again.")
                        status_text = "WAITING"
                    else:
                        self.locked_left = left_hand.gesture
                        self.locked_right = right_hand.gesture
                        self.banner_text = self._judge_winner(
                            self.locked_left, self.locked_right
                        )
                        self.state = GameState.RESULT
                        self.result_start_time = now
                        status_text = "RESULT"

        elif self.state == GameState.RESULT:
            status_text = "RESULT"
            if (now - (self.result_start_time or now)) >= self.config.RESULT_DISPLAY_DURATION:
                self.reset()
                status_text = "WAITING"

        return GameSnapshot(
            state=self.state,
            status_text=status_text,
            banner_text=self.banner_text,
            alert_text=self.alert_text,
            left_hand=left_hand,
            right_hand=right_hand,
            locked_left_gesture=self.locked_left,
            locked_right_gesture=self.locked_right,
        )


# ==========================================
# 4. UI 렌더링 및 메인 실행 루프
# ==========================================
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


def draw_hand_overlay(
    frame: np.ndarray,
    hand: HandInfo,
    label_prefix: str,
    color: Tuple[int, int, int],
    override_gesture: str = "",
) -> None:
    x_min, y_min, x_max, y_max = hand.bbox
    gesture_str = override_gesture if override_gesture else hand.gesture.value

    cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 2)
    cv2.circle(frame, hand.center, 6, color, -1)

    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(frame, hand.landmarks_px[start_idx], hand.landmarks_px[end_idx], color, 2)
    for pt in hand.landmarks_px:
        cv2.circle(frame, pt, 3, (255, 255, 255), -1)

    tag = f"{label_prefix}: {gesture_str}"
    cv2.putText(
        frame,
        tag,
        (x_min, max(30, y_min - 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2,
        cv2.LINE_AA,
    )


def render_hud(frame: np.ndarray, snapshot: GameSnapshot, fps: float, config: AppConfig) -> None:
    h, w = frame.shape[:2]

    # 좌측 상단 상태 및 FPS 표시
    cv2.rectangle(frame, (15, 15), (360, 95), config.COLOR_BG_OVERLAY, -1)
    cv2.putText(
        frame,
        f"STATE: {snapshot.status_text}",
        (25, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        config.COLOR_TEXT,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (25, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        config.COLOR_WIN,
        2,
        cv2.LINE_AA,
    )

    # 좌/우 플레이어 손 오버레이
    if snapshot.left_hand is not None:
        locked_l = (
            snapshot.locked_left_gesture.value
            if snapshot.state == GameState.RESULT and snapshot.locked_left_gesture
            else ""
        )
        draw_hand_overlay(frame, snapshot.left_hand, "LEFT", config.COLOR_LEFT, locked_l)

    if snapshot.right_hand is not None:
        locked_r = (
            snapshot.locked_right_gesture.value
            if snapshot.state == GameState.RESULT and snapshot.locked_right_gesture
            else ""
        )
        draw_hand_overlay(frame, snapshot.right_hand, "RIGHT", config.COLOR_RIGHT, locked_r)

    # 중앙 카운트다운 / 최종 승패 배너
    if snapshot.banner_text:
        font_scale = 3.0 if snapshot.state == GameState.COUNTDOWN else 2.2
        thickness = 6 if snapshot.state == GameState.COUNTDOWN else 5
        banner_color = (
            config.COLOR_WIN if snapshot.state == GameState.RESULT else config.COLOR_TEXT
        )
        (tw, th), _ = cv2.getTextSize(
            snapshot.banner_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )
        cx, cy = (w - tw) // 2, (h + th) // 2
        cv2.putText(
            frame,
            snapshot.banner_text,
            (cx, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            banner_color,
            thickness,
            cv2.LINE_AA,
        )

    # 하단 경고/안내 메시지
    if snapshot.alert_text:
        (aw, _), _ = cv2.getTextSize(
            snapshot.alert_text, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2
        )
        cv2.putText(
            frame,
            snapshot.alert_text,
            ((w - aw) // 2, h - 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            config.COLOR_ALERT,
            2,
            cv2.LINE_AA,
        )


def main() -> None:
    config = AppConfig()
    camera = CameraStream(config)
    classifier = HandClassifier(config)
    engine = GameEngine(config)

    prev_time = time.monotonic()
    fps = 0.0

    try:
        while True:
            ret, frame = camera.read()
            if not ret or frame is None:
                print("[ERROR] Camera stream unavailable. Exiting safely.")
                break

            curr_time = time.monotonic()
            dt = curr_time - prev_time
            prev_time = curr_time
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)

            hands = classifier.detect_and_classify(frame)
            snapshot = engine.update(hands, frame.shape[1])

            render_hud(frame, snapshot, fps, config)
            cv2.imshow("Jetson 2P Rock-Paper-Scissors", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                engine.reset(alert_msg="Manual Reset")

    finally:
        classifier.close()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()