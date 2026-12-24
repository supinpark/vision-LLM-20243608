"""
air_drawing.py
Jetson 기반 실시간 허공(Air) 드로잉 시스템 (MediaPipe 검지 손가락 추적 버전)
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
    """애플리케이션 동작 상태 머신(FSM) 정의"""
    IDLE = auto()
    DRAW_PEN = auto()
    ERASER = auto()


class Config:
    """하드웨어 파이프라인, MediaPipe 임계값, 드로잉 파라미터 상수 관리"""
    # 원본 디스플레이 해상도 및 추론용 다운스케일 해상도 (Jetson FPS 최적화)
    FRAME_WIDTH: int = 1280
    FRAME_HEIGHT: int = 720
    PROC_WIDTH: int = 640
    PROC_HEIGHT: int = 360

    # 제공된 CSI 카메라 GStreamer 파이프라인 (nvarguscamerasrc)
    GSTREAMER_PIPELINE: str = (
        "nvarguscamerasrc sensor-id=0 ! "
        f"video/x-raw(memory:NVMM), width={FRAME_WIDTH}, height={FRAME_HEIGHT}, framerate=30/1 ! "
        "nvvidconv ! "
        "video/x-raw, format=BGRx ! "
        "videoconvert ! "
        "video/x-raw, format=BGR ! "
        "queue leaky=downstream max-size-buffers=1 ! "
        "appsink drop=true max-buffers=1 sync=false"
    )

    # 카메라 화면 반전 설정 (0: 상하 반전, -1: 상하+좌우 거울 반전)
    FLIP_CODE: int = -1

    # MediaPipe Hands 추론 설정 (Jetson 경량화 설정)
    MP_MAX_NUM_HANDS: int = 1
    MP_MODEL_COMPLEXITY: int = 0          # 0: Lite 모델 (Jetson 실시간 FPS 확보용)
    MP_MIN_DETECTION_CONF: float = 0.6
    MP_MIN_TRACKING_CONF: float = 0.6
    INDEX_FINGER_TIP_ID: int = 8          # MediaPipe 검지 손가락 끝 랜드마크 인덱스

    # 좌표 스무딩(EMA) 및 이상치 방어 임계값
    EMA_ALPHA: float = 0.50               # 0~1 사이 (낮을수록 부드럽고, 높을수록 반응 빠름)
    MIN_MOVE_DIST: float = 3.0            # 미세 떨림 무시 임계값 (px)
    MAX_JUMP_DIST: float = 180.0          # 단일 프레임 내 비정상 좌표 튐(Outlier) 무시 임계값 (px)

    # 드로잉 및 지우개 설정
    PEN_COLOR: Tuple[int, int, int] = (0, 0, 0)  # 검은색 잉크
    PEN_THICKNESS: int = 6
    ERASER_RADIUS: int = 32

    # UI 및 카메라 재연결 설정
    WINDOW_NAME: str = "Jetson Air Drawing System (Index Finger)"
    MAX_READ_RETRIES: int = 10


class CameraStream:
    """Jetson CSI 카메라 GStreamer 스트림 관리 및 오류 복구 클래스"""

    def __init__(self, pipeline: str, flip_code: int) -> None:
        self.pipeline: str = pipeline
        self.flip_code: int = flip_code
        self.cap: Optional[cv2.VideoCapture] = None
        self._open_stream()

    def _open_stream(self) -> None:
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(self.pipeline, cv2.CAP_GSTREAMER)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """프레임을 읽고 설정된 반전 코드로 좌표계를 보정합니다."""
        if self.cap is None or not self.cap.isOpened():
            return False, None

        ret, frame = self.cap.read()
        if not ret or frame is None:
            return False, None

        corrected_frame = cv2.flip(frame, self.flip_code)
        return True, corrected_frame

    def reconnect(self) -> bool:
        """스트림 오류 시 크래시 대신 파이프라인 재연결을 시도합니다."""
        print("[WARN] 카메라 프레임 수신 실패. 스트림 재연결을 시도합니다...")
        self._open_stream()
        return self.cap is not None and self.cap.isOpened()

    def release(self) -> None:
        """GStreamer 하드웨어 리소스를 안전하게 해제합니다."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class IndexFingerTracker:
    """MediaPipe Hands 기반 실시간 검지 손가락 끝(Landmark #8) 추적기"""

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
        """손 유실 시 이전 좌표 히스토리를 초기화합니다."""
        self.smoothed_pos = None

    def detect(self, frame: np.ndarray) -> Optional[Tuple[int, int]]:
        """
        다운스케일(640x360) RGB 프레임에서 검지 끝(8번 관절) 정규화 좌표를 추출한 뒤
        원본(1280x720) 픽셀 좌표로 변환 및 스무딩하여 반환합니다.
        """
        # 1. 연산 최적화를 위한 리사이즈 및 RGB 변환 (MediaPipe 필수 입력 포맷)
        small_frame = cv2.resize(
            frame, (Config.PROC_WIDTH, Config.PROC_HEIGHT), interpolation=cv2.INTER_LINEAR
        )
        rgb_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False  # 메모리 복사 방지로 추론 속도 향상

        results = self.hands.process(rgb_frame)

        # 2. 손 미검출 시 필터 초기화
        if not results.multi_hand_landmarks:
            self.reset_filter()
            return None

        # 첫 번째 검출된 손의 검지 끝(8번 랜드마크) 추출
        hand_landmarks = results.multi_hand_landmarks[0]
        index_tip = hand_landmarks.landmark[Config.INDEX_FINGER_TIP_ID]

        # 정규화 좌표(0.0 ~ 1.0)를 원본 해상도(1280x720) 좌표계로 투영
        raw_x = index_tip.x * Config.FRAME_WIDTH
        raw_y = index_tip.y * Config.FRAME_HEIGHT

        # 화면 경계 클램핑
        raw_x = float(np.clip(raw_x, 0, Config.FRAME_WIDTH - 1))
        raw_y = float(np.clip(raw_y, 0, Config.FRAME_HEIGHT - 1))

        # 3. 지수 이동 평균(EMA) 스무딩 필터 적용
        if self.smoothed_pos is None:
            self.smoothed_pos = (raw_x, raw_y)
        else:
            prev_x, prev_y = self.smoothed_pos
            alpha = Config.EMA_ALPHA
            curr_x = alpha * raw_x + (1.0 - alpha) * prev_x
            curr_y = alpha * raw_y + (1.0 - alpha) * prev_y
            self.smoothed_pos = (curr_x, curr_y)

        return (int(round(self.smoothed_pos[0])), int(round(self.smoothed_pos[1])))

    def release(self) -> None:
        """MediaPipe 그래프 리소스 해제"""
        self.hands.close()


class DrawingCanvas:
    """고정 크기 NumPy 버퍼 및 비트 마스크 기반 고속 드로잉 캔버스"""

    def __init__(self, width: int, height: int) -> None:
        self.width: int = width
        self.height: int = height
        self.canvas: np.ndarray = np.full((height, width, 3), 255, dtype=np.uint8)
        self.ink_mask: np.ndarray = np.zeros((height, width), dtype=np.uint8)
        self.prev_point: Optional[Tuple[int, int]] = None

    def break_stroke(self) -> None:
        """획 끊김 처리 (모드 변경 또는 손 화면 이탈 시 호출)"""
        self.prev_point = None

    def clear_all(self) -> None:
        """전체 캔버스 초기화"""
        self.canvas.fill(255)
        self.ink_mask.fill(0)
        self.break_stroke()

    def draw_stroke(self, current_point: Optional[Tuple[int, int]]) -> None:
        """검은색 펜 궤적을 캔버스 버퍼에 누적 렌더링합니다."""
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
        """지정된 좌표 반경만큼 기존 궤적을 지웁니다."""
        self.break_stroke()
        if center is None:
            return

        cv2.circle(self.canvas, center, Config.ERASER_RADIUS, (255, 255, 255), -1)
        cv2.circle(self.ink_mask, center, Config.ERASER_RADIUS, 0, -1)

    def composite(self, camera_frame: np.ndarray) -> np.ndarray:
        """실시간 카메라 프레임 위에 검은색 잉크 궤적을 고속 비트 연산으로 합성합니다."""
        inv_mask = cv2.bitwise_not(self.ink_mask)
        bg = cv2.bitwise_and(camera_frame, camera_frame, mask=inv_mask)
        fg = cv2.bitwise_and(self.canvas, self.canvas, mask=self.ink_mask)
        return cv2.add(bg, fg)


class AppController:
    """상태 머신(FSM), 입력 이벤트, HUD 렌더링을 총괄하는 메인 컨트롤러"""

    def __init__(self) -> None:
        self.camera = CameraStream(Config.GSTREAMER_PIPELINE, Config.FLIP_CODE)
        self.tracker = IndexFingerTracker()
        self.canvas = DrawingCanvas(Config.FRAME_WIDTH, Config.FRAME_HEIGHT)
        self.mode: AppMode = AppMode.IDLE
        self.prev_time: float = time.monotonic()
        self.fps: float = 0.0

    def _update_fps(self) -> None:
        now = time.monotonic()
        dt = now - self.prev_time
        self.prev_time = now
        if dt > 0:
            instant_fps = 1.0 / dt
            self.fps = 0.9 * self.fps + 0.1 * instant_fps if self.fps > 0 else instant_fps

    def _handle_key_input(self, key: int) -> bool:
        """키보드 입력에 따른 상태 머신 전이. False 반환 시 종료."""
        if key == ord("q"):
            return False
        elif key == ord("p"):
            if self.mode != AppMode.DRAW_PEN:
                self.mode = AppMode.DRAW_PEN
                self.canvas.break_stroke()
        elif key == ord("e"):
            if self.mode != AppMode.ERASER:
                self.mode = AppMode.ERASER
                self.canvas.break_stroke()
        elif key == ord("c"):
            self.canvas.clear_all()
        return True

    def _render_cursor(self, frame: np.ndarray, pos: Optional[Tuple[int, int]]) -> None:
        """현재 상태에 맞는 검지 끝 포인터 커서를 오버레이합니다."""
        if pos is None:
            return

        if self.mode == AppMode.IDLE:
            cv2.circle(frame, pos, 8, (180, 180, 180), 2, lineType=cv2.LINE_AA)
            cv2.circle(frame, pos, 2, (255, 255, 255), -1)
        elif self.mode == AppMode.DRAW_PEN:
            cv2.circle(frame, pos, Config.PEN_THICKNESS, Config.PEN_COLOR, -1, lineType=cv2.LINE_AA)
            cv2.circle(frame, pos, Config.PEN_THICKNESS + 2, (255, 255, 255), 1, lineType=cv2.LINE_AA)
        elif self.mode == AppMode.ERASER:
            cv2.circle(frame, pos, Config.ERASER_RADIUS, (255, 255, 255), -1)
            cv2.circle(frame, pos, Config.ERASER_RADIUS, (0, 0, 255), 2, lineType=cv2.LINE_AA)

    def _render_hud(self, frame: np.ndarray, hand_detected: bool) -> None:
        """좌측 상단 상태 배너, FPS, 단축키 가이드를 렌더링합니다."""
        overlay = frame.copy()
        cv2.rectangle(overlay, (15, 15), (490, 115), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        if self.mode == AppMode.IDLE:
            mode_text = "MODE: IDLE (Hover)"
            mode_color = (200, 200, 200)
        elif self.mode == AppMode.DRAW_PEN:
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
            f"FPS: {self.fps:.1f}  |  {track_status}",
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

    def run(self) -> None:
        """비블로킹 메인 실행 루프"""
        retry_count = 0

        try:
            while True:
                ret, frame = self.camera.read()
                if not ret or frame is None:
                    retry_count += 1
                    if retry_count > Config.MAX_READ_RETRIES or not self.camera.reconnect():
                        print("[ERROR] 카메라 스트림 복구 한도 초과. 안전하게 종료합니다.")
                        break
                    continue
                retry_count = 0

                # 1. 검지 손가락 끝 위치 추적
                finger_pos = self.tracker.detect(frame)

                # 2. 현재 상태(FSM)에 따른 캔버스 업데이트
                if self.mode == AppMode.DRAW_PEN:
                    self.canvas.draw_stroke(finger_pos)
                elif self.mode == AppMode.ERASER:
                    self.canvas.erase_at(finger_pos)
                else:
                    self.canvas.break_stroke()

                # 3. 캔버스 합성 및 UI(커서, HUD) 렌더링
                output_frame = self.canvas.composite(frame)
                self._render_cursor(output_frame, finger_pos)
                self._update_fps()
                self._render_hud(output_frame, finger_pos is not None)

                cv2.imshow(Config.WINDOW_NAME, output_frame)

                # 4. 키보드 인터럽트 처리
                key = cv2.waitKey(1) & 0xFF
                if key != 255 and not self._handle_key_input(key):
                    break

        finally:
            self.tracker.release()
            self.camera.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    app = AppController()
    app.run()