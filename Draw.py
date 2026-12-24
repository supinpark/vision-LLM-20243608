import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# 설정
USE_WEBCAM = False
MODEL_PATH = "src/models/MediaPipe/hand_landmarker.task"

WIDTH, HEIGHT = 960, 540
PEN_RADIUS = 3
ERASER_RADIUS = 25

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


# 손 검출 설정
options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
    num_hands=1
)
detector = vision.HandLandmarker.create_from_options(options)


# 기존 예제의 Jetson 카메라 설정
pipeline = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
    "nvvidconv ! video/x-raw, format=BGRx ! "
    "videoconvert ! video/x-raw, format=BGR ! "
    "queue leaky=downstream max-size-buffers=1 ! "
    "appsink drop=true max-buffers=1 sync=false"
)

cap = (
    cv2.VideoCapture(0)
    if USE_WEBCAM
    else cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
)


try:
    if not cap.isOpened():
        raise RuntimeError("Camera open failed")

    # 그림을 보관하는 흰 도화지
    canvas = np.full((HEIGHT, WIDTH, 3), 255, dtype=np.uint8)

    mode = None
    previous_point = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 웹캠은 좌우 반전 / Jetson은 기존 예제처럼 상하 반전
        frame = cv2.flip(frame, 1 if USE_WEBCAM else 0)

        # 그리기 또는 지우개가 켜져 있을 때만 손 검출
        if mode is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = detector.detect(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            )

            if result.hand_landmarks:
                hand = result.hand_landmarks[0]

                # 검지 끝: 8번 랜드마크
                x = int(hand[8].x * WIDTH)
                y = int(hand[8].y * HEIGHT)

                x = max(0, min(WIDTH - 1, x))
                y = max(0, min(HEIGHT - 1, y))
                point = (x, y)

                if mode == "DRAW":
                    color = BLACK
                    radius = PEN_RADIUS
                else:
                    color = WHITE
                    radius = ERASER_RADIUS

                # 이전 위치와 현재 위치를 연결
                if previous_point is not None:
                    cv2.line(
                        canvas,
                        previous_point,
                        point,
                        color,
                        radius * 2 + 1
                    )

                cv2.circle(canvas, point, radius, color, -1)
                previous_point = point

            else:
                # 손이 사라졌다가 다시 나타나면 선을 새로 시작
                previous_point = None

        else:
            previous_point = None

        # 안내 글씨는 그림과 별도로 표시
        display = canvas.copy()

        draw_state = "ON" if mode == "DRAW" else "OFF"
        erase_state = "ON" if mode == "ERASE" else "OFF"

        guide = (
            f"D: Draw [{draw_state}]   "
            f"R: Erase [{erase_state}]   Q: Quit"
        )

        cv2.rectangle(display, (0, 0), (WIDTH, 42), WHITE, -1)
        cv2.putText(
            display, guide, (15, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65, (90, 90, 90), 1
        )

        cv2.imshow("Finger Drawing", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("d"):
            # 그리기 ON / OFF
            mode = None if mode == "DRAW" else "DRAW"
            previous_point = None

        elif key == ord("r"):
            # 지우개 ON / OFF
            mode = None if mode == "ERASE" else "ERASE"
            previous_point = None

finally:
    cap.release()
    detector.close()
    cv2.destroyAllWindows()
