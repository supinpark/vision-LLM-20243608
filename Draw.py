import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


USE_WEBCAM = False
MODEL_PATH = "src/models/MediaPipe/hand_landmarker.task"

PEN_RADIUS = 3
ERASER_RADIUS = 25


# 예제와 같은 손 검출
options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
    num_hands=1
)
detector = vision.HandLandmarker.create_from_options(options)


# 기존 Jetson 카메라 설정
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

drawing = None
mode = None
previous_point = None


try:
    if not cap.isOpened():
        raise RuntimeError("Camera open failed")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 기존 카메라 방향 보정
        frame = cv2.flip(frame, 1 if USE_WEBCAM else 0)
        h, w = frame.shape[:2]

        # 카메라 영상과 별도로 그림만 보관
        if drawing is None or drawing.shape != frame.shape:
            drawing = np.zeros_like(frame)
            previous_point = None

        if mode is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = detector.detect(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            )

            if result.hand_landmarks:
                hand = result.hand_landmarks[0]

                # 검지 끝 좌표
                x = int(hand[8].x * w)
                y = int(hand[8].y * h)

                x = max(0, min(w - 1, x))
                y = max(0, min(h - 1, y))
                point = (x, y)

                if mode == "DRAW":
                    color = (0, 0, 255)  # 빨간색 펜
                    radius = PEN_RADIUS
                else:
                    color = (0, 0, 0)    # 그림 레이어에서 삭제
                    radius = ERASER_RADIUS

                if previous_point is not None:
                    cv2.line(
                        drawing,
                        previous_point,
                        point,
                        color,
                        radius * 2 + 1
                    )

                cv2.circle(drawing, point, radius, color, -1)
                previous_point = point

            else:
                previous_point = None

        else:
            previous_point = None

        # 카메라 영상 위에 그려진 부분만 합성
        display = frame.copy()
        mask = np.any(drawing != 0, axis=2)
        display[mask] = drawing[mask]

        # 키 안내만 표시
        draw_state = "ON" if mode == "DRAW" else "OFF"
        erase_state = "ON" if mode == "ERASE" else "OFF"

        guide = (
            f"D: Draw [{draw_state}]   "
            f"R: Erase [{erase_state}]   Q: Quit"
        )

        # 글씨 테두리
        cv2.putText(
            display, guide, (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65, (0, 0, 0), 3
        )
        cv2.putText(
            display, guide, (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65, (255, 255, 255), 1
        )

        cv2.imshow("Finger Drawing", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("d"):
            mode = None if mode == "DRAW" else "DRAW"
            previous_point = None

        elif key == ord("r"):
            mode = None if mode == "ERASE" else "ERASE"
            previous_point = None

finally:
    cap.release()
    detector.close()
    cv2.destroyAllWindows()
