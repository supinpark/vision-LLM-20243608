import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


USE_WEBCAM = False
MODEL_PATH = "src/models/MediaPipe/hand_landmarker.task"

PEN_RADIUS = 3
ERASER_RADIUS = 25

TIP_RADIUS = 8
TIP_COLOR = (0, 0, 0)


# 손 검출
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

mode = None
previous_point = None
ink_mask = None


while True:
    _, frame = cap.read()

    frame = cv2.flip(frame, 1 if USE_WEBCAM else 0)
    h, w = frame.shape[:2]

    # 0 = 투명 / 255 = 그림이 있는 부분
    if ink_mask is None:
        ink_mask = np.zeros((h, w), dtype=np.uint8)

    # 점을 항상 표시하기 위해 손 검출은 계속 실행
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = detector.detect(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    )

    point = None

    if result.hand_landmarks:
        tip = result.hand_landmarks[0][8]  # 검지 끝

        x = max(0, min(w - 1, int(tip.x * w)))
        y = max(0, min(h - 1, int(tip.y * h)))
        point = (x, y)

    # 그리기 또는 지우기
    if point is not None and mode is not None:
        if mode == "DRAW":
            value = 255
            radius = PEN_RADIUS
        else:
            value = 0
            radius = ERASER_RADIUS

        if previous_point is not None:
            cv2.line(
                ink_mask,
                previous_point,
                point,
                value,
                radius * 2 + 1
            )

        cv2.circle(ink_mask, point, radius, value, -1)
        previous_point = point

    else:
        previous_point = None

    # 카메라 영상 위에 검정 그림 표시
    frame[ink_mask > 0] = (0, 0, 0)

    # 검지 끝 표시: 그림 마스크가 아닌 영상에만 그리기
    if point is not None:
        cv2.circle(frame, point, TIP_RADIUS, TIP_COLOR, -1)

    draw_state = "ON" if mode == "DRAW" else "OFF"
    erase_state = "ON" if mode == "ERASE" else "OFF"

    guide = (
    f"D: Draw [{draw_state}] | "
    f"R: Erase [{erase_state}] | "
    "C: Clear | Q: Quit"
    )

    cv2.putText(
        frame, guide, (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (0, 0, 0), 3
    )
    cv2.putText(
        frame, guide, (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (255, 255, 255), 1
    )

    cv2.imshow("Finger Drawing", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    elif key == ord("d"):
        mode = None if mode == "DRAW" else "DRAW"
        previous_point = None

    elif key == ord("r"):
        mode = None if mode == "ERASE" else "ERASE"
        previous_point = None
    
    elif key == ord("c"):
        ink_mask.fill(0)       # 그림 전체를 투명하게 지우기
        previous_point = None
        mode = None

cap.release()
detector.close()
cv2.destroyAllWindows()
