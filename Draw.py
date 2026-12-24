import cv2
import pygame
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


# 예제와 같은 MediaPipe 손 검출
options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
    num_hands=1
)
detector = vision.HandLandmarker.create_from_options(options)


# 예제의 Jetson 카메라 설정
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

    # 그림을 보여줄 창
    pygame.display.init()
    pygame.font.init()

    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Finger Drawing")
    pygame.key.stop_text_input()
    pygame.mouse.set_visible(False)

    # 그림을 저장하는 흰 도화지
    canvas = pygame.Surface((WIDTH, HEIGHT))
    canvas.fill(WHITE)

    font = pygame.font.Font(None, 26)
    guide = font.render(
        "Hold D: Draw   |   Hold R: Erase   |   Q: Quit",
        True, (90, 90, 90), WHITE
    )

    clock = pygame.time.Clock()
    previous_point = None
    previous_mode = None
    running = True

    while running:
        ret, frame = cap.read()
        if not ret:
            break

        # 웹캠은 좌우 반전 / Jetson은 기존 예제처럼 상하 반전
        frame = cv2.flip(frame, 1 if USE_WEBCAM else 0)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        result = detector.detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        )

        # 키를 새로 누르거나 놓으면 이전 선과 연결하지 않음
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type in (pygame.KEYDOWN, pygame.KEYUP):
                if event.key in (pygame.K_d, pygame.K_r):
                    previous_point = None

        if not running:
            break

        keys = pygame.key.get_pressed()

        if keys[pygame.K_q]:
            break

        mode = None

        # 그림 창이 선택되어 있을 때만 키 입력 사용
        if pygame.key.get_focused():
            if keys[pygame.K_r]:
                mode = "ERASE"
            elif keys[pygame.K_d]:
                mode = "DRAW"

        if mode is not None and result.hand_landmarks:
            hand = result.hand_landmarks[0]

            # 8번 랜드마크 = 검지 끝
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

            # 이전 위치와 연결해서 빠르게 움직여도 끊기지 않게 처리
            if previous_point is not None and mode == previous_mode:
                pygame.draw.line(
                    canvas, color,
                    previous_point, point,
                    radius * 2 + 1
                )

            pygame.draw.circle(canvas, color, point, radius)

            previous_point = point
            previous_mode = mode

        else:
            # 키를 놓거나 손이 사라지면 선 연결 중단
            previous_point = None
            previous_mode = None

        # 카메라 영상과 관절선 없이 그림과 안내만 표시
        screen.blit(canvas, (0, 0))
        screen.blit(guide, (15, 15))
        pygame.display.flip()

        clock.tick(30)

finally:
    cap.release()
    detector.close()
    pygame.quit()
