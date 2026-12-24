import cv2
import numpy as np
import mediapipe as mp
import time
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

USE_WEBCAM = False
MOVES = {0: "Rock", 2: "Scissors", 5: "Paper"}

# 펼친 손가락 개수 계산
def calculate_angle(p1, p2, p3):
    v1 = np.array([p1.x - p2.x, p1.y - p2.y, p1.z - p2.z])
    v2 = np.array([p3.x - p2.x, p3.y - p2.y, p3.z - p2.z])

    magnitude1 = np.linalg.norm(v1)
    magnitude2 = np.linalg.norm(v2)

    if magnitude1 == 0 or magnitude2 == 0:
        return 0.0

    cosine = np.dot(v1, v2) / (magnitude1 * magnitude2)
    cosine = np.clip(cosine, -1.0, 1.0)

    return np.degrees(np.arccos(cosine))

def count_fingers(hand):
    finger_points = (
        (1, 2, 3),      # 엄지
        (5, 6, 7),      # 검지
        (9, 10, 11),    # 중지
        (13, 14, 15),   # 약지
        (17, 18, 19),   # 소지
    )

    count = 0

    for a, b, c in finger_points:
        angle = calculate_angle(hand[a], hand[b], hand[c])

        if angle >= 160:
            count += 1

    return count

# 손가락 개수로 승패 판정
def get_winner(p1, p2):
    if p1 not in MOVES or p2 not in MOVES:
        return "Invalid hand! Press R"

    if p1 == p2:
        return "Draw!"

    if (p1, p2) in ((0, 2), (2, 5), (5, 0)):
        return "Player 1 Wins!"

    return "Player 2 Wins!"

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path="src/models/MediaPipe/hand_landmarker.task"
    ),
    num_hands=2
)

detector = vision.HandLandmarker.create_from_options(options)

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

state = "READY"
ready_since = None
started_at = 0
final_counts = [None, None]
message = "Both players: hold Rock"

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1 if USE_WEBCAM else 0)
    h, w = frame.shape[:2]

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = detector.detect(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    )

    # 화면 왼쪽: Player 1 / 오른쪽: Player 2
    hands = [[], []]

    for hand in result.hand_landmarks:
        player = 0 if hand[0].x < 0.5 else 1
        hands[player].append(count_fingers(hand))

    # 각 영역에 손이 하나씩 있어야 정상 인식
    counts = [
        hand[0] if len(hand) == 1 else None
        for hand in hands
    ]

    now = time.monotonic()

    if state == "READY":
        message = "Both players: hold Rock"

        # 둘 다 주먹을 0.7초 유지하면 시작
        if counts == [0, 0]:
            if ready_since is None:
                ready_since = now

            if now - ready_since >= 0.7:
                state = "COUNTDOWN"
                started_at = now
                message = "3"
        else:
            ready_since = None

    elif state == "COUNTDOWN":
        elapsed = now - started_at

        if elapsed < 3:
            message = str(3 - int(elapsed))
        elif elapsed < 3.5:
            message = "GO! Hold your gesture"
        else:
            # 같은 프레임에서 두 사람의 결과를 확정
            final_counts = counts.copy()
            message = get_winner(*final_counts)
            state = "RESULT"

    # 중앙 구분선
    cv2.line(
        frame, (w // 2, 0), (w // 2, h),
        (255, 255, 255), 2
    )

    # 결과가 나오면 손을 바꿔도 판정은 고정
    shown = final_counts if state == "RESULT" else counts

    for i, count in enumerate(shown):
        x = 15 if i == 0 else w // 2 + 15
        name = MOVES.get(count, "Unknown")
        number = "?" if count is None else str(count)

        cv2.putText(
            frame, f"Player {i + 1}: {name} ({number})",
            (x, 35), cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (0, 255, 255), 2
        )

    cv2.rectangle(
        frame, (0, h - 75), (w, h), (30, 30, 30), -1
    )
    cv2.putText(
        frame, message, (15, h - 45),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
    )
    cv2.putText(
        frame, "R: Restart / Q: Quit", (15, h - 15),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1
    )

    connections = vision.HandLandmarksConnections.HAND_CONNECTIONS    
    finger_tips = (4, 8, 12, 16, 20)  # 손가락 끝 landmark의 index


        # 탐지 결과의 각 손마다 선과 점 그리기
    for hand in result.hand_landmarks:
        h, w = frame.shape[:2]  # 프레임 높이와 너비
        points = [(int(p.x * w), int(p.y * h)) for p in hand]  # 프레임 높이와 너비 길이 기준 각 landmark 좌표

        # landmark를 연결하는 선 (skeleton) 그리기
        for c in connections:
            cv2.line(frame, points[c.start], points[c.end], (0, 255, 0), 2)

        # 각 관절 (landmark)에 점 그리기 (손가락 끝은 빨간 점, 그 외에는 파란 점)
        for i, point in enumerate(points):
            color = (0, 0, 255) if i in finger_tips else (255, 0, 0)
            cv2.circle(frame, point, 6 if i in finger_tips else 4, color, -1)

    cv2.imshow("Rock Paper Scissors", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break
    elif key == ord("r"):
        state = "READY"
        ready_since = None
        final_counts = [None, None]

