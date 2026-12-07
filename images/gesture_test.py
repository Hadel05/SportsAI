import time
from collections import deque, Counter
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw, ImageFont

FONT_PATH = "C:/Windows/Fonts/malgun.ttf"
W, H = 960, 540

# ----- 조절 가능한 민감도 (인식이 이상하면 이 숫자들을 바꿔보세요) -----
EXT_RATIO = 1.1      # 클수록 손가락을 "확실히 펴야" 펴진 걸로 봐요
THUMB_RATIO = 1.15   # 엄지 판정 기준
SMOOTH_FRAMES = 8    # 최근 몇 프레임의 다수결로 결과를 정할지

NAMES = {
    "fist": "주먹", "one": "검지 하나", "peace": "브이", "palm": "보",
    "thumbs_up": "엄지척", "thumbs_down": "엄지 아래로", "phone": "전화 모양",
    "both_fist": "양손 주먹", "both_palm": "양손 보", "mixed": "양손 다른 모양",
    "none": "인식 안 됨",
}

def draw_text(img, text, pos, size=40, color=(255, 255, 255), center=False):
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    font = ImageFont.truetype(FONT_PATH, size)
    x, y = pos
    if center:
        box = draw.textbbox((0, 0), text, font=font)
        x = x - (box[2] - box[0]) // 2
    draw.text((x, y), text, font=font, fill=(color[2], color[1], color[0]))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

def open_camera():
    for index in (0, 1):
        for backend in (cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY):
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                cap.release()
                continue
            ok = False
            for _ in range(15):
                ok, frame = cap.read()
                time.sleep(0.03)
            if ok and frame is not None and frame.mean() > 5:
                print(f"카메라 연결 성공 (번호 {index}, 방식 {backend})")
                return cap
            cap.release()
    return None

def dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))

# ----- 손 한 개의 손가락 상태 계산 -----
def finger_states(pts):
    """[엄지, 검지, 중지, 약지, 새끼] 가 펴졌으면 True"""
    wrist = pts[0]
    thumb = dist(pts[4], pts[17]) > dist(pts[3], pts[17]) * THUMB_RATIO
    others = []
    for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
        others.append(dist(pts[tip], wrist) > dist(pts[pip], wrist) * EXT_RATIO)
    return [thumb] + others

def classify_one(pts):
    t, i, m, r, p = finger_states(pts)
    four = i and m and r and p
    if four:
        return "palm"                       # 엄지는 상관없이 보
    if not (i or m or r or p):
        if not t:
            return "fist"
        # 엄지만 펴짐 -> 위/아래 구분
        if pts[4][1] < pts[2][1] - 15:
            return "thumbs_up"
        if pts[4][1] > pts[2][1] + 15:
            return "thumbs_down"
        return "none"
    if i and not (m or r or p):
        return "one"                        # 엄지는 상관없이 검지 하나
    if i and m and not (r or p):
        return "peace"
    if t and p and not (i or m or r):
        return "phone"
    return "none"

def classify(hands_pts):
    if len(hands_pts) == 0:
        return "none"
    if len(hands_pts) == 1:
        return classify_one(hands_pts[0])
    a, b = classify_one(hands_pts[0]), classify_one(hands_pts[1])
    pair = sorted([a, b])
    if pair == ["fist", "fist"]:
        return "both_fist"
    if pair == ["palm", "palm"]:
        return "both_palm"
    if pair == ["fist", "palm"]:
        return "mixed"
    return "none"

# ----- 손 인식 모델 (손 2개까지) -----
options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.4,
    min_hand_presence_confidence=0.4,
    min_tracking_confidence=0.4,
)
landmarker = vision.HandLandmarker.create_from_options(options)

cap = open_camera()
if cap is None:
    print("카메라 영상을 찾지 못했어요.")
    raise SystemExit

cv2.namedWindow("Gesture Test", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Gesture Test", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

history = deque(maxlen=SMOOTH_FRAMES)
timestamp = 0

while True:
    ok, frame = cap.read()
    if not ok:
        print("카메라 프레임 읽기 실패")
        break

    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (W, H))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    timestamp += 33
    result = landmarker.detect_for_video(mp_image, timestamp)

    hands_pts = []
    for lm_list in result.hand_landmarks:
        pts = [(lm.x * W, lm.y * H) for lm in lm_list]
        hands_pts.append(pts)
        for (x, y) in pts:
            cv2.circle(frame, (int(x), int(y)), 5, (0, 255, 0), -1)

    history.append(classify(hands_pts))
    label = Counter(history).most_common(1)[0][0]

    cv2.rectangle(frame, (0, 0), (W, 110), (0, 0, 0), -1)
    frame = draw_text(frame, "동작: " + NAMES[label], (20, 15), size=60,
                      color=(0, 255, 255))

    # 확인용: 손가락 상태 (O=펴짐, X=접힘)
    if hands_pts:
        st = finger_states(hands_pts[0])
        txt = "  ".join(f"{n}:{'O' if s else 'X'}"
                         for n, s in zip(["엄지", "검지", "중지", "약지", "새끼"], st))
        frame = draw_text(frame, txt, (20, 490), size=28, color=(255, 255, 255))
    frame = draw_text(frame, f"손 {len(hands_pts)}개 / q: 종료", (700, 490), size=26,
                      color=(200, 200, 200))

    cv2.imshow("Gesture Test", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()