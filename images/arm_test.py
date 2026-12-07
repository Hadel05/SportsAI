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
SMOOTH_FRAMES = 8

# 오른손/왼손이 반대로 나오면 True 로 바꿔보세요
SWAP_LR = False

DBG = ""   # 화면에 보여줄 확인용 숫자

ARM_NAMES = {
    "r_up": "오른손 들기", "l_up": "왼손 들기", "both_up": "양손 들기 (만세)",
    "t": "양팔 벌리기", "head": "손 머리 위로 모으기", "shoulder": "양손 어깨 짚기",
    "clap": "박수", "x": "팔 X자 교차", "r_side": "오른팔 옆으로 뻗기",
    "l_side": "왼팔 옆으로 뻗기", "down": "팔 내림", "none": "인식 안 됨",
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

def classify_arm(lms, W, H, vis_min=0.1):
    """화면을 거울처럼 뒤집은 영상 기준이라 사용자의 오른쪽 = 모델의 '왼쪽'(11, 15) 이에요."""
    global DBG
    R_SH, L_SH, R_WR, L_WR = (11, 12, 15, 16) if not SWAP_LR else (12, 11, 16, 15)

    def P(i):
        return (lms[i].x * W, lms[i].y * H)

    for i in (0, R_SH, L_SH, R_WR, L_WR):
        if getattr(lms[i], "visibility", 1.0) < vis_min:
            return "none"
    nose = P(0)
    rs, ls = P(R_SH), P(L_SH)
    rw, lw = P(R_WR), P(L_WR)
    sw = max(1.0, float(np.hypot(rs[0] - ls[0], rs[1] - ls[1])))   # 어깨너비 = 기준 길이
    d = lambda a, b: float(np.hypot(a[0] - b[0], a[1] - b[1]))
    DBG = f"두 손목 거리/어깨너비 = {d(rw, lw) / sw:.2f}"

    r_up = rw[1] < rs[1] - 0.3 * sw
    l_up = lw[1] < ls[1] - 0.3 * sw
    r_level = abs(rw[1] - rs[1]) < 0.45 * sw
    l_level = abs(lw[1] - ls[1]) < 0.45 * sw
    r_far = abs(rw[0] - rs[0]) > 1.0 * sw
    l_far = abs(lw[0] - ls[0]) > 1.0 * sw
    r_below = rw[1] > rs[1] + 0.6 * sw
    l_below = lw[1] > ls[1] + 0.6 * sw

    if rw[1] < nose[1] and lw[1] < nose[1] and d(rw, lw) < 0.8 * sw:
        return "head"
    if r_up and l_up:
        return "both_up"
    if r_up and not l_up:
        return "r_up"
    if l_up and not r_up:
        return "l_up"
    if r_level and l_level and r_far and l_far:
        return "t"
    if r_level and r_far and l_below:
        return "r_side"
    if l_level and l_far and r_below:
        return "l_side"
    if d(rw, lw) < 0.6 * sw and rw[1] > nose[1] and lw[1] > nose[1] \
            and rw[1] < rs[1] + 2.0 * sw:
        return "clap"
    if d(rw, ls) < 0.7 * sw and d(lw, rs) < 0.7 * sw and d(rw, lw) > 0.6 * sw:
        return "x"
    if d(rw, rs) < 0.6 * sw and d(lw, ls) < 0.6 * sw and d(rw, lw) > 0.8 * sw:
        return "shoulder"
    if r_below and l_below:
        return "down"
    return "none"

options = vision.PoseLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="pose_landmarker_lite.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1,
    min_pose_detection_confidence=0.4,
    min_pose_presence_confidence=0.4,
    min_tracking_confidence=0.4,
)
landmarker = vision.PoseLandmarker.create_from_options(options)

cap = open_camera()
if cap is None:
    print("카메라 영상을 찾지 못했어요.")
    raise SystemExit

cv2.namedWindow("Arm Test", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Arm Test", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

history = deque(maxlen=SMOOTH_FRAMES)
timestamp = 0
LINKS = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]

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

    key = "none"
    if result.pose_landmarks:
        lms = result.pose_landmarks[0]
        key = classify_arm(lms, W, H)
        pts = {i: (int(lms[i].x * W), int(lms[i].y * H)) for i in (0, 11, 12, 13, 14, 15, 16)}
        for a, b in LINKS:
            cv2.line(frame, pts[a], pts[b], (0, 200, 0), 3)
        for i in (0, 11, 12, 13, 14, 15, 16):
            cv2.circle(frame, pts[i], 8, (0, 255, 255), -1)
            
    history.append(key)
    label = Counter(history).most_common(1)[0][0]

    cv2.rectangle(frame, (0, 0), (W, 100), (0, 0, 0), -1)
    frame = draw_text(frame, "동작: " + ARM_NAMES[label], (20, 15), size=60, color=(0, 255, 255))
    frame = draw_text(frame, "q: 종료 / 상체와 두 손목이 화면에 다 보이게 앉아주세요",
                      (20, 495), size=24, color=(200, 200, 200))
    frame = draw_text(frame, DBG, (20, 455), size=26, color=(255, 255, 0))

    cv2.imshow("Arm Test", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()