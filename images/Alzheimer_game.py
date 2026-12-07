import time
import random
from collections import deque, Counter
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw, ImageFont

# ================= 설정 =================
HOLD_SECONDS = 2.0        # 버튼을 가리키는 시간
FONT_PATH = "C:/Windows/Fonts/malgun.ttf"
WIN_W, WIN_H = 960, 540
SHOW_SECONDS = 3.0        # 동작 보여주는 시간 (동작당)
TIME_LIMIT = 20           # 한 동작을 못 맞추면 게임오버까지 걸리는 시간(초)
HOLD_MOTION = 1.0         # 동작을 유지해야 정답이 되는 시간(초)
COUNTDOWN_FROM = 3
MAX_MOTIONS = 10          # 한 레벨 최대 동작 수
IMG_HEIGHT = 260          # 동작 이미지 높이

EXT_RATIO = 1.1           # 손가락 판정 기준 (인식 조절용)
THUMB_RATIO = 1.15
SMOOTH_FRAMES = 8

LEVEL_CONFIG = {
    "쉬움":   {"start_count": 3, "desc": "손 동작만 사용해요"},
    "보통":   {"start_count": 4, "desc": "한 손과 두 손 동작을 사용해요"},
    "어려움": {"start_count": 5, "desc": "한 손과 두 손 동작을 사용해요"},
}

ONE_HAND = ["fist", "one", "peace", "palm", "thumbs_up", "thumbs_down", "phone"]
TWO_HAND = ["both_fist", "both_palm", "mixed"]
POOL = {
    "쉬움": ONE_HAND,
    "보통": ONE_HAND + TWO_HAND,
    "어려움": ONE_HAND + TWO_HAND,    # 하체 동작은 나중에 추가
}

NAMES = {
    "fist": "주먹", "one": "검지 하나", "peace": "브이", "palm": "보",
    "thumbs_up": "엄지척", "thumbs_down": "엄지 아래로", "phone": "전화 모양",
    "both_fist": "양손 주먹", "both_palm": "양손 보", "mixed": "양손 다른 모양",
    "none": "인식 안 됨",
}

MENU_BUTTONS = [
    ("쉬움",   80, 200, 320, 360),
    ("보통",  360, 200, 600, 360),
    ("어려움", 640, 200, 880, 360),
]
START_BUTTON = ("시작", 360, 330, 600, 440)
HOME_BUTTON = ("처음으로", 360, 330, 600, 440)

# ================= 도구 함수 =================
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

def draw_button(frame, name, x1, y1, x2, y2, is_hover, progress, text_size=60):
    color = (80, 160, 80) if is_hover else (90, 90, 90)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 3)
    if is_hover:
        bar_w = int((x2 - x1) * progress)
        cv2.rectangle(frame, (x1, y2 - 15), (x1 + bar_w, y2), (0, 220, 255), -1)
    return draw_text(frame, name, ((x1 + x2) // 2, y1 + (y2 - y1) // 2 - text_size // 2 - 5),
                     size=text_size, center=True)

def point_in(p, x1, y1, x2, y2):
    return p is not None and x1 <= p[0] <= x2 and y1 <= p[1] <= y2

# ---------- 이미지 불러오기 (없으면 None) ----------
icon_cache = {}
def load_icon(name):
    if name in icon_cache:
        return icon_cache[name]
    icon = None
    try:
        im = Image.open(f"images/{name}.png").convert("RGBA")
        scale = IMG_HEIGHT / im.height
        im = im.resize((int(im.width * scale), IMG_HEIGHT), Image.LANCZOS)
        arr = np.array(im)
        icon = (arr[..., [2, 1, 0]].astype(np.float32), arr[..., 3:4].astype(np.float32) / 255.0)
    except Exception:
        print(f"[알림] images/{name}.png 를 못 찾아서 글씨로 대신 보여줘요")
    icon_cache[name] = icon
    return icon

def overlay(frame, icon, cx, cy):
    bgr, alpha = icon
    h, w = bgr.shape[:2]
    x1, y1 = cx - w // 2, cy - h // 2
    x2, y2 = x1 + w, y1 + h
    if x1 < 0 or y1 < 0 or x2 > frame.shape[1] or y2 > frame.shape[0]:
        return
    roi = frame[y1:y2, x1:x2].astype(np.float32)
    frame[y1:y2, x1:x2] = (bgr * alpha + roi * (1 - alpha)).astype(np.uint8)

# ---------- 손 동작 판정 ----------
def dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))

def finger_states(pts):
    wrist = pts[0]
    thumb = dist(pts[4], pts[17]) > dist(pts[3], pts[17]) * THUMB_RATIO
    others = []
    for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
        others.append(dist(pts[tip], wrist) > dist(pts[pip], wrist) * EXT_RATIO)
    return [thumb] + others

def classify_one(pts):
    t, i, m, r, p = finger_states(pts)
    if i and m and r and p:
        return "palm"
    if not (i or m or r or p):
        if not t:
            return "fist"
        if pts[4][1] < pts[2][1] - 15:
            return "thumbs_up"
        if pts[4][1] > pts[2][1] + 15:
            return "thumbs_down"
        return "none"
    if i and not (m or r or p):
        return "one"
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
    pair = sorted([classify_one(hands_pts[0]), classify_one(hands_pts[1])])
    if pair == ["fist", "fist"]:
        return "both_fist"
    if pair == ["palm", "palm"]:
        return "both_palm"
    if pair == ["fist", "palm"]:
        return "mixed"
    return "none"

def make_sequence(difficulty, n):
    pool = POOL[difficulty]
    seq = []
    for _ in range(n):
        choices = [m for m in pool if not seq or m != seq[-1]]
        seq.append(random.choice(choices))
    return seq

# ================= 모델 / 카메라 =================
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
    print("사용 가능한 카메라 영상을 찾지 못했어요.")
    raise SystemExit

cv2.namedWindow("Alzheimer Game", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Alzheimer Game", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

# ================= 게임 상태 =================
screen = "menu"     # menu -> countdown -> intro -> show -> follow -> levelup / gameover
difficulty = None
level = 1
sequence = []
idx = 0                  # 지금 맞춰야 하는 동작 번호
hover_name = None
hover_start = 0
screen_start = time.time()
step_start = 0           # 현재 동작 제한시간 시작 시각
hold_start = None        # 동작 유지 시작 시각
cooldown_until = 0       # 정답 표시 시간
history = deque(maxlen=SMOOTH_FRAMES)
timestamp = 0

def go_to(new_screen):
    global screen, hover_name, hover_start, screen_start, hold_start
    screen = new_screen
    hover_name = None
    hover_start = time.time()
    screen_start = time.time()
    hold_start = None
    history.clear()

# ================= 메인 루프 =================
while True:
    ok, frame = cap.read()
    if not ok:
        print("카메라 프레임 읽기 실패")
        break

    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (WIN_W, WIN_H))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    timestamp += 33
    result = landmarker.detect_for_video(mp_image, timestamp)

    hands_pts = [[(lm.x * WIN_W, lm.y * WIN_H) for lm in hand] for hand in result.hand_landmarks]
    finger = None
    if hands_pts:
        finger = (int(hands_pts[0][8][0]), int(hands_pts[0][8][1]))

    history.append(classify(hands_pts))
    label = Counter(history).most_common(1)[0][0]

    frame = cv2.addWeighted(frame, 0.5, np.zeros_like(frame), 0.5, 0)
    now = time.time()

    # ===== 난이도 선택 =====
    if screen == "menu":
        current = None
        for name, x1, y1, x2, y2 in MENU_BUTTONS:
            if point_in(finger, x1, y1, x2, y2):
                current = name
        if current != hover_name:
            hover_name, hover_start = current, now
        progress = min((now - hover_start) / HOLD_SECONDS, 1.0) if hover_name else 0.0
        if hover_name and progress >= 1.0:
            difficulty, level = hover_name, 1
            print("선택된 난이도:", difficulty)
            go_to("countdown")
        else:
            for name, x1, y1, x2, y2 in MENU_BUTTONS:
                frame = draw_button(frame, name, x1, y1, x2, y2, name == hover_name, progress)
            frame = draw_text(frame, "난이도를 선택하세요", (WIN_W // 2, 50), size=50, center=True)
            frame = draw_text(frame, "손가락으로 버튼을 2초간 가리키세요", (WIN_W // 2, 125),
                              size=30, color=(200, 200, 200), center=True)

    # ===== 카운트다운 =====
    elif screen == "countdown":
        remain = COUNTDOWN_FROM - int(now - screen_start)
        frame = draw_text(frame, difficulty + " 난이도", (WIN_W // 2, 90), size=50,
                          color=(0, 255, 255), center=True)
        if remain > 0:
            frame = draw_text(frame, str(remain), (WIN_W // 2, 170), size=200, center=True)
        else:
            go_to("intro")

    # ===== 안내 =====
    elif screen == "intro":
        cfg = LEVEL_CONFIG[difficulty]
        n = min(cfg["start_count"] + (level - 1), MAX_MOTIONS)
        name, x1, y1, x2, y2 = START_BUTTON
        current = name if point_in(finger, x1, y1, x2, y2) else None
        if current != hover_name:
            hover_name, hover_start = current, now
        progress = min((now - hover_start) / HOLD_SECONDS, 1.0) if hover_name else 0.0
        if hover_name and progress >= 1.0:
            sequence = make_sequence(difficulty, n)
            idx = 0
            print("이번 순서:", [NAMES[m] for m in sequence])
            go_to("show")
        else:
            frame = draw_text(frame, f"{difficulty} - 레벨 {level}", (WIN_W // 2, 40),
                              size=50, color=(0, 255, 255), center=True)
            frame = draw_text(frame, cfg["desc"], (WIN_W // 2, 120), size=34, center=True)
            frame = draw_text(frame, f"동작 {n}개를 순서대로 기억하세요", (WIN_W // 2, 180),
                              size=40, center=True)
            frame = draw_text(frame, "동작은 한 개당 3초씩 보여드려요", (WIN_W // 2, 240),
                              size=30, color=(200, 200, 200), center=True)
            frame = draw_button(frame, name, x1, y1, x2, y2, hover_name == name, progress, 50)
            frame = draw_text(frame, "준비되면 시작을 2초간 가리키세요", (WIN_W // 2, 460),
                              size=28, color=(200, 200, 200), center=True)

    # ===== 동작 보여주기 =====
    elif screen == "show":
        elapsed = now - screen_start
        k = int(elapsed // SHOW_SECONDS)
        if k >= len(sequence):
            idx = 0
            step_start = now
            cooldown_until = 0
            go_to("follow")
        else:
            left = SHOW_SECONDS - (elapsed % SHOW_SECONDS)
            motion = sequence[k]
            frame = draw_text(frame, f"{k + 1} / {len(sequence)} 번째 동작", (WIN_W // 2, 25),
                              size=40, color=(0, 255, 255), center=True)
            icon = load_icon(motion)
            if icon is not None:
                overlay(frame, icon, WIN_W // 2, 250)
                frame = draw_text(frame, NAMES[motion], (WIN_W // 2, 395), size=50, center=True)
            else:
                frame = draw_text(frame, NAMES[motion], (WIN_W // 2, 170), size=110, center=True)
            frame = draw_text(frame, f"{int(left) + 1}", (WIN_W - 80, 25), size=50,
                              color=(200, 200, 200))

    # ===== 따라하기 =====
    elif screen == "follow":
        total = len(sequence)
        # 원 그리기: 맞춘 것은 초록, 지금 차례는 흰 테두리
        gap = 70
        start_x = WIN_W // 2 - gap * (total - 1) // 2
        for i in range(total):
            cx = start_x + gap * i
            if i < idx:
                cv2.circle(frame, (cx, 440), 28, (0, 200, 0), -1)
            else:
                cv2.circle(frame, (cx, 440), 28, (110, 110, 110), -1)
            if i == idx and idx < total:
                cv2.circle(frame, (cx, 440), 31, (255, 255, 255), 3)

        if now < cooldown_until:
            frame = draw_text(frame, "정답!", (WIN_W // 2, 170), size=110,
                              color=(0, 255, 0), center=True)
        elif idx >= total:
            level += 1
            go_to("levelup")
        else:
            target = sequence[idx]
            remain = TIME_LIMIT - (now - step_start)
            if remain <= 0:
                print("게임 오버. 도달 레벨:", level)
                go_to("gameover")
            else:
                if label == target:
                    if hold_start is None:
                        hold_start = now
                    hold_prog = min((now - hold_start) / HOLD_MOTION, 1.0)
                    if hold_prog >= 1.0:
                        idx += 1
                        cooldown_until = now + 1.0
                        step_start = cooldown_until
                        hold_start = None
                else:
                    hold_start = None
                    hold_prog = 0.0

                frame = draw_text(frame, f"{idx + 1}번째 동작을 해보세요", (WIN_W // 2, 30),
                                  size=48, center=True)
                time_color = (0, 0, 255) if remain <= 5 else (0, 255, 255)
                frame = draw_text(frame, f"남은 시간 {int(remain) + 1}초", (WIN_W // 2, 110),
                                  size=60, color=time_color, center=True)
                frame = draw_text(frame, "지금 인식: " + NAMES[label], (WIN_W // 2, 220),
                                  size=34, color=(200, 200, 200), center=True)
                # 유지 게이지
                cv2.rectangle(frame, (280, 300), (680, 325), (90, 90, 90), -1)
                if hold_start is not None:
                    w = int(400 * min((now - hold_start) / HOLD_MOTION, 1.0))
                    cv2.rectangle(frame, (280, 300), (280 + w, 325), (0, 220, 255), -1)
                frame = draw_text(frame, "동작을 1초간 유지하세요", (WIN_W // 2, 340),
                                  size=26, color=(200, 200, 200), center=True)

    # ===== 레벨 업 =====
    elif screen == "levelup":
        frame = draw_text(frame, f"레벨 {level - 1} 클리어!", (WIN_W // 2, 140), size=90,
                          color=(0, 255, 0), center=True)
        frame = draw_text(frame, f"다음은 레벨 {level} 입니다", (WIN_W // 2, 280), size=50,
                          center=True)
        if now - screen_start > 2.5:
            go_to("intro")

    # ===== 게임 오버 =====
    elif screen == "gameover":
        name, x1, y1, x2, y2 = HOME_BUTTON
        current = name if point_in(finger, x1, y1, x2, y2) else None
        if current != hover_name:
            hover_name, hover_start = current, now
        progress = min((now - hover_start) / HOLD_SECONDS, 1.0) if hover_name else 0.0
        if hover_name and progress >= 1.0:
            difficulty, level = None, 1
            go_to("menu")
        else:
            frame = draw_text(frame, "게임 오버", (WIN_W // 2, 70), size=80,
                              color=(0, 0, 255), center=True)
            frame = draw_text(frame, f"{difficulty} 난이도 레벨 {level}까지 도전하셨어요",
                              (WIN_W // 2, 190), size=38, center=True)
            frame = draw_text(frame, "잘하셨어요! 다시 도전해보세요", (WIN_W // 2, 250),
                              size=30, color=(200, 200, 200), center=True)
            frame = draw_button(frame, name, x1, y1, x2, y2, hover_name == name, progress, 46)

    # ===== 공통: 손가락 점 + 손 인식 상태 =====
    if finger and screen in ("menu", "intro", "gameover"):
        cv2.circle(frame, finger, 14, (0, 255, 255), -1)
    status = f"손 {len(hands_pts)}개 인식됨" if hands_pts else "손이 안 보여요"
    frame = draw_text(frame, status, (30, 490), size=26, color=(0, 255, 255))

    cv2.imshow("Alzheimer Game", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()