import os
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
import csv
import threading
import math
import time
import random
from datetime import datetime
from collections import deque, Counter
import cv2
import numpy as np
import pygame
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw, ImageFont

# ================= 설정 =================
HOLD_SECONDS = 2.0
FONT_PATH = "C:/Windows/Fonts/malgun.ttf"
WIN_W, WIN_H = 960, 540
SHOW_SECONDS = 3.0
TIME_LIMIT = 20
HOLD_MOTION = 1.0
COUNTDOWN_FROM = 3
MAX_MOTIONS = 10
IMG_HEIGHT = 260

SOUND_ON = True
SOUND_VOLUME = 0.5

EXT_RATIO = 1.1
THUMB_RATIO = 1.15
SMOOTH_FRAMES = 8

# 팔 동작에서 오른손/왼손이 반대로 나오면 True 로 바꿔보세요
SWAP_LR = False
POINTER_HAND = "Right"   # 메뉴에서 포인터로 쓸 손 (사용자 기준): "Right" 오른손 / "Left" 왼손. 게임 중 H 키로 바꿀 수 있어요
HIDE_NAME_FROM = {"쉬움": None, "보통": 3, "어려움": 2}   # 이 레벨부터 동작 이름을 숨겨요 (None이면 끝까지 보여줘요)

def name_hidden(difficulty, level):
    start = HIDE_NAME_FROM.get(difficulty)
    return start is not None and level >= start

# 하체 동작 기준값 (어깨너비를 1로 봤을 때)
KNEE_LIFT = 0.30     # 한 발이 다른 발보다 이만큼 위로 올라가면 '무릎 들기'
FEET_WIDE = 1.40     # 두 발목 간격이 이 이상이면 '발 벌리기'
FEET_CLOSE = 0.55    # 두 발목 간격이 이 이하이면 '발 모으기'

# 멀리 있는 손 확대 인식 (포즈로 손목 위치를 찾아서, 그 부분만 크게 잘라 손 모델에 넣어요)
ROI_ENABLED = True
ROI_SKIP = 2          # 확대 인식은 N프레임에 한 번만 돌려요 (1이면 매번, 숫자가 클수록 가벼워요)

# 멀리 앉으면 손이 조금만 움직여도 화면에선 아주 작게 움직여요 -> 몸 크기에 맞춰 포인터 움직임을 자동으로 키워요
POINTER_GAIN = True
REF_SW = 180.0        # 어깨너비가 이 값(화면 픽셀)보다 작게 보이면(=멀리 있으면) 그만큼 포인터를 키워요
DEBUG_OVERLAY = True  # 하체 동작 때 판정 숫자를 화면 왼쪽 위에 보여줘요 (확인이 끝나면 False)
DBG_TEXT = ""

# pose_landmarker_full.task 파일이 있으면 더 정확한 모델을 써요 (없으면 lite)
POSE_MODEL = "pose_landmarker_full.task" if os.path.exists("pose_landmarker_full.task") \
    else "pose_landmarker_lite.task"

# 사용자 이름 (최대 6명, 원하는 이름으로 바꾸세요)
USERS = ["1번", "2번", "3번", "4번", "5번", "6번"]

RECORD_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "records.csv")

LEVEL_CONFIG = {
    "쉬움":   {"start_count": 3, "desc": "손 동작만 사용해요", "note": ""},
    "보통":   {"start_count": 4, "desc": "손과 팔 동작을 사용해요", "note": ""},
    "어려움": {"start_count": 5, "desc": "손, 팔, 다리 동작을 사용해요",
               "note": "튼튼한 의자에 앉아서, 머리부터 발끝까지 화면에 보이게 해주세요"},
}

ONE_HAND = ["fist", "one", "peace", "palm", "thumbs_up", "thumbs_down", "phone"]
TWO_HAND = ["both_fist", "both_palm", "mixed"]
ARM_MOTIONS = ["arm_r_up", "arm_l_up", "arm_both_up", "arm_head", "arm_t",
               "arm_r_side", "arm_l_side", "arm_shoulder", "arm_x", "arm_clap"]
BODY_MOTIONS = ["leg_r_knee", "leg_l_knee", "leg_wide", "leg_close",
                "combo_lh_rk", "combo_rh_lk", "combo_up_wide", "combo_clap_close"]
POOL = {
    "쉬움": ONE_HAND,
    "보통": ONE_HAND + TWO_HAND + ARM_MOTIONS,
    "어려움": ONE_HAND + TWO_HAND + ARM_MOTIONS + BODY_MOTIONS,
}

NAMES = {
    "fist": "주먹", "one": "검지 하나", "peace": "브이", "palm": "보",
    "thumbs_up": "엄지척", "thumbs_down": "엄지 아래로", "phone": "전화 모양",
    "both_fist": "양손 주먹", "both_palm": "양손 보", "mixed": "양손 다른 모양",
    "arm_r_up": "오른손 들기", "arm_l_up": "왼손 들기", "arm_both_up": "양손 들기 (만세)",
    "arm_head": "손 머리 위로 모으기", "arm_t": "양팔 벌리기",
    "arm_r_side": "오른팔 옆으로 뻗기", "arm_l_side": "왼팔 옆으로 뻗기",
    "arm_shoulder": "양손 어깨 짚기", "arm_x": "팔 X자 교차", "arm_clap": "박수",
    "leg_r_knee": "오른 무릎 들기", "leg_l_knee": "왼 무릎 들기",
    "leg_wide": "양발 벌리기", "leg_close": "발 모으기",
    "combo_lh_rk": "왼손 + 오른 무릎", "combo_rh_lk": "오른손 + 왼 무릎",
    "combo_up_wide": "만세 + 발 벌리기", "combo_clap_close": "박수 + 발 모으기",
    "none": "인식 안 됨", "nolegs": "발목이 안 보여요",
}

DIFF_COLORS = {"쉬움": (90, 200, 110), "보통": (240, 190, 60), "어려움": (235, 100, 90)}

MENU_BUTTONS = [
    ("쉬움",   48, 170, 208, 420),
    ("보통",  224, 170, 384, 420),
    ("어려움", 400, 170, 560, 420),
]
MENU_SUB = {"쉬움": "손 동작", "보통": "손 + 팔 동작", "어려움": "손 + 팔 + 하체"}
CHANGE_BUTTON = ("사용자 바꾸기", 48, 445, 288, 505)
RECORD_BUTTON = ("기록 보기", 308, 445, 548, 505)
START_BUTTON = ("시작", 360, 330, 600, 440)
HOME_BUTTON = ("처음으로", 360, 330, 600, 440)
BACK_BUTTON = ("뒤로가기", 80, 455, 330, 520)
TOGGLE_X = (630, 455, 880, 520)

USER_BUTTONS = []
for i, uname in enumerate(USERS[:6]):
    col, row = i % 3, i // 3
    x1 = 80 + col * 280
    y1 = 180 + row * 150
    USER_BUTTONS.append((uname, x1, y1, x1 + 240, y1 + 120))

# ================= 효과음 =================
sounds = {}
SAMPLE_RATE = 44100
mixer_channels = 1

def init_sound():
    global mixer_channels
    try:
        pygame.mixer.pre_init(SAMPLE_RATE, -16, 1, 512)
        pygame.mixer.init()
        mixer_channels = pygame.mixer.get_init()[2]
        return True
    except Exception as e:
        print("[알림] 소리를 켜지 못했어요. 소리 없이 진행합니다:", e)
        return False

def note(freq, dur, vol=1.0):
    n = int(SAMPLE_RATE * dur)
    t = np.linspace(0, dur, n, False)
    wave = np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(2 * np.pi * freq * 2 * t)
    wave = wave / 1.3
    fade_in = min(int(0.005 * SAMPLE_RATE), n // 2)
    env = np.ones(n)
    env[:fade_in] = np.linspace(0, 1, fade_in)
    env *= np.exp(-3.0 * t / dur)
    return wave * env * vol

def make_sound(notes):
    data = np.concatenate([note(f, d) for f, d in notes])
    data = (data * SOUND_VOLUME * 32767).astype(np.int16)
    if mixer_channels == 2:
        data = np.column_stack((data, data))
    return pygame.mixer.Sound(buffer=data.tobytes())

def build_sounds():
    sounds["select"]   = make_sound([(880, 0.08), (1175, 0.14)])
    sounds["tick"]     = make_sound([(660, 0.07)])
    sounds["correct"]  = make_sound([(784, 0.10), (1047, 0.22)])
    sounds["warn"]     = make_sound([(1000, 0.08)])
    sounds["levelup"]  = make_sound([(523, 0.12), (659, 0.12), (784, 0.12), (1047, 0.30)])
    sounds["gameover"] = make_sound([(392, 0.20), (330, 0.20), (262, 0.40)])

def play(name):
    s = sounds.get(name)
    if s is not None:
        s.play()

if SOUND_ON and init_sound():
    try:
        build_sounds()
        print("효과음 준비 완료")
    except Exception as e:
        print("[알림] 효과음 만들기 실패. 소리 없이 진행합니다:", e)

# ================= 도구 함수 =================
_font_cache = {}
def get_font(size):
    if size not in _font_cache:
        _font_cache[size] = ImageFont.truetype(FONT_PATH, size)
    return _font_cache[size]

_text_queue = []
def draw_text(img, text, pos, size=40, color=(255, 255, 255), center=False):
    """글씨를 바로 그리지 않고 모아뒀다가, 프레임 끝에서 한 번에 그려요 (훨씬 빨라요)."""
    _text_queue.append((text, pos, size, color, center))
    return img

def flush_text(img):
    if not _text_queue:
        return img
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    for text, pos, size, color, center in _text_queue:
        font = get_font(size)
        x, y = pos
        if center:
            box = draw.textbbox((0, 0), text, font=font)
            x = x - (box[2] - box[0]) // 2
        draw.text((x, y), text, font=font, fill=(color[2], color[1], color[0]))
    _text_queue.clear()
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

def _try_open(index, backend, hd):
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return None
    if hd:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    good, frame = 0, None
    for _ in range(15):
        ok, f = cap.read()
        time.sleep(0.03)
        if ok and f is not None and f.mean() > 5:
            good += 1
            frame = f
    if good >= 5:
        return cap, frame.shape
    cap.release()
    return None

def open_camera():
    """고해상도(1280x720)를 먼저 시도하고, 검은 화면이면 기본 해상도로 다시 열어요."""
    for index in (0, 1):
        for backend in (cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY):
            res = _try_open(index, backend, True) or _try_open(index, backend, False)
            if res is not None:
                cap, shape = res
                print(f"카메라 연결 성공 (번호 {index}, 방식 {backend}, 해상도 {shape[1]}x{shape[0]})")
                return cap
    return None

class LatestFrameReader:
    """카메라 읽기를 따로 돌려서, 항상 '가장 최신 화면'만 쓰게 해요 (밀린 화면 때문에 생기는 지연 방지)."""
    def __init__(self, cap):
        self.cap = cap
        self.lock = threading.Lock()
        self.frame = None
        self.count = 0
        self.running = True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while self.running:
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.lock:
                self.frame = f
                self.count += 1

    def read(self, last_count):
        t0 = time.time()
        while True:
            with self.lock:
                if self.frame is not None and self.count != last_count:
                    return True, self.frame.copy(), self.count
            if time.time() - t0 > 2.0:
                return False, None, last_count
            time.sleep(0.002)

    def stop(self):
        self.running = False

# ---------- 화면 디자인 도우미 (v17) ----------
C_BG = (51, 27, 15)         # 진한 남색 배경 (#0F1B33)
C_CARD = (77, 43, 27)       # 카드
C_CARD_HOVER = (106, 56, 36)
C_TRACK = (107, 64, 44)     # 게이지 바탕
C_YELLOW = (74, 213, 255)   # 강조 노랑
C_GREEN = (132, 220, 61)    # 성공 초록
C_RED = (90, 90, 255)
C_MUTED = (220, 196, 184)   # 보조 글자색
C_PAPER = (251, 247, 245)   # 그림 카드 바탕

def rrect(img, x1, y1, x2, y2, r, color):
    r = int(max(1, min(r, (x2 - x1) // 2, (y2 - y1) // 2)))
    cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
    cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
    for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
        cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)

def rcard(img, x1, y1, x2, y2, r, fill, border=None, bw=4):
    if border is not None:
        rrect(img, x1, y1, x2, y2, r, border)
        rrect(img, x1 + bw, y1 + bw, x2 - bw, y2 - bw, r - bw, fill)
    else:
        rrect(img, x1, y1, x2, y2, r, fill)

def ring(img, cx, cy, r, thick, pct, color):
    cv2.circle(img, (cx, cy), r, C_TRACK, thick, cv2.LINE_AA)
    pct = max(0.0, min(1.0, pct))
    if pct > 0.005:
        cv2.ellipse(img, (cx, cy), (r, r), 0, -90, -90 + 360 * pct, color, thick, cv2.LINE_AA)

def draw_dots(img, cx, y, done, cur, total, gap=40, rad=13):
    x0 = cx - gap * (total - 1) // 2
    for i in range(total):
        col = C_GREEN if i < done else (C_YELLOW if i == cur else C_TRACK)
        cv2.circle(img, (x0 + gap * i, y), rad, col, -1, cv2.LINE_AA)

_mask_cache = {}
def cam_panel(img, cam, x, y, w, h):
    """카메라 화면을 둥근 모서리 작은 창으로 붙여요."""
    if cam is None:
        return
    ch, cw = cam.shape[:2]
    scale = max(w / cw, h / ch)
    nw, nh = int(cw * scale) + 1, int(ch * scale) + 1
    small = cv2.resize(cam, (nw, nh), interpolation=cv2.INTER_AREA)
    ox, oy = (nw - w) // 2, (nh - h) // 2
    small = small[oy:oy + h, ox:ox + w]
    key = (w, h)
    if key not in _mask_cache:
        m = np.zeros((h, w), np.uint8)
        rrect(m, 0, 0, w - 1, h - 1, 20, 255)
        _mask_cache[key] = m > 0
    rrect(img, x - 4, y - 4, x + w + 3, y + h + 3, 24, C_TRACK)
    region = img[y:y + h, x:x + w]
    region[_mask_cache[key]] = small[_mask_cache[key]]

def draw_button(frame, name, x1, y1, x2, y2, is_hover, progress, text_size=60, sub=None):
    """둥근 카드 버튼. 가리키는 중이면 노란 테두리 + 모서리에 동그란 진행 링."""
    fill = C_CARD_HOVER if is_hover else C_CARD
    rcard(frame, x1, y1, x2, y2, 26, fill, C_YELLOW if is_hover else None, 4)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    if sub:
        frame = draw_text(frame, name, (cx, cy - int(text_size * 1.05)), size=text_size, center=True)
        frame = draw_text(frame, sub, (cx, cy + int(text_size * 0.25)), size=max(18, int(text_size * 0.5)),
                          color=C_MUTED, center=True)
    else:
        frame = draw_text(frame, name, (cx, cy - text_size // 2 - 5), size=text_size, center=True)
    if is_hover:
        bx, by = x2 - 8, y1 + 8
        cv2.circle(frame, (bx, by), 33, C_BG, -1, cv2.LINE_AA)
        ring(frame, bx, by, 24, 8, progress, C_YELLOW)
    return frame

_last_hit = {}
def point_in(p, x1, y1, x2, y2):
    """포인터가 버튼 안에 있는지. 방금까지 안에 있었다면 가장자리를 조금 넓게 봐서, 흔들려도 선택이 끊기지 않게 해요."""
    if p is None:
        return False
    rect = (x1, y1, x2, y2)
    t = time.time()
    if x1 <= p[0] <= x2 and y1 <= p[1] <= y2:
        _last_hit[rect] = t
        return True
    if t - _last_hit.get(rect, -10.0) < 0.6 and \
            x1 - 35 <= p[0] <= x2 + 35 and y1 - 35 <= p[1] <= y2 + 35:
        _last_hit[rect] = t
        return True
    return False

class OneEuro:
    """떨림 줄이기 필터: 가만히 있으면 강하게 부드럽게, 빨리 움직이면 거의 그대로 따라가요."""
    def __init__(self, min_cutoff=0.8, beta=0.03, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x_prev is None:
            self.x_prev, self.t_prev, self.dx_prev = x, t, 0.0
            return x
        dt = max(1e-3, t - self.t_prev)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat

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
        margin = max(6.0, 0.25 * dist(pts[0], pts[9]))
        if pts[4][1] < pts[2][1] - margin:
            return "thumbs_up"
        if pts[4][1] > pts[2][1] + margin:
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

# ---------- 팔 동작 판정 (포즈 모델) ----------
ARM_FEAT = {}                      # 화면 숫자 표시와 기록용 (가장 최근 프레임의 특징값)
_together = deque(maxlen=60)       # 두 손목이 모인 순간들 (시각) - 박수 두 번 치기 인정용
_was_together = False

def classify_arm(lms, vis_min=0.1, now=None):
    """화면을 거울처럼 뒤집은 영상 기준이라 사용자의 오른쪽 = 모델의 '왼쪽'(11, 15) 이에요.
    v16: 박수/X자/어깨 짚기는 '왼손 오른손 이름'이 서로 바뀌어 읽혀도 되게 두 손목의 간격,
    팔꿈치 간격(어깨너비 기준)으로 가려요."""
    global _was_together
    R_SH, L_SH, R_WR, L_WR = (11, 12, 15, 16) if not SWAP_LR else (12, 11, 16, 15)
    R_EL, L_EL = (13, 14) if not SWAP_LR else (14, 13)
    if now is None:
        now = time.time()

    def P(i):
        return (lms[i].x * WIN_W, lms[i].y * WIN_H)

    def vis(i):
        return getattr(lms[i], "visibility", 1.0)

    for i in (0, R_SH, L_SH, R_WR, L_WR):
        if vis(i) < vis_min:
            ARM_FEAT.clear()
            return "none"
    nose = P(0)
    rs, ls = P(R_SH), P(L_SH)
    rw, lw = P(R_WR), P(L_WR)
    sw = max(1.0, dist(rs, ls))                 # 어깨너비 = 기준 길이
    d = dist

    r_up = rw[1] < rs[1] - 0.3 * sw
    l_up = lw[1] < ls[1] - 0.3 * sw
    r_level = abs(rw[1] - rs[1]) < 0.45 * sw
    l_level = abs(lw[1] - ls[1]) < 0.45 * sw
    r_far = abs(rw[0] - rs[0]) > 1.0 * sw
    l_far = abs(lw[0] - ls[0]) > 1.0 * sw
    r_below = rw[1] > rs[1] + 0.6 * sw
    l_below = lw[1] > ls[1] + 0.6 * sw

    # --- 가슴 앞 동작에 쓰는 특징값 (모두 어깨너비 기준) ---
    wgap = d(rw, lw) / sw                                   # 두 손목 사이
    own = (d(rw, rs) + d(lw, ls)) / (2 * sw)                # 손목이 자기 쪽 어깨에서 떨어진 정도
    cross = (d(rw, ls) + d(lw, rs)) / (2 * sw)              # 손목이 반대쪽 어깨에서 떨어진 정도
    near_sh = min(own, cross)                               # 이름이 바뀌어도 같은 값
    egap = None
    if vis(R_EL) >= vis_min and vis(L_EL) >= vis_min:
        egap = d(P(R_EL), P(L_EL)) / sw                     # 두 팔꿈치 사이
    ARM_FEAT.clear()
    ARM_FEAT.update(wgap=wgap, near_sh=near_sh, egap=egap,
                    wy=((rw[1] + lw[1]) / 2 - (rs[1] + ls[1]) / 2) / sw)

    # 두 손목이 모이는 순간을 기억 (박수는 짝! 치는 순간이 아주 짧아서 1초 유지가 어려워요)
    together = wgap < 0.5 and rw[1] > nose[1] and lw[1] > nose[1]
    if together and not _was_together:
        _together.append(now)
    _was_together = together
    recent = sum(1 for t in _together if now - t < 2.5)

    if rw[1] < nose[1] and lw[1] < nose[1] and d(rw, lw) < 0.8 * sw:
        return "arm_head"
    if r_up and l_up:
        return "arm_both_up"
    if r_up and not l_up:
        return "arm_r_up"
    if l_up and not r_up:
        return "arm_l_up"
    if r_level and l_level and r_far and l_far:
        return "arm_t"
    if r_level and r_far and l_below:
        return "arm_r_side"
    if l_level and l_far and r_below:
        return "arm_l_side"

    low_enough = rw[1] > nose[1] and lw[1] > nose[1] and \
        (rw[1] + lw[1]) / 2 < (rs[1] + ls[1]) / 2 + 2.0 * sw
    if not low_enough:
        return "none"

    # 1) 박수: 손목이 붙어 있거나, 최근 2.5초 안에 두 번 이상 모였으면 인정
    if wgap < 0.65 or recent >= 2:
        return "arm_clap"

    # 2) 손목이 양쪽 어깨 근처에 있는 경우: 각자 자기 어깨(어깨 짚기) vs 팔 교차(X자)
    #    손목 이름이 바뀌어 읽혀도 위치만으로는 둘이 같아 보여서, 팔꿈치로 가려요.
    #    어깨 짚기: 두 팔꿈치가 어깨선보다 바깥으로 벌어져 있어요 (각 팔꿈치가 어깨 바깥쪽).
    #    X자: 팔을 몸 앞에서 교차하니까 팔꿈치가 몸 가운데로 모여 있어요.
    if near_sh < 0.75 and wgap > 0.6:
        if egap is not None:
            cx0 = (rs[0] + ls[0]) / 2
            out = [abs(P(R_EL)[0] - cx0) / sw, abs(P(L_EL)[0] - cx0) / sw]
            ARM_FEAT["elbow_out"] = min(out)
            # 두 팔꿈치 모두 어깨선(0.5)보다 충분히 바깥이고 간격도 넓으면 어깨 짚기
            if egap > 1.1 and min(out) > 0.5:
                return "arm_shoulder"
            return "arm_x"
        if cross < own:
            return "arm_x"
        return "arm_shoulder"

    # 3) X자는 팔이 겹쳐서 포즈 모델이 손목을 정확히 못 잡는 일이 많아요.
    #    그래서 '두 손목이 몸 가운데~어깨 높이 근처에 있고, 팔꿈치가 벌어지지 않았으면' X자로 봐줘요.
    cx = (rs[0] + ls[0]) / 2
    inside = abs(rw[0] - cx) < 0.9 * sw and abs(lw[0] - cx) < 0.9 * sw
    chest_h = max(rw[1], lw[1]) < (rs[1] + ls[1]) / 2 + 1.5 * sw
    if inside and chest_h and wgap < 1.4 and (egap is None or egap < 1.15):
        return "arm_x"
    return "none"

ARM_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "arm_debug_log.csv")
_arm_log_t = 0.0

def log_arm(target, label):
    """팔 동작 연습 중 판정 숫자를 0.1초마다 arm_debug_log.csv 에 남겨요 (튜닝용)."""
    global _arm_log_t
    t = time.time()
    if t - _arm_log_t < 0.1 or not ARM_FEAT:
        return
    _arm_log_t = t
    try:
        new = not os.path.exists(ARM_LOG)
        with open(ARM_LOG, "a", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "target", "label", "wrist_gap", "near_shoulder", "elbow_gap", "wrist_y"])
            eg = ARM_FEAT.get("egap")
            w.writerow([f"{t:.2f}", target, label, f"{ARM_FEAT['wgap']:.3f}", f"{ARM_FEAT['near_sh']:.3f}",
                        "" if eg is None else f"{eg:.3f}", f"{ARM_FEAT['wy']:.3f}"])
    except Exception:
        pass

# ---------- 하체 동작 판정 (앉아서, 포즈 모델) ----------
def classify_body(lms, vis_min=0.1):
    """사용자의 오른쪽 = 모델의 '왼쪽'(11, 15, 27) 이에요 (거울처럼 뒤집은 영상 기준)."""
    global DBG_TEXT
    if not SWAP_LR:
        R_SH, L_SH, R_WR, L_WR, R_AN, L_AN = 11, 12, 15, 16, 27, 28
    else:
        R_SH, L_SH, R_WR, L_WR, R_AN, L_AN = 12, 11, 16, 15, 28, 27

    def P(i):
        return (lms[i].x * WIN_W, lms[i].y * WIN_H)

    for i in (0, R_SH, L_SH):
        if getattr(lms[i], "visibility", 1.0) < vis_min:
            return "none"
    nose, rs, ls = P(0), P(R_SH), P(L_SH)
    sw = max(1.0, dist(rs, ls))
    d = dist

    rv = getattr(lms[R_AN], "visibility", 1.0)
    lv = getattr(lms[L_AN], "visibility", 1.0)
    if rv < vis_min or lv < vis_min:
        DBG_TEXT = f"발목 안 보임  가시성 오른 {rv:.2f} / 왼 {lv:.2f}"
        return "nolegs"
    ra, la = P(R_AN), P(L_AN)
    gap = d(ra, la) / sw
    lift = (la[1] - ra[1]) / sw          # +면 오른발이 더 위, -면 왼발이 더 위
    DBG_TEXT = (f"간격 {gap:.2f}  높이차 {lift:+.2f}  가시성 {rv:.2f}/{lv:.2f}"
                f"   (벌리기>{FEET_WIDE} 모으기<{FEET_CLOSE} 들기±{KNEE_LIFT})")

    r_knee = lift > KNEE_LIFT
    l_knee = lift < -KNEE_LIFT
    wide = gap > FEET_WIDE
    close = gap < FEET_CLOSE

    rw, lw = P(R_WR), P(L_WR)
    vis_hands = all(getattr(lms[i], "visibility", 1.0) >= vis_min for i in (R_WR, L_WR))
    r_up = vis_hands and rw[1] < rs[1] - 0.3 * sw
    l_up = vis_hands and lw[1] < ls[1] - 0.3 * sw
    clap = vis_hands and d(rw, lw) < 0.6 * sw and rw[1] > nose[1] and lw[1] > nose[1] \
        and rw[1] < rs[1] + 2.0 * sw and not r_up and not l_up

    if r_up and not l_up and l_knee:
        return "combo_rh_lk"
    if l_up and not r_up and r_knee:
        return "combo_lh_rk"
    if r_up and l_up and wide:
        return "combo_up_wide"
    if clap and close:
        return "combo_clap_close"
    if not (r_up or l_up or clap):
        if r_knee:
            return "leg_r_knee"
        if l_knee:
            return "leg_l_knee"
        if wide:
            return "leg_wide"
        if close:
            return "leg_close"
    return "none"

# ---------- 멀리 있는 손 확대 인식 ----------
def same_hand(a, b):
    return dist(a[0], b[0]) < max(30.0, dist(a[0], a[9]))

def detect_roi_hands(raw, pose_lms):
    """포즈가 알려준 손목 주변만 잘라서(확대) 손 모델로 다시 찾아요."""
    Hr, Wr = raw.shape[:2]

    def P(i):
        return (pose_lms[i].x * Wr, pose_lms[i].y * Hr)

    sh_l, sh_r = P(11), P(12)
    sw = dist(sh_l, sh_r)
    if sw < 20:
        return []
    shoulder_y = (sh_l[1] + sh_r[1]) / 2
    hands = []
    for wi, ii in ((15, 19), (16, 20)):                 # 손목, 검지 쪽 점
        if getattr(pose_lms[wi], "visibility", 1.0) < 0.2:
            continue
        wx, wy = P(wi)
        if wy > shoulder_y + 1.2 * sw:                  # 팔을 아래로 내린 손은 건너뜀
            continue
        ix, iy = P(ii)
        cx, cy = wx + 0.6 * (ix - wx), wy + 0.6 * (iy - wy)
        side = int(min(max(1.2 * sw, 160), min(Wr, Hr)))
        x0 = int(min(max(cx - side / 2, 0), Wr - side))
        y0 = int(min(max(cy - side / 2, 0), Hr - side))
        crop = raw[y0:y0 + side, x0:x0 + side]
        if crop.size == 0:
            continue
        crop = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_CUBIC)
        mp_crop = mp.Image(image_format=mp.ImageFormat.SRGB,
                           data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        res = roi_landmarker.detect(mp_crop)
        if not res.hand_landmarks:
            continue
        pts = [((x0 + lm.x * side) / Wr * WIN_W, (y0 + lm.y * side) / Hr * WIN_H)
               for lm in res.hand_landmarks[0]]
        if any(same_hand(pts, h) for h in hands):
            continue
        hands.append(pts)
    return hands

def pose_pointer(pose_lms, vis_min=0.5, side=None):
    """멀어서 손 모델이 못 잡을 때: 포즈가 알려주는 '올린 손'의 검지 쪽 위치를 포인터로 써요."""
    def P(i):
        return (pose_lms[i].x * WIN_W, pose_lms[i].y * WIN_H)
    for i in (11, 12):
        if getattr(pose_lms[i], "visibility", 1.0) < vis_min:
            return None
    sw = max(1.0, dist(P(11), P(12)))
    shoulder_y = (P(11)[1] + P(12)[1]) / 2
    best = None
    pairs = ((15, 19), (16, 20))
    if side is not None:       # 거울 영상이라 사용자의 오른손 = 모델의 '왼쪽'(15, 19)
        right_first = not SWAP_LR
        pairs = (pairs[0],) if (side == "Right") == right_first else (pairs[1],)
    for wi, ii in pairs:
        if getattr(pose_lms[wi], "visibility", 1.0) < vis_min:
            continue
        wx, wy = P(wi)
        if wy > shoulder_y + 0.9 * sw:                  # 아래로 내린 손은 제외
            continue
        pt = P(ii) if getattr(pose_lms[ii], "visibility", 1.0) >= vis_min else (wx, wy)
        if best is None or pt[1] < best[1]:
            best = pt
    return best

def make_sequence(difficulty, n):
    pool = POOL[difficulty]
    seq = []
    for _ in range(n):
        choices = [m for m in pool if not seq or m != seq[-1]]
        seq.append(random.choice(choices))
    return seq

# ================= 기록 저장 =================
def save_record(reason):
    global game_saved
    if game_saved or user is None or difficulty is None:
        return
    if correct_total == 0 and reason != "시간 초과":
        return
    avg = round(sum(reaction_times) / len(reaction_times), 1) if reaction_times else ""
    row = [datetime.now().strftime("%Y-%m-%d %H:%M"), user, difficulty,
           level, correct_total, avg, reason]
    try:
        new_file = not os.path.exists(RECORD_FILE)
        with open(RECORD_FILE, "a", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(["날짜시간", "사용자", "난이도", "도달레벨",
                            "맞춘동작수", "평균반응시간(초)", "종료이유"])
            w.writerow(row)
        game_saved = True
        print("기록 저장:", row)
    except PermissionError:
        print("[알림] records.csv 가 엑셀 등에서 열려 있어서 저장하지 못했어요. 파일을 닫고 다시 해주세요.")
    except Exception as e:
        print("[알림] 기록 저장 실패:", e)

# ================= 기록 화면 (그래프 / 표) =================
_font_cache = {}
def get_font(size):
    if size not in _font_cache:
        _font_cache[size] = ImageFont.truetype(FONT_PATH, size)
    return _font_cache[size]

def ptext(d, text, pos, size=24, color=(255, 255, 255), anchor="la"):
    d.text(pos, text, font=get_font(size), fill=color, anchor=anchor)

def load_user_records(uname):
    rows = []
    if not os.path.exists(RECORD_FILE):
        return rows
    try:
        with open(RECORD_FILE, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("사용자") != uname:
                    continue
                try:
                    lv = int(r["도달레벨"])
                except Exception:
                    continue
                try:
                    cnt = int(r["맞춘동작수"])
                except Exception:
                    cnt = 0
                try:
                    rt = float(r["평균반응시간(초)"])
                except Exception:
                    rt = None
                rows.append({"time": (r.get("날짜시간") or ""), "diff": (r.get("난이도") or ""),
                             "level": lv, "count": cnt, "rt": rt,
                             "reason": (r.get("종료이유") or "")})
    except Exception as e:
        print("[알림] 기록 파일을 읽지 못했어요:", e)
    return rows

def nice_axis(vmax, min_max=3):
    vmax = max(vmax, min_max)
    step = 1 if vmax <= 6 else (2 if vmax <= 12 else 5)
    return step, step * math.ceil(vmax / step)

def draw_bar_chart(d, data, box, title):
    x1, y1, x2, y2 = box
    ptext(d, title, ((x1 + x2) // 2, y1), 26, (255, 255, 255), "ma")
    px1, py1, px2, py2 = x1 + 40, y1 + 45, x2 - 10, y2 - 28
    step, amax = nice_axis(max(r["level"] for r in data) + 1)
    for v in range(0, amax + 1, step):
        gy = py2 - (py2 - py1) * v / amax
        d.line([(px1, gy), (px2, gy)], fill=(70, 74, 84), width=1)
        ptext(d, str(v), (px1 - 8, gy), 18, (170, 170, 170), "rm")
    slot = (px2 - px1) / 10
    for i, r in enumerate(data):
        bx = px1 + slot * i + slot * 0.2
        bw = slot * 0.6
        bh = (py2 - py1) * r["level"] / amax
        d.rectangle([bx, py2 - bh, bx + bw, py2], fill=DIFF_COLORS.get(r["diff"], (150, 150, 150)))
        ptext(d, str(r["level"]), (bx + bw / 2, py2 - bh - 3), 20, (255, 255, 255), "ms")
        ptext(d, r["time"][5:10], (bx + bw / 2, py2 + 5), 14, (170, 170, 170), "ma")

def draw_line_chart(d, data, box, title):
    x1, y1, x2, y2 = box
    ptext(d, title, ((x1 + x2) // 2, y1), 26, (255, 255, 255), "ma")
    px1, py1, px2, py2 = x1 + 40, y1 + 45, x2 - 10, y2 - 28
    vals = [r["rt"] for r in data]
    valid = [v for v in vals if v is not None]
    if not valid:
        ptext(d, "반응시간 기록이 없어요", ((x1 + x2) // 2, (y1 + y2) // 2), 24,
              (170, 170, 170), "mm")
        return
    step, amax = nice_axis(max(valid), 2)
    for v in range(0, amax + 1, step):
        gy = py2 - (py2 - py1) * v / amax
        d.line([(px1, gy), (px2, gy)], fill=(70, 74, 84), width=1)
        ptext(d, str(v), (px1 - 8, gy), 18, (170, 170, 170), "rm")
    slot = (px2 - px1) / 10
    pts = []
    for i, v in enumerate(vals):
        cx = px1 + slot * i + slot / 2
        pts.append(None if v is None else (cx, py2 - (py2 - py1) * v / amax))
        ptext(d, data[i]["time"][5:10], (cx, py2 + 5), 14, (170, 170, 170), "ma")
    for a, b in zip(pts, pts[1:]):
        if a and b:
            d.line([a, b], fill=(0, 220, 255), width=3)
    for p, v in zip(pts, vals):
        if p:
            d.ellipse([p[0] - 6, p[1] - 6, p[0] + 6, p[1] + 6], fill=(0, 220, 255))
            ptext(d, f"{v:.1f}", (p[0], p[1] - 10), 16, (255, 255, 255), "ms")

def draw_table(d, rows):
    cols = [("날짜시간", 170), ("난이도", 340), ("레벨", 450),
            ("맞춘 동작", 575), ("반응시간", 710), ("종료", 855)]
    for name, cx in cols:
        ptext(d, name, (cx, 112), 26, (0, 220, 255), "ma")
    d.line([(40, 150), (WIN_W - 40, 150)], fill=(110, 114, 124), width=2)
    for i, r in enumerate(rows):
        y = 158 + i * 38
        if i % 2 == 0:
            d.rectangle([40, y - 2, WIN_W - 40, y + 34], fill=(38, 41, 49))
        rt = f"{r['rt']:.1f}초" if r["rt"] is not None else "-"
        cells = [r["time"], r["diff"], str(r["level"]), f"{r['count']}개", rt, r["reason"]]
        for (name, cx), text in zip(cols, cells):
            color = DIFF_COLORS.get(text, (255, 255, 255)) if name == "난이도" else (255, 255, 255)
            ptext(d, text, (cx, y + 2), 22, color, "ma")

def build_records_image(uname, page):
    img = Image.new("RGB", (WIN_W, WIN_H), (28, 30, 36))
    d = ImageDraw.Draw(img)
    rows = load_user_records(uname)
    ptext(d, f"{uname}님의 기록", (WIN_W // 2, 12), 46, (255, 255, 255), "ma")
    if not rows:
        ptext(d, "아직 기록이 없어요", (WIN_W // 2, 190), 48, (255, 255, 255), "ma")
        ptext(d, "게임을 한 판 하고 다시 와보세요!", (WIN_W // 2, 260), 30,
              (200, 200, 200), "ma")
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    rts = [r["rt"] for r in rows if r["rt"] is not None]
    avg_rt = f"{sum(rts) / len(rts):.1f}초" if rts else "-"
    ptext(d, f"총 {len(rows)}판 · 최고 레벨 {max(r['level'] for r in rows)} · 평균 반응시간 {avg_rt}",
          (WIN_W // 2, 68), 28, (0, 220, 255), "ma")
    if page == "graph":
        recent = rows[-10:]
        draw_bar_chart(d, recent, (30, 110, 480, 415), "도달 레벨 (최근 10판)")
        draw_line_chart(d, recent, (490, 110, 940, 415), "평균 반응시간 (초)")
        lx = WIN_W // 2 - 150
        for name in ("쉬움", "보통", "어려움"):
            d.rectangle([lx, 422, lx + 18, 440], fill=DIFF_COLORS[name])
            ptext(d, name, (lx + 26, 421), 20, (220, 220, 220), "la")
            lx += 110
    else:
        draw_table(d, rows[-7:][::-1])
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

# ================= 모델 / 카메라 =================
hand_landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.4,
    min_hand_presence_confidence=0.4,
    min_tracking_confidence=0.4,
))
roi_landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.55,
    min_hand_presence_confidence=0.55,
))
pose_landmarker = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=POSE_MODEL),
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1,
    min_pose_detection_confidence=0.4,
    min_pose_presence_confidence=0.4,
    min_tracking_confidence=0.4,
))

print("포즈 모델:", POSE_MODEL)
cap = open_camera()
if cap is None:
    print("사용 가능한 카메라 영상을 찾지 못했어요.")
    raise SystemExit

cv2.namedWindow("Alzheimer Game", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Alzheimer Game", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
reader = LatestFrameReader(cap)
frame_count = 0

# ================= 게임 상태 =================
screen = "user"
user = None
difficulty = None
level = 1
sequence = []
idx = 0
hover_name = None
hover_start = 0
screen_start = time.time()
step_start = 0
hold_start = None
cooldown_until = 0
history = deque(maxlen=SMOOTH_FRAMES)
timestamp = 0
t_start = time.time()
roi_tick = 0
roi_cache = None         # (시각, 확대로 찾은 손들)
body_ref = None          # (어깨 중심 x, y, 어깨너비, 시각) - 포인터 보정용
oe_x = OneEuro()
oe_y = OneEuro()
tip_hist = deque(maxlen=3)     # 최근 3프레임 (한 프레임만 튄 값 걸러내기용)
last_tip_cam = None      # 직전 포인터 위치 (카메라 좌표)
pose_off = None          # 손 모델과 포즈 위치의 차이 (끊겨도 포인터가 튀지 않게)
pose_off_t = 0
loop_i = 0
ptr_gain = 1.0
smooth_finger = None     # 포인터 떨림 줄이기용
last_seen = 0
fps_value = 0.0
last_frame_time = time.time()
last_count = None
last_show_k = -1
last_warn = None
correct_total = 0
reaction_times = []
game_saved = False
records_page = "graph"
records_img = None

def go_to(new_screen):
    global screen, hover_name, hover_start, screen_start, hold_start
    global last_count, last_show_k, last_warn, records_img
    screen = new_screen
    hover_name = None
    hover_start = time.time()
    screen_start = time.time()
    hold_start = None
    last_count = None
    last_show_k = -1
    last_warn = None
    history.clear()
    if new_screen == "levelup":
        play("levelup")
    elif new_screen == "gameover":
        play("gameover")
        save_record("시간 초과")
    elif new_screen == "records":
        records_img = build_records_image(user, records_page)

# ================= 메인 루프 =================
while True:
    ok, frame, frame_count = reader.read(frame_count)
    if not ok:
        print("카메라 프레임 읽기 실패")
        break

    now = time.time()
    dt = now - last_frame_time
    last_frame_time = now
    if dt > 0:
        fps_value = 0.9 * fps_value + 0.1 * (1.0 / dt)

    raw = cv2.flip(frame, 1)
    # 화면에 보이는 건 작게, 모델에는 원본 해상도로 (멀리 있는 손도 더 잘 보여요)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(raw, cv2.COLOR_BGR2RGB))
    frame = cv2.resize(raw, (WIN_W, WIN_H))
    timestamp = max(timestamp + 1, int((now - t_start) * 1000))
    result = hand_landmarker.detect_for_video(mp_image, timestamp)

    hands_pts = [[(lm.x * WIN_W, lm.y * WIN_H) for lm in hand] for hand in result.hand_landmarks]
    # 포인터는 정해 둔 한 손만 써요. 이름표(왼손/오른손) 대신 '몸 중심의 어느 쪽에 있는 손인지'로 가려요
    # (영상이 거울처럼 뒤집혀 있어서 사용자의 오른손은 화면 오른쪽에 보여요).
    if body_ref is not None and now - body_ref[3] < 1.5:
        ref_cx, ref_sw = body_ref[0], body_ref[2]
    else:
        ref_cx, ref_sw = WIN_W / 2, 200.0
    ptr_hands = []
    for h_ in hands_pts:
        if POINTER_HAND == "Right":
            ok_ = h_[0][0] > ref_cx - 0.15 * ref_sw
        else:
            ok_ = h_[0][0] < ref_cx + 0.15 * ref_sw
        if ok_:
            ptr_hands.append(h_)
    brightness = float(raw[::8, ::8].mean())

    target_now = sequence[idx] if (screen == "follow" and idx < len(sequence)) else None
    if target_now in TWO_HAND:
        need_hands = 2
    elif target_now in ONE_HAND:
        need_hands = 1
    else:
        need_hands = 0
    pointer_screen = screen in ("user", "menu", "records", "intro", "gameover")

    pose_target = (target_now is not None and now >= cooldown_until
                   and (target_now in ARM_MOTIONS or target_now in BODY_MOTIONS))
    use_roi = ROI_ENABLED and screen == "follow" and len(hands_pts) < need_hands
    do_roi = False
    if use_roi:
        roi_tick += 1
        do_roi = (roi_tick % ROI_SKIP == 0)
    pose_for_pointer = pointer_screen and len(ptr_hands) == 0     # 손이 안 잡힐 때만 몸으로 위치 추정

    loop_i += 1
    pose_for_ref = POINTER_GAIN and pointer_screen and loop_i % 4 == 0   # 몸 크기는 4프레임에 한 번만 확인

    pose_lms = None
    if pose_target or do_roi or pose_for_pointer or pose_for_ref:
        pose_result = pose_landmarker.detect_for_video(mp_image, timestamp)
        if pose_result.pose_landmarks:
            pose_lms = pose_result.pose_landmarks[0]
    if pose_lms is not None and pointer_screen:
        if all(getattr(pose_lms[i], "visibility", 1.0) >= 0.5 for i in (11, 12)):
            p11 = (pose_lms[11].x * WIN_W, pose_lms[11].y * WIN_H)
            p12 = (pose_lms[12].x * WIN_W, pose_lms[12].y * WIN_H)
            sw_now = dist(p11, p12)
            if sw_now > 20:
                cx_, cy_ = (p11[0] + p12[0]) / 2, (p11[1] + p12[1]) / 2
                if body_ref is None or now - body_ref[3] > 1.5 \
                        or abs(sw_now / body_ref[2] - 1) > 0.35:
                    body_ref = (cx_, cy_, sw_now, now)          # 처음이거나 크게 달라졌으면 새로 잡기
                else:
                    k = 0.12                                      # 아니면 천천히 따라가기
                    body_ref = (body_ref[0] + k * (cx_ - body_ref[0]),
                                body_ref[1] + k * (cy_ - body_ref[1]),
                                body_ref[2] + k * (sw_now - body_ref[2]), now)

    # 동작 따라하기 중 손이 모자라면 손목 주변을 확대해서 한 번 더 찾아요
    roi_used = False
    if do_roi and pose_lms is not None:
        roi_cache = (now, detect_roi_hands(raw, pose_lms))
    if use_roi and roi_cache is not None and now - roi_cache[0] < 0.3:
        for h in roi_cache[1]:
            if len(hands_pts) < 2 and not any(same_hand(h, f) for f in hands_pts):
                hands_pts.append(h)
                roi_used = True
    elif not use_roi:
        roi_cache = None

    # 포인터 후보: 손이 보이면 직전 포인터와 가장 가까운 손(처음엔 가장 위의 손), 안 보이면 포즈로 추정한 위치
    tip = None
    pointer_by_pose = False
    pose_pt = pose_pointer(pose_lms, side=POINTER_HAND) if (pose_lms is not None and pointer_screen) else None
    if pointer_screen:
        if ptr_hands:
            best = min(ptr_hands, key=lambda h: h[8][1])
            if last_tip_cam is not None and now - last_seen < 0.5:
                near = min(ptr_hands, key=lambda h: dist((h[8][0], h[8][1]), last_tip_cam))
                if dist((near[8][0], near[8][1]), last_tip_cam) < 200:
                    best = near                      # 두 손 사이를 오가며 튀지 않게
            tip = (best[8][0], best[8][1])
            if pose_pt is not None:                  # 손 모델과 포즈 위치의 차이를 기억해둬요
                off = (tip[0] - pose_pt[0], tip[1] - pose_pt[1])
                if pose_off is None:
                    pose_off = off
                else:
                    pose_off = (pose_off[0] * 0.7 + off[0] * 0.3, pose_off[1] * 0.7 + off[1] * 0.3)
                pose_off_t = now
        elif pose_pt is not None:
            if pose_off is not None and now - pose_off_t < 5.0:
                tip = (pose_pt[0] + pose_off[0], pose_pt[1] + pose_off[1])
            else:
                tip = pose_pt
            pointer_by_pose = True
    elif hands_pts:
        best = min(hands_pts, key=lambda h: h[8][1])
        tip = (best[8][0], best[8][1])

    # 떨림 줄이기 (카메라 좌표에서 먼저): 가만히 있으면 강하게, 빨리 움직이면 약하게
    if tip is not None and pointer_screen:
        if now - last_seen > 0.5:
            oe_x.reset()
            oe_y.reset()
            tip_hist.clear()
        tip_hist.append(tip)
        if len(tip_hist) >= 3:     # 한 프레임만 갑자기 튄 값은 버리고 가운데 값을 써요
            xs = sorted(q[0] for q in tip_hist)
            ys = sorted(q[1] for q in tip_hist)
            tip = (xs[1], ys[1])
        tip = (oe_x(tip[0], now), oe_y(tip[1], now))
        last_tip_cam = tip

    # 멀리 앉아 몸이 작게 보이면, 어깨 중심을 기준으로 손의 움직임을 키워서 포인터에 반영해요
    ptr_gain = 1.0
    if tip is not None and POINTER_GAIN and pointer_screen and body_ref is not None \
            and now - body_ref[3] < 1.5:
        g = min(3.0, max(1.0, REF_SW / body_ref[2]))
        if g > 1.05:
            ptr_gain = g
            tip = (min(WIN_W - 1, max(0, body_ref[0] + g * (tip[0] - body_ref[0]))),
                   min(WIN_H - 1, max(0, body_ref[1] + g * (tip[1] - body_ref[1]))))

    finger = None
    if tip is not None:
        smooth_finger = tip
        last_seen = now
    # 손이 잠깐(0.25초) 안 잡혀도 포인터를 유지해서 게이지가 끊기지 않게 해요
    if smooth_finger is not None and now - last_seen < 0.25:
        finger = (int(smooth_finger[0]), int(smooth_finger[1]))
    else:
        smooth_finger = None

    # 팔/하체 동작이면 포즈로, 손 동작이면 손으로 판정
    if pose_target:
        key = "none"
        if pose_lms is not None:
            if target_now in ARM_MOTIONS:
                key = classify_arm(pose_lms, now=now)
            else:
                key = classify_body(pose_lms)
        history.append(key)
    else:
        history.append(classify(hands_pts))
    label = Counter(history).most_common(1)[0][0]

    cam_raw = frame
    frame = np.empty((WIN_H, WIN_W, 3), np.uint8)
    frame[:] = C_BG

    # ===== 사용자 선택 =====
    if screen == "user":
        current = None
        for name, x1, y1, x2, y2 in USER_BUTTONS:
            if point_in(finger, x1, y1, x2, y2):
                current = name
        if current != hover_name:
            hover_name, hover_start = current, now
        progress = min((now - hover_start) / HOLD_SECONDS, 1.0) if hover_name else 0.0
        if hover_name and progress >= 1.0:
            user = hover_name
            print("선택된 사용자:", user)
            play("select")
            go_to("menu")
        else:
            for name, x1, y1, x2, y2 in USER_BUTTONS:
                frame = draw_button(frame, name, x1, y1, x2, y2, name == hover_name, progress, 50)
            frame = draw_text(frame, "사용자를 선택하세요", (WIN_W // 2, 40), size=50, center=True)
            frame = draw_text(frame, "손가락으로 버튼을 2초간 가리키세요", (WIN_W // 2, 110),
                              size=26, color=C_MUTED, center=True)

    # ===== 난이도 선택 =====
    elif screen == "menu":
        all_buttons = MENU_BUTTONS + [CHANGE_BUTTON, RECORD_BUTTON]
        current = None
        for name, x1, y1, x2, y2 in all_buttons:
            if point_in(finger, x1, y1, x2, y2):
                current = name
        if current != hover_name:
            hover_name, hover_start = current, now
        progress = min((now - hover_start) / HOLD_SECONDS, 1.0) if hover_name else 0.0
        if hover_name and progress >= 1.0:
            play("select")
            if hover_name == CHANGE_BUTTON[0]:
                user = None
                go_to("user")
            elif hover_name == RECORD_BUTTON[0]:
                records_page = "graph"
                go_to("records")
            else:
                difficulty, level = hover_name, 1
                correct_total = 0
                reaction_times = []
                game_saved = False
                print("선택된 난이도:", difficulty)
                go_to("countdown")
        else:
            frame = draw_text(frame, "난이도를 선택하세요", (48, 36), size=48)
            frame = draw_text(frame, "손가락으로 버튼을 2초간 가리키세요", (48, 106), size=24, color=C_MUTED)
            for name, x1, y1, x2, y2 in MENU_BUTTONS:
                frame = draw_button(frame, name, x1, y1, x2, y2, name == hover_name, progress, 40,
                                    sub=MENU_SUB[name])
            for name, x1, y1, x2, y2 in (CHANGE_BUTTON, RECORD_BUTTON):
                frame = draw_button(frame, name, x1, y1, x2, y2, name == hover_name, progress, 28)
            cam_panel(frame, cam_raw, 590, 44, 340, 191)
            frame = draw_text(frame, "머리부터 허리까지 보이게 앉아 주세요", (590, 248), size=20, color=C_MUTED)
            frame = draw_text(frame, f"{user}님", (590, 440), size=28)

    # ===== 기록 보기 =====
    elif screen == "records":
        frame = records_img.copy()
        toggle_name = "표 보기" if records_page == "graph" else "그래프 보기"
        buttons = [BACK_BUTTON, (toggle_name,) + TOGGLE_X]
        current = None
        for name, x1, y1, x2, y2 in buttons:
            if point_in(finger, x1, y1, x2, y2):
                current = name
        if current != hover_name:
            hover_name, hover_start = current, now
        progress = min((now - hover_start) / HOLD_SECONDS, 1.0) if hover_name else 0.0
        if hover_name and progress >= 1.0:
            play("select")
            if hover_name == BACK_BUTTON[0]:
                go_to("menu")
            else:
                records_page = "table" if records_page == "graph" else "graph"
                go_to("records")
        else:
            for name, x1, y1, x2, y2 in buttons:
                frame = draw_button(frame, name, x1, y1, x2, y2, name == hover_name, progress, 34)

    # ===== 카운트다운 =====
    elif screen == "countdown":
        remain = COUNTDOWN_FROM - int(now - screen_start)
        frame = draw_text(frame, f"{user} · {difficulty} 난이도", (WIN_W // 2, 90), size=50,
                          color=C_YELLOW, center=True)
        if remain > 0:
            if remain != last_count:
                play("tick")
                last_count = remain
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
            play("select")
            go_to("show")
        else:
            frame = draw_text(frame, f"{difficulty} - 레벨 {level}", (WIN_W // 2, 40),
                              size=50, color=C_YELLOW, center=True)
            frame = draw_text(frame, cfg["desc"], (WIN_W // 2, 120), size=34, center=True)
            frame = draw_text(frame, f"동작 {n}개를 순서대로 기억하세요", (WIN_W // 2, 180),
                              size=40, center=True)
            if name_hidden(difficulty, level) and level == HIDE_NAME_FROM.get(difficulty):
                frame = draw_text(frame, "이번 레벨부터는 동작 이름 없이 그림만 보여드려요", (WIN_W // 2, 240),
                                  size=30, color=C_YELLOW, center=True)
            else:
                frame = draw_text(frame, ("동작은 한 개당 3초씩 보여드려요" if not name_hidden(difficulty, level)
                                           else "동작은 한 개당 3초씩, 이름 없이 그림으로만 보여드려요"),
                                  (WIN_W // 2, 240), size=30, color=(200, 200, 200), center=True)
            if cfg["note"]:
                frame = draw_text(frame, cfg["note"], (WIN_W // 2, 285), size=26,
                                  color=(255, 255, 0), center=True)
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
            if k != last_show_k:
                play("tick")
                last_show_k = k
            left = SHOW_SECONDS - (elapsed % SHOW_SECONDS)
            motion = sequence[k]
            n_seq = len(sequence)
            draw_dots(frame, WIN_W // 2, 40, k, k, n_seq)
            frame = draw_text(frame, f"{k + 1}번째 동작을 기억하세요", (WIN_W // 2, 66), size=30, center=True)
            rrect(frame, 180, 125, 480, 425, 36, C_PAPER)
            icon = load_icon(motion)
            if icon is not None:
                overlay(frame, icon, 330, 275)
            else:
                frame = draw_text(frame, NAMES[motion], (330, 250), size=36, color=C_BG, center=True)
            ring(frame, 690, 275, 96, 14, left / SHOW_SECONDS, C_YELLOW)
            frame = draw_text(frame, f"{int(left) + 1}", (690, 232), size=68, color=C_YELLOW, center=True)
            frame = draw_text(frame, "남은 초", (690, 316), size=18, color=C_MUTED, center=True)
            if not name_hidden(difficulty, level):
                frame = draw_text(frame, NAMES[motion], (WIN_W // 2, 428), size=46, center=True)
                frame = draw_text(frame, "잘 보고 기억해 두세요", (WIN_W // 2, 500), size=22,
                                  color=C_MUTED, center=True)
            else:
                frame = draw_text(frame, "동작의 모양을 잘 기억하세요", (WIN_W // 2, 440), size=34,
                                  color=C_YELLOW, center=True)

    # ===== 따라하기 =====
    elif screen == "follow":
        total = len(sequence)
        draw_dots(frame, 40 + 20 * (total - 1), 52, idx, idx if idx < total else -1, total, gap=40)
        frame = draw_text(frame, f"레벨 {level}", (WIN_W - 140, 34), size=28, color=C_YELLOW, center=False)

        if now < cooldown_until:
            cam_panel(frame, cam_raw, 30, 90, 533, 300)
            frame = draw_text(frame, "정답!", (765, 150), size=96, color=C_GREEN, center=True)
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
                sec = int(remain) + 1
                if remain <= 5 and sec != last_warn:
                    play("warn")
                    last_warn = sec

                if label == target:
                    if hold_start is None:
                        hold_start = now
                    if now - hold_start >= HOLD_MOTION:
                        reaction_times.append(max(0.0, hold_start - step_start))
                        correct_total += 1
                        idx += 1
                        cooldown_until = now + 1.0
                        step_start = cooldown_until
                        hold_start = None
                        last_warn = None
                        history.clear()
                        play("correct")
                else:
                    hold_start = None

                frame = draw_text(frame, f"{idx + 1}번째 동작을 해보세요", (40 + 40 * total + 8, 34), size=30)
                # 외워서 따라하는 단계이므로 동작 그림은 보여주지 않아요 (카메라 화면만 크게)
                cam_panel(frame, cam_raw, 30, 90, 533, 300)
                held = 0.0 if hold_start is None else min(now - hold_start, HOLD_MOTION)
                ring(frame, 765, 190, 80, 13, held / HOLD_MOTION, C_GREEN)
                frame = draw_text(frame, f"{held:.1f}", (765, 152), size=52, color=C_GREEN, center=True)
                frame = draw_text(frame, "초 유지", (765, 226), size=18, color=C_MUTED, center=True)
                frame = draw_text(frame, f"{HOLD_MOTION:.0f}초 동안 유지하세요", (765, 292), size=20,
                                  color=C_MUTED, center=True)
                frame = draw_text(frame, "지금 인식", (610, 328), size=20, color=C_MUTED)
                frame = draw_text(frame, NAMES[label], (610, 354), size=28,
                                  color=C_GREEN if label == target else (255, 255, 255))
                if target in ARM_MOTIONS:
                    hint = "얼굴과 어깨, 두 손목이 화면에 보이게 해주세요"
                elif target in BODY_MOTIONS:
                    hint = "의자에 앉아서 머리부터 발목까지 화면에 보이게 해주세요"
                else:
                    hint = "손을 카메라 쪽으로 앞으로 내밀어 보여주세요"
                frame = draw_text(frame, hint, (WIN_W // 2, 402), size=22, color=C_YELLOW, center=True)
                t_col = C_RED if remain <= 5 else C_YELLOW
                frame = draw_text(frame, f"남은 시간 {sec}초", (40, 456), size=26)
                rrect(frame, 230, 462, 920, 484, 11, C_TRACK)
                fw = int(690 * max(0.0, min(1.0, remain / TIME_LIMIT)))
                if fw > 22:
                    rrect(frame, 230, 462, 230 + fw, 484, 11, t_col)
                if DEBUG_OVERLAY and target in ARM_MOTIONS and ARM_FEAT:
                    eg = ARM_FEAT.get("egap")
                    egs = "?" if eg is None else f"{eg:.2f}"
                    frame = draw_text(frame, f"손목간격 {ARM_FEAT['wgap']:.2f}  어깨와거리 {ARM_FEAT['near_sh']:.2f}"
                                      f"  팔꿈치간격 {egs}  (박수<0.65 / 팔꿈치 넓으면 어깨짚기 / 좁으면 X)",
                                      (10, 6), size=16, color=(255, 255, 0))
                    log_arm(target, label)
                if DEBUG_OVERLAY and target in BODY_MOTIONS and DBG_TEXT:
                    frame = draw_text(frame, DBG_TEXT, (10, 6), size=16, color=(255, 255, 0))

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
            play("select")
            go_to("menu")
        else:
            avg_txt = f"{sum(reaction_times) / len(reaction_times):.1f}초" if reaction_times else "-"
            frame = draw_text(frame, "게임 오버", (WIN_W // 2, 40), size=80,
                              color=(0, 0, 255), center=True)
            frame = draw_text(frame, f"{user}님, {difficulty} 난이도 레벨 {level}까지 도전하셨어요",
                              (WIN_W // 2, 145), size=36, center=True)
            frame = draw_text(frame, f"맞춘 동작 {correct_total}개 · 평균 반응 {avg_txt}",
                              (WIN_W // 2, 200), size=34, color=(0, 255, 255), center=True)
            frame = draw_text(frame, "잘하셨어요! 다시 도전해보세요", (WIN_W // 2, 255),
                              size=28, color=(200, 200, 200), center=True)
            frame = draw_button(frame, name, x1, y1, x2, y2, hover_name == name, progress, 46)

    if finger and screen in ("user", "menu", "records", "intro", "gameover"):
        cv2.circle(frame, finger, 20, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, finger, 15, C_YELLOW, -1, cv2.LINE_AA)
    if screen != "records":
        if pointer_screen:
            hn = "오른손" if POINTER_HAND == "Right" else "왼손"
            if ptr_hands:
                status = f"포인터: {hn} (H 키로 바꾸기)"
            else:
                status = f"{hn}을 카메라에 보여주세요 (H 키로 손 바꾸기)"
        elif hands_pts:
            status = f"손 {len(hands_pts)}개 인식됨" + (" (확대)" if roi_used else "")
        elif pointer_by_pose:
            status = "손이 작아서 몸 위치로 포인터를 대신해요"
        else:
            status = "손이 안 보여요"
        if ptr_gain > 1.05:
            status += f" · 포인터 x{ptr_gain:.1f}"
        frame = draw_text(frame, status, (30, 508), size=18, color=C_MUTED)

    frame = draw_text(frame, f"FPS {fps_value:.0f}  밝기 {brightness:.0f}", (WIN_W - 230, 6),
                      size=20, color=(150, 150, 150))
    frame = flush_text(frame)
    cv2.imshow("Alzheimer Game", frame)
    key_ = cv2.waitKey(1) & 0xFF
    if key_ == ord("q"):
        break
    if key_ in (ord("h"), ord("H")):
        POINTER_HAND = "Left" if POINTER_HAND == "Right" else "Right"
        oe_x.reset()
        oe_y.reset()
        tip_hist.clear()
        smooth_finger = None
        last_tip_cam = None
        pose_off = None
        print("포인터 손:", "오른손" if POINTER_HAND == "Right" else "왼손")

if screen in ("countdown", "intro", "show", "follow", "levelup"):
    save_record("직접 종료")

reader.stop()
time.sleep(0.1)
cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()
