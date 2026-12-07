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

# 오른쪽/왼쪽이 반대로 나오면 True 로 바꿔보세요
SWAP_LR = False

# ----- 조절 가능한 기준값 (어깨너비를 1로 봤을 때) -----
KNEE_LIFT = 0.30     # 한 발이 다른 발보다 이만큼 위로 올라가면 '무릎 들기'
FEET_WIDE = 1.40     # 두 발목 간격이 이 이상이면 '발 벌리기'
FEET_CLOSE = 0.55    # 두 발목 간격이 이 이하이면 '발 모으기'

DBG1 = ""
DBG2 = ""

BODY_NAMES = {
    "leg_r_knee": "오른 무릎 들기", "leg_l_knee": "왼 무릎 들기",
    "leg_wide": "양발 벌리기", "leg_close": "발 모으기",
    "combo_rh_lk": "오른손 + 왼 무릎", "combo_lh_rk": "왼손 + 오른 무릎",
    "combo_up_wide": "만세 + 발 벌리기", "combo_clap_close": "박수 + 발 모으기",
    "none": "인식 안 됨", "nolegs": "발목이 안 보여요",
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

def classify_body(lms, W, H, vis_min=0.1):
    """앉아서 하는 하체 동작 + 손 협응 동작.
    화면을 거울처럼 뒤집은 영상이라 사용자의 오른쪽 = 모델의 '왼쪽'(11, 15, 27) 이에요."""
    global DBG1, DBG2
    if not SWAP_LR:
        R_SH, L_SH, R_WR, L_WR, R_AN, L_AN = 11, 12, 15, 16, 27, 28
    else:
        R_SH, L_SH, R_WR, L_WR, R_AN, L_AN = 12, 11, 16, 15, 28, 27

    def P(i):
        return (lms[i].x * W, lms[i].y * H)

    for i in (0, R_SH, L_SH):
        if getattr(lms[i], "visibility", 1.0) < vis_min:
            return "none"
    nose, rs, ls = P(0), P(R_SH), P(L_SH)
    sw = max(1.0, float(np.hypot(rs[0] - ls[0], rs[1] - ls[1])))
    d = lambda a, b: float(np.hypot(a[0] - b[0], a[1] - b[1]))

    if getattr(lms[R_AN], "visibility", 1.0) < vis_min or \
       getattr(lms[L_AN], "visibility", 1.0) < vis_min:
        DBG1, DBG2 = "", ""
        return "nolegs"
    ra, la = P(R_AN), P(L_AN)
    gap = d(ra, la) / sw                       # 두 발목 간격 / 어깨너비
    lift = (la[1] - ra[1]) / sw                # +면 오른발이 더 위, -면 왼발이 더 위
    DBG1 = f"발목 간격 / 어깨너비 = {gap:.2f}"
    DBG2 = f"발 높이차 (오른발 위 +, 왼발 위 -) = {lift:+.2f}"

    r_knee = lift > KNEE_LIFT
    l_knee = lift < -KNEE_LIFT
    wide = gap > FEET_WIDE
    close = gap < FEET_CLOSE

    # 손 상태 (위쪽 몸)
    rw, lw = P(R_WR), P(L_WR)
    vis_hands = all(getattr(lms[i], "visibility", 1.0) >= vis_min for i in (R_WR, L_WR))
    r_up = vis_hands and rw[1] < rs[1] - 0.3 * sw
    l_up = vis_hands and lw[1] < ls[1] - 0.3 * sw
    clap = vis_hands and d(rw, lw) < 0.6 * sw and rw[1] > nose[1] and lw[1] > nose[1] \
        and rw[1] < rs[1] + 2.0 * sw and not r_up and not l_up

    # 협응 동작 먼저
    if r_up and not l_up and l_knee:
        return "combo_rh_lk"
    if l_up and not r_up and r_knee:
        return "combo_lh_rk"
    if r_up and l_up and wide:
        return "combo_up_wide"
    if clap and close:
        return "combo_clap_close"
    # 손은 내린 상태에서 하체 동작만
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

cv2.namedWindow("Leg Test", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Leg Test", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

history = deque(maxlen=SMOOTH_FRAMES)
timestamp = 0
POINTS = (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
LINKS = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28)]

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
        key = classify_body(lms, W, H)
        pts = {i: (int(lms[i].x * W), int(lms[i].y * H)) for i in POINTS}
        for a, b in LINKS:
            cv2.line(frame, pts[a], pts[b], (0, 200, 0), 3)
        for i in POINTS:
            cv2.circle(frame, pts[i], 7, (0, 255, 255), -1)

    history.append(key)
    label = Counter(history).most_common(1)[0][0]

    cv2.rectangle(frame, (0, 0), (W, 100), (0, 0, 0), -1)
    frame = draw_text(frame, "동작: " + BODY_NAMES[label], (20, 15), size=60, color=(0, 255, 255))
    frame = draw_text(frame, DBG1, (20, 420), size=26, color=(255, 255, 0))
    frame = draw_text(frame, DBG2, (20, 455), size=26, color=(255, 255, 0))
    frame = draw_text(frame, "q: 종료 / 의자에 앉아서 무릎과 발목까지 화면에 보이게 해주세요",
                      (20, 495), size=24, color=(200, 200, 200))

    cv2.imshow("Leg Test", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()