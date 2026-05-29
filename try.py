import cv2
import mediapipe as mp
import numpy as np
import joblib
import time
from collections import deque
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# ─── Цвета (RGB для Pillow, BGR для OpenCV) ──────────────────────────────────
# 🌸 ПАСТЕЛЬНАЯ КРАСНО-РОЗОВАЯ ТЕМА 🌸
C_BG_PANEL  = (28,  20,  24)    # нежный тёмно-розовый фон
C_ACCENT    = (230, 110, 140)   # пудрово-розовый (акцент)
C_ACCENT2   = (255, 160, 130)   # персиково-розовый (предупреждения)
C_WHITE     = (255, 248, 245)   # тёплый белый
C_MUTED     = (180, 140, 150)   # приглушённый розово-серый
C_DANGER    = (220,  80,  90)   # нежный красный (ошибки)
C_SUCCESS   = (200, 120, 140)   # розово-пудровый (успех)
C_DARK      = (20,  15,  18)    # очень тёмный розово-серый

# Дополнительные пастельные цвета
C_PINK_LIGHT = (255, 210, 220)  # светлый розовый
C_PINK_DUSTY = (210, 140, 160)  # пыльно-розовый
C_PEACH      = (255, 200, 180)  # персиковый
C_ROSE       = (230, 100, 120)  # розовый

def rgb2bgr(c): return (c[2], c[1], c[0])

# ─── Шрифты ─────────────────────────────────────────────────────────────────
def _find_font() -> str:
    """Ищет подходящий TTF-шрифт в системе."""
    candidates = [
        # Windows
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/tahoma.ttf",
        "C:/Windows/Fonts/georgia.ttf",
        # Linux
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
        # macOS
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return path
    return None

_FONT_PATH = _find_font()

def _load(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    if _FONT_PATH is None:
        return ImageFont.load_default()
    if bold:
        bold_path = _FONT_PATH.replace("Regular", "Bold").replace(".ttf", "-Bold.ttf")
        path = bold_path if Path(bold_path).exists() else _FONT_PATH
    else:
        path = _FONT_PATH
    return ImageFont.truetype(path, size)

_FONT_CACHE: dict = {}

def get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    key = (size, bold)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = _load(size, bold)
    return _FONT_CACHE[key]

# ─── Обёртка: рисовать текст через Pillow прямо на кадре OpenCV ─────────────
def put_text(img: np.ndarray, text: str, x: int, y: int,
             size: int = 14, color=C_WHITE, bold: bool = False):
    """
    Рисует текст с поддержкой кириллицы.
    y — нижняя граница текста (как в cv2.putText).
    """
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw    = ImageDraw.Draw(pil_img)
    font    = get_font(size, bold)
    bbox    = font.getbbox(text)
    th      = bbox[3] - bbox[1]
    draw.text((x, y - th), text, font=font, fill=color)
    img[:] = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

def text_size(text: str, size: int, bold: bool = False):
    """Возвращает (width, height) текста."""
    font = get_font(size, bold)
    bbox = font.getbbox(text)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]

# ─── Рисование фигур ────────────────────────────────────────────────────────
def draw_rect(img, x, y, w, h, color, alpha=0.6, radius=8):
    """Полупрозрачный прямоугольник с закруглёнными углами."""
    overlay = img.copy()
    bgr = rgb2bgr(color)
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    cv2.rectangle(mask, (x + radius, y),         (x + w - radius, y + h),     255, -1)
    cv2.rectangle(mask, (x,          y + radius), (x + w, y + h - radius),    255, -1)
    for cx, cy in [(x+radius,   y+radius),   (x+w-radius, y+radius),
                   (x+radius,   y+h-radius), (x+w-radius, y+h-radius)]:
        cv2.circle(mask, (cx, cy), radius, 255, -1)
    overlay[mask == 255] = bgr
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

def draw_progress_bar(img, x, y, w, h, value, max_val=100,
                      bg_color=C_BG_PANEL, fill_color=C_ACCENT, radius=4):
    draw_rect(img, x, y, w, h, bg_color,   alpha=0.9, radius=radius)
    if value > 0:
        fill_w = max(int(w * value / max_val), radius * 2)
        fill_w = min(fill_w, w)
        draw_rect(img, x, y, fill_w, h, fill_color, alpha=1.0, radius=radius)

# ─── Файл истории ────────────────────────────────────────────────────────────
HISTORY_FILE = "gesture_history.txt"

def save_gesture_to_file(label: str, conf: float):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(HISTORY_FILE, "a", encoding="utf-8") as f:
        f.write(f"[{ts}]  {label:<20}  {conf:.1f}%\n")

# ─── MediaPipe ───────────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5,
)
mp_draw = mp.solutions.drawing_utils
# Изменим цвета отрисовки руки под розовую тему
LANDMARK_STYLE   = mp_draw.DrawingSpec(color=(230, 110, 140), thickness=2, circle_radius=3)  # розовый
CONNECTION_STYLE = mp_draw.DrawingSpec(color=(200, 140, 160), thickness=1)  # приглушённый розовый

# ─── Модель ──────────────────────────────────────────────────────────────────
MODEL_PATH = "gesture_classifier.pkl"
try:
    model = joblib.load(MODEL_PATH)
    print(f"✓ Модель загружена из '{MODEL_PATH}'")
except FileNotFoundError:
    print(f"✗ Файл модели '{MODEL_PATH}' не найден.")
    print("  Сначала обучите модель с помощью modeltrain.py")
    exit()

def extract_features(landmarks):
    features = []
    for lm in landmarks.landmark:
        features.extend([lm.x, lm.y, lm.z])
    return np.array(features).reshape(1, -1)

def get_prediction(mdl, features):
    probs = mdl.predict_proba(features)[0]
    idx   = np.argmax(probs)
    return mdl.classes_[idx], probs[idx] * 100

# ─── Состояние ───────────────────────────────────────────────────────────────
class UIState:
    def __init__(self):
        self.gesture       = "—"
        self.confidence    = 0.0
        self.hand_detected = False
        self.history       = deque(maxlen=12)   # (label, conf, time_str)
        self.flash_timer   = 0.0
        self.flash_label   = ""
        self.session_count = 0
        self.fps_buffer    = deque(maxlen=20)
        self.last_time     = time.time()

    def update_fps(self) -> int:
        now = time.time()
        dt  = now - self.last_time
        self.last_time = now
        if dt > 0:
            self.fps_buffer.append(1.0 / dt)
        return int(np.mean(self.fps_buffer)) if self.fps_buffer else 0

    def set_result(self, label: str, conf: float):
        self.gesture       = label
        self.confidence    = conf
        self.flash_timer   = time.time()
        self.flash_label   = label
        self.session_count += 1
        ts = datetime.now().strftime("%H:%M:%S")
        self.history.append((label, conf, ts))
        save_gesture_to_file(label, conf)

# ─── Отрисовка HUD ───────────────────────────────────────────────────────────
def draw_ui(frame: np.ndarray, state: UIState, fps: int):
    H, W = frame.shape[:2]

    # ── Верхняя панель ──────────────────────────────────────────────────────
    draw_rect(frame, 0, 0, W, 52, C_DARK, alpha=0.85, radius=0)

    put_text(frame, "GESTURE", 14, 24, size=15, color=C_ACCENT, bold=True)
    put_text(frame, "VISION",  14, 42, size=11, color=C_PINK_DUSTY)
    cv2.line(frame, (92, 10), (92, 42), (60, 40, 50), 1)

    status_color = C_SUCCESS if state.hand_detected else C_DANGER
    status_text  = "РУКА ОБНАРУЖЕНА" if state.hand_detected else "РУК НЕТ"
    cv2.circle(frame, (110, 26), 5, rgb2bgr(status_color), -1)
    put_text(frame, status_text, 122, 32, size=12, color=status_color)

    fps_str = f"FPS {fps:02d}"
    tw, _   = text_size(fps_str, 12)
    put_text(frame, fps_str, W - tw - 10, 28, size=12, color=C_MUTED)

    cnt_str = f"#{state.session_count:04d}"
    tw, _   = text_size(cnt_str, 11)
    put_text(frame, cnt_str, W - tw - 10, 44, size=11, color=C_MUTED)

    # ── Левая панель — текущий жест ─────────────────────────────────────────
    PX, PY, PW = 10, 65, 210
    draw_rect(frame, PX, PY, PW, 190, C_BG_PANEL, alpha=0.85, radius=10)

    put_text(frame, "ТЕКУЩИЙ ЖЕСТ", PX+12, PY+20, size=11, color=C_PINK_DUSTY)
    cv2.line(frame, (PX+12, PY+26), (PX+PW-12, PY+26), (60, 42, 55), 1)

    label  = state.gesture if state.gesture else "—"
    fsize  = 22 if len(label) <= 8 else 16
    put_text(frame, label.upper(), PX+12, PY+72, size=fsize, color=C_PINK_LIGHT, bold=True)

    conf_color = (C_SUCCESS if state.confidence >= 70
                  else (C_PEACH if state.confidence >= 40 else C_DANGER))
    put_text(frame, f"{state.confidence:.1f}%", PX+12, PY+102,
             size=18, color=conf_color, bold=True)
    put_text(frame, "уверенность", PX+12, PY+116, size=11, color=C_MUTED)

    draw_progress_bar(frame, PX+12, PY+124, PW-24, 10,
                      state.confidence, fill_color=conf_color)

    put_text(frame, "[P] распознать жест",       PX+12, PY+158, size=11, color=C_PINK_DUSTY)
    put_text(frame, "[C] очистить  [Q] выход",   PX+12, PY+174, size=11, color=C_PINK_DUSTY)

    # ── Правый нижний угол — история жестов ─────────────────────────────────
    MAX_VISIBLE  = 8
    ROW_H        = 28
    PANEL_W      = 290
    HEADER_H     = 34
    FOOTER_H     = 18

    visible = list(state.history)[-MAX_VISIBLE:]
    panel_h = HEADER_H + len(visible) * ROW_H + FOOTER_H + 6

    panel_x = W - PANEL_W - 10
    panel_y = H - panel_h - 40

    draw_rect(frame, panel_x, panel_y, PANEL_W, panel_h, C_BG_PANEL, alpha=0.85, radius=10)

    # Заголовок
    put_text(frame, "ИСТОРИЯ ЖЕСТОВ", panel_x+12, panel_y+20, size=11, color=C_PINK_DUSTY)
    total_str = f"всего: {len(state.history)}"
    tw, _ = text_size(total_str, 11)
    put_text(frame, total_str, panel_x + PANEL_W - tw - 12, panel_y+20, size=11, color=C_PINK_DUSTY)
    cv2.line(frame, (panel_x+12, panel_y+26), (panel_x+PANEL_W-12, panel_y+26), (60, 42, 55), 1)

    # Строки
    for i, (lbl, conf, ts) in enumerate(visible):
        ry        = panel_y + HEADER_H + i * ROW_H + ROW_H - 4
        is_latest = (i == len(visible) - 1)

        if is_latest:
            draw_rect(frame,
                      panel_x + 6, ry - ROW_H + 4,
                      PANEL_W - 12, ROW_H - 2,
                      (60, 35, 45), alpha=0.65, radius=6)

        dot_color = rgb2bgr(C_ACCENT if is_latest else C_MUTED)
        cv2.circle(frame, (panel_x + 20, ry - 8), 4, dot_color,
                   -1 if is_latest else 1)

        fade      = max(0.35, 1.0 - (len(visible) - 1 - i) * 0.09)
        txt_c     = tuple(int(c * fade) for c in C_WHITE)
        acc_c     = tuple(int(c * fade) for c in C_ACCENT)
        muted_c   = tuple(int(c * fade) for c in C_MUTED)

        put_text(frame, lbl.upper(), panel_x+32, ry, size=13,
                 color=txt_c, bold=is_latest)

        conf_str   = f"{conf:.0f}%"
        tw, _      = text_size(conf_str, 12)
        put_text(frame, conf_str, panel_x + PANEL_W - 52 - tw, ry,
                 size=12, color=acc_c)

        put_text(frame, ts, panel_x + PANEL_W - 48, ry,
                 size=10, color=muted_c)

    # Подпись
    saved_str = f"сохранено → {HISTORY_FILE}"
    put_text(frame, saved_str, panel_x+12,
             panel_y + panel_h - 4, size=10, color=(100, 70, 80))

    # ── Вспышка ─────────────────────────────────────────────────────────────
    elapsed = time.time() - state.flash_timer
    if elapsed < 0.8 and state.flash_label:
        bt = max(1, int(6 * (1 - elapsed / 0.8)))
        cv2.rectangle(frame, (bt, bt), (W - bt, H - bt), rgb2bgr(C_ACCENT), bt)

        label_up = state.flash_label.upper()
        fs       = 52
        tw, th   = text_size(label_up, fs, bold=True)
        tx = (W - tw) // 2
        ty = (H + th) // 2 - 30

        fade_k  = max(0.0, 1 - elapsed / 0.8)
        flash_c = tuple(int(c * fade_k) for c in C_ACCENT)
        shadow  = (60, 40, 50)

        # Тень
        put_text(frame, label_up, tx+3, ty+3, size=fs, color=shadow, bold=True)
        # Текст
        put_text(frame, label_up, tx, ty,     size=fs, color=flash_c, bold=True)

        conf_str = f"{state.confidence:.1f}%"
        cw, _    = text_size(conf_str, 26)
        put_text(frame, conf_str, (W - cw) // 2, ty + 46,
                 size=26, color=C_PINK_LIGHT)

    # ── Нижняя строка ───────────────────────────────────────────────────────
    draw_rect(frame, 0, H-36, W, 36, C_DARK, alpha=0.85, radius=0)
    hint    = "[P] Распознать    [C] Очистить историю    [Q] Выход"
    hw, _   = text_size(hint, 12)
    put_text(frame, hint, (W - hw) // 2, H - 10, size=12, color=C_PINK_DUSTY)

# ─── Главный цикл ────────────────────────────────────────────────────────────
def main():
    print(f"🌸 Пастельная красно-розовая тема активирована 🌸")
    print(f"  Используется шрифт: {_FONT_PATH or 'встроенный PIL'}")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("✗ Не удалось открыть камеру")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    state = UIState()
    print(f"\n  [P] — Распознать жест")
    print(f"  [C] — Очистить историю на экране")
    print(f"  [Q] — Выход")
    print(f"\n  История сохраняется в: {HISTORY_FILE}\n")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        fps   = state.update_fps()

        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)
        state.hand_detected = bool(results.multi_hand_landmarks)

        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS,
                                   LANDMARK_STYLE, CONNECTION_STYLE)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('p'):
            if results.multi_hand_landmarks:
                feats       = extract_features(results.multi_hand_landmarks[0])
                label, conf = get_prediction(model, feats)
                state.set_result(label, conf)
                print(f"  ▶ {label}  ({conf:.1f}%)")
            else:
                print("  ✗ Рука не обнаружена")
        elif key == ord('c'):
            state.history.clear()
            state.session_count = 0
            print("  ✓ История очищена")

        draw_ui(frame, state, fps)
        cv2.imshow("Gesture Vision 🌸", frame)

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n🌸 Программа завершена. История сохранена в: {HISTORY_FILE}")

if __name__ == "__main__":
    main()
