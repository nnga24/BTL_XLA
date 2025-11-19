
import pygame, sys, os, io
import numpy as np
from PIL import Image
import cv2
import tensorflow as tf
import tkinter as tk
from tkinter import filedialog

# Models
MNIST_MODEL_PATH = os.path.join("models", "mnist_cnn.h5")
SHAPES_MODEL_PATH = os.path.join("models", "shapes_mobilenetv2.h5")
ASSETS_DIR = "assets"
BG_PATH = os.path.join(ASSETS_DIR, "bg.png")


CANVAS_SIZE = 320
BUTTON_W, BUTTON_H = 140, 44
PADDING_X = 28

# Load models
mnist_model = None
shapes_model = None
if os.path.exists(MNIST_MODEL_PATH):
    try:
        mnist_model = tf.keras.models.load_model(MNIST_MODEL_PATH)
        print("Loaded MNIST model")
    except Exception as e:
        print("Cannot load MNIST model:", e)
else:
    print("MNIST model not found at", MNIST_MODEL_PATH)

if os.path.exists(SHAPES_MODEL_PATH):
    try:
        shapes_model = tf.keras.models.load_model(SHAPES_MODEL_PATH)
        print("Loaded Shapes model")
    except Exception as e:
        print("Cannot load Shapes model:", e)
else:
    print("Shapes model not found at", SHAPES_MODEL_PATH)

# MNIST preprocess
def preprocess_mnist_from_pil(pil_img):
    arr = np.array(pil_img).astype(np.uint8)
    _, bw = cv2.threshold(arr, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if bw.mean() > 127:
        bw = 255 - bw
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel, iterations=1)
    coords = cv2.findNonZero(bw)
    if coords is None:
        final = np.zeros((28,28), dtype=np.uint8)
        return final.reshape(1,28,28,1).astype('float32')
    x,y,w,h = cv2.boundingRect(coords)
    digit = bw[y:y+h, x:x+w]
    h0,w0 = digit.shape
    if h0 > w0:
        new_h = 20
        new_w = max(1, int(round(w0 * (20.0 / h0))))
    else:
        new_w = 20
        new_h = max(1, int(round(h0 * (20.0 / w0))))
    digit_resized = cv2.resize(digit, (new_w,new_h), interpolation=cv2.INTER_AREA)
    padded = np.zeros((20,20), dtype=np.uint8)
    x_off = (20-new_w)//2; y_off = (20-new_h)//2
    padded[y_off:y_off+new_h, x_off:x_off+new_w] = digit_resized
    final = np.zeros((28,28), dtype=np.uint8)
    final[4:24,4:24] = padded
    cy, cx = np.where(final>0)
    if len(cx)>0:
        cx_mean = np.mean(cx); cy_mean = np.mean(cy)
        shiftx = int(round(final.shape[1]/2.0 - cx_mean)); shifty = int(round(final.shape[0]/2.0 - cy_mean))
        M = np.float32([[1,0,shiftx],[0,1,shifty]])
        final = cv2.warpAffine(final, M, (final.shape[1], final.shape[0]), borderValue=0)
    final = final.astype('float32')/255.0
    return final.reshape(1,28,28,1)

# Shape detection
def detect_rectangle_by_contours(img_bgr, min_area=1200, approx_eps_ratio=0.02):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    edged = cv2.Canny(blur, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
    edged = cv2.morphologyEx(edged, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rects = []
    H,W = img_bgr.shape[:2]
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area: continue
        peri = cv2.arcLength(cnt, True)
        eps = approx_eps_ratio * peri
        approx = cv2.approxPolyDP(cnt, eps, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            x,y,w,h = cv2.boundingRect(approx)
            if w < 0.04*W or h < 0.04*H:
                continue
            aspect = float(w)/float(h) if h>0 else 0
            rects.append((x,y,w,h,approx,area,aspect))
    rects = sorted(rects, key=lambda r: r[5], reverse=True)
    return rects

def detect_circle_hough(img_bgr, param1=110, param2=25, minRadius=6):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (9,9), 1.5)
    circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=30,
                               param1=param1, param2=param2, minRadius=minRadius,
                               maxRadius=int(min(img_bgr.shape[:2]) / 2))
    if circles is None:
        return []
    circles = np.round(circles[0,:]).astype(int)
    return [(int(x), int(y), int(r)) for (x,y,r) in circles]

def predict_shape_whole(img_bgr):
    if shapes_model is None:
        return {"label": None, "prob": 0.0, "method": "none"}
    rects = detect_rectangle_by_contours(img_bgr, min_area=1200)
    if len(rects) > 0:
        x,y,w,h,approx,area,aspect = rects[0]
        aspect_score = max(0.0, 1.0 - abs(aspect - 1.0))
        area_ratio = area / (img_bgr.shape[0]*img_bgr.shape[1])
        area_score = min(1.0, area_ratio * 6.0)
        conf = 0.45*aspect_score + 0.55*area_score
        conf = float(min(0.99, max(0.2, conf)))
        return {"label":"square", "prob":conf, "method":"contour", "bbox":(x,y,w,h)}
    circles = detect_circle_hough(img_bgr)
    if len(circles) > 0:
        circles = sorted(circles, key=lambda c: c[2], reverse=True)
        _,_,r = circles[0]
        conf = min(0.99, 0.35 + 0.01 * r)
        return {"label":"circle", "prob":float(conf), "method":"hough", "circles":circles}
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_r = cv2.resize(img_rgb, (224,224)).astype('float32')/255.0
    pred = shapes_model.predict(np.expand_dims(img_r,0))[0]
    idx = int(np.argmax(pred)); prob = float(np.max(pred))
    label = "circle" if idx==0 else "square"
    return {"label":label, "prob":prob, "method":"clf", "pred_vector":pred}

# Pygame GUI init
pygame.init()
FPS = 30
W = 820
H = 640
screen = pygame.display.set_mode((W,H))
pygame.display.set_caption("Nhận dạng số và hình dạng cơ bản")
clock = pygame.time.Clock()

# Font setup
def load_ttf_font(preferred_paths, size):
    for p in preferred_paths:
        if os.path.exists(p):
            try:
                return pygame.font.Font(p, size)
            except Exception:
                pass
    try:
        return pygame.font.SysFont(None, size)
    except:
        return pygame.font.Font(None, size)

PREFERRED_TTFS = [
    os.path.join("assets", "Inter-Regular.ttf"),
    os.path.join("assets", "Roboto-Regular.ttf"),
    "C:\\Windows\\Fonts\\Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
]
font = load_ttf_font(PREFERRED_TTFS, 28)
smallf = load_ttf_font(PREFERRED_TTFS, 18)

# Colors
BG = (18,24,40)
CARD = (14,20,34)
ACC = (22,160,133)
PBLUE = (32,123,220)
WHITE = (255,255,255)
LIGHT = (230,240,250)
TEXT = (240,240,245)

# Panels positions
gap = 60  # khoảng cách giữa hai canvas
panel_w = 320
panel_h = 320
total_width = panel_w*2 + gap
start_x = (W - total_width) // 2
left_x = start_x
right_x = start_x + panel_w + gap
top_y = 120

# Surfaces for canvas
canvas_left = pygame.Surface((panel_w, panel_h))
canvas_right = pygame.Surface((panel_w, panel_h))
canvas_left.fill((0,0,0))
canvas_right.fill((0,0,0))

# Drawing state
drawing_left = False
drawing_right = False
brush_left = 20
brush_right = 12
last_pos_left = None
last_pos_right = None

# Results
result_left = ""
result_right = ""

# Tkinter root for file dialog
root = tk.Tk()
root.withdraw()

def pil_from_surface(surf):
    data = pygame.image.tostring(surf, "RGB")
    img = Image.frombytes("RGB", surf.get_size(), data)
    return img

def predict_digit_from_canvas(surf):
    if mnist_model is None:
        return "MNIST model missing"
    pil = pil_from_surface(surf).convert("L")
    pil = pil.resize((140,140), Image.LANCZOS)
    inp = preprocess_mnist_from_pil(pil)
    pred = mnist_model.predict(inp)[0]
    cls = int(np.argmax(pred)); p = float(pred[cls])
    return f"{cls}"

def predict_digit_from_file(path):
    if mnist_model is None:
        return "MNIST model missing"
    pil = Image.open(path).convert("L")
    pil = pil.resize((140,140), Image.LANCZOS)
    inp = preprocess_mnist_from_pil(pil)
    pred = mnist_model.predict(inp)[0]
    cls = int(np.argmax(pred)); p = float(pred[cls])
    return f"{cls}"

def predict_shape_from_canvas(surf):
    pil = pil_from_surface(surf).convert("RGB")
    arr = np.array(pil)[:,:,::-1]
    r = predict_shape_whole(arr)
    if r["label"] is None:
        return "No result"
    return f"{r['label']}"

def predict_shape_from_file(path):
    if shapes_model is None:
        return "Shapes model missing", None
    pil = Image.open(path).convert("RGB")
    arr = np.array(pil)[:,:,::-1]
    r = predict_shape_whole(arr)
    return r, arr

# Buttons positions
btn_y = top_y + panel_h + 24
btn_left_predict = pygame.Rect(left_x,btn_y,BUTTON_W, BUTTON_H)
btn_left_upload = pygame.Rect(left_x + panel_w - BUTTON_W,btn_y,BUTTON_W, BUTTON_H)
btn_right_predict = pygame.Rect(right_x,btn_y,BUTTON_W, BUTTON_H)
btn_right_upload = pygame.Rect(right_x + panel_w - BUTTON_W,btn_y,BUTTON_W, BUTTON_H)
btn_clear = pygame.Rect((W//2 - 160), top_y + panel_h + BUTTON_H + 65, 320, BUTTON_H)

def draw_button(rect, text, color_bg, color_text=(0,0,0)):
    pygame.draw.rect(screen, color_bg, rect, border_radius=12)
    txt = smallf.render(text, True, color_text)
    screen.blit(txt, (rect.x + (rect.w - txt.get_width())//2, rect.y + (rect.h - txt.get_height())//2))

# --- load background (if present); character removed ---
bg_img = None
if os.path.exists(BG_PATH):
    try:
        bg_img = pygame.image.load(BG_PATH).convert()
        bg_img = pygame.transform.smoothscale(bg_img, (W, H))
        print("Loaded background:", BG_PATH)
    except Exception as e:
        print("Cannot load background:", e)

# Main loop
running = True
while running:
    clock.tick(FPS)
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        elif event.type == pygame.MOUSEBUTTONDOWN:
            mx,my = event.pos
            # check canvas left
            if (left_x <= mx <= left_x+panel_w) and (top_y <= my <= top_y+panel_h):
                drawing_left = True
                last_pos_left = (mx - left_x, my - top_y)
                pygame.draw.circle(canvas_left, WHITE, last_pos_left, max(2, brush_left//2))
            # check canvas right
            elif (right_x <= mx <= right_x+panel_w) and (top_y <= my <= top_y+panel_h):
                drawing_right = True
                last_pos_right = (mx - right_x, my - top_y)
                pygame.draw.circle(canvas_right, WHITE, last_pos_right, max(2, brush_right//3))

            # button clicks
            if btn_left_predict.collidepoint(event.pos):
                result_left = "Dự đoán..."
                pygame.display.flip()
                try:
                    predtxt = predict_digit_from_canvas(canvas_left)
                    result_left = "Số dự doán là: " + predtxt
                except Exception as e:
                    result_left = "Error: " + str(e)

            if btn_right_predict.collidepoint(event.pos):
                result_right = "Dự đoán..."
                pygame.display.flip()
                try:
                    predtxt = predict_shape_from_canvas(canvas_right)
                    result_right = "Hình dự đoán là: " + predtxt
                except Exception as e:
                    result_right = "Error: " + str(e)

            if btn_left_upload.collidepoint(event.pos):
                path = filedialog.askopenfilename(filetypes=[("Image files","*.png;*.jpg;*.jpeg")])
                if path:
                    try:
                        r = predict_digit_from_file(path)
                        result_left = "Số: " + r
                        # preview onto left canvas
                        im = Image.open(path).convert("L").resize((panel_w, panel_h))
                        if im.mode != "RGB":
                            im = im.convert("RGB")
                        data = im.tobytes()
                        pyimage = pygame.image.fromstring(data, im.size, im.mode)
                        canvas_left.blit(pyimage, (0,0))
                    except Exception as e:
                        result_left = "Error upload: " + str(e)

            if btn_right_upload.collidepoint(event.pos):
                path = filedialog.askopenfilename(filetypes=[("Image files","*.png;*.jpg;*.jpeg")])
                if path:
                    try:
                        r, arr = predict_shape_from_file(path)
                        # overlay bbox if contour method
                        if isinstance(r, dict) and r.get("method")=="contour" and "bbox" in r:
                            x,y,w_,h_, = r["bbox"]
                            overlay = arr.copy()
                            cv2.rectangle(overlay, (x,y), (x+w_, y+h_), (0,255,0), 4)
                            im = Image.fromarray(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)).resize((panel_w, panel_h))
                        else:
                            im = Image.open(path).convert("RGB").resize((panel_w, panel_h))
                        data = im.tobytes()
                        pyimage = pygame.image.fromstring(data, im.size, im.mode)
                        canvas_right.blit(pyimage, (0,0))
                        if isinstance(r, dict):
                            result_right = f"HÌNH: {r['label']}"
                        else:
                            result_right = f"HÌNH: {r}"
                    except Exception as e:
                        result_right = "Error upload: " + str(e)

            if btn_clear.collidepoint(event.pos):
                canvas_left.fill((0,0,0))
                canvas_right.fill((0,0,0))
                result_left = " "
                result_right = " "

        elif event.type == pygame.MOUSEBUTTONUP:
            drawing_left = False
            drawing_right = False
            last_pos_left = None
            last_pos_right = None

        elif event.type == pygame.MOUSEMOTION:
            mx,my = event.pos
            if drawing_left:
                rx = mx - left_x
                ry = my - top_y
                if 0 <= rx < panel_w and 0 <= ry < panel_h:
                    cur = (int(rx), int(ry))
                    if last_pos_left is not None:
                        pygame.draw.line(canvas_left, WHITE, last_pos_left, cur, brush_left)
                    else:
                        pygame.draw.circle(canvas_left, WHITE, cur, brush_left//2)
                    last_pos_left = cur
            if drawing_right:
                rx = mx - right_x
                ry = my - top_y
                if 0 <= rx < panel_w and 0 <= ry < panel_h:
                    cur = (int(rx), int(ry))
                    if last_pos_right is not None:
                        pygame.draw.line(canvas_right, WHITE, last_pos_right, cur, max(2, brush_right))
                    else:
                        pygame.draw.circle(canvas_right, WHITE, cur, max(2, brush_right//3))
                    last_pos_right = cur

    # Draw UI
    if bg_img is not None:
        screen.blit(bg_img, (0,0))
    else:
        screen.fill(BG)


    # title
    title_surf = font.render("Nhận dạng số và hình dạng cơ bản", True, (255,210,90))
    screen.blit(title_surf, (W//2 - title_surf.get_width()//2, 18))

    # left canvas border & blit
    pygame.draw.rect(screen, (80,120,180), (left_x-6, top_y-6, panel_w+12, panel_h+12), border_radius=6)
    screen.blit(canvas_left, (left_x, top_y))

    # right canvas border & blit
    pygame.draw.rect(screen, (80,120,180), (right_x-6, top_y-6, panel_w+12, panel_h+12), border_radius=6)
    screen.blit(canvas_right, (right_x, top_y))

    # buttons row
    draw_button(btn_left_predict, "Dự đoán số", (102, 204, 153), color_text=(0,0,0))
    draw_button(btn_left_upload, "Upload", (255,255,255), color_text=(10,60,120))
    draw_button(btn_right_predict, "Dự đoán hình", (102, 204, 153), color_text=(0,0,0))
    draw_button(btn_right_upload, "Upload", (255,255,255), color_text=(10,60,120))

    # Clear button below
    draw_button(btn_clear, "XÓA", (235,110,90), color_text=(255,255,255))

    # results text
    rl_surf = smallf.render(result_left, True, (0, 0, 0))
    rr_surf = smallf.render(result_right, True, (0, 0, 0))
    screen.blit(rl_surf, (left_x, top_y + panel_h + BUTTON_H + 40))
    screen.blit(rr_surf, (right_x, top_y + panel_h + BUTTON_H + 40))

    pygame.display.flip()

pygame.quit()
sys.exit()
