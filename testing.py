from tkinter import *
from tkinter import font as tkfont
from PIL import Image, ImageTk, ImageDraw, ImageFilter, ImageEnhance
import os
import cv2
import numpy as np
import sys
import tensorflow as tf

# ══════════════════════════════════════════════════════════
#  BACKEND  —  completely unchanged from original
# ══════════════════════════════════════════════════════════
MODEL_NAME = 'inference_graph'
IMAGE_NAME  = '1.jpg'

tf.gfile = tf.io.gfile
sys.path.append("..")
from utils import label_map_util
from utils import visualization_utils as vis_util

CWD_PATH       = os.getcwd()
PATH_TO_CKPT   = os.path.join(CWD_PATH, MODEL_NAME, 'frozen_inference_graph.pb')
PATH_TO_LABELS = os.path.join(CWD_PATH, 'training', 'labelmap.pbtxt')
PATH_TO_IMAGE  = os.path.join(CWD_PATH, IMAGE_NAME)
NUM_CLASSES    = 1

MODEL_AVAILABLE = False
sess = None
image_tensor = None
detection_boxes = None
detection_scores = None
detection_classes = None
num_detections = None
category_index = {}
detection_graph = None

try:
    label_map      = label_map_util.load_labelmap(PATH_TO_LABELS)
    categories     = label_map_util.convert_label_map_to_categories(
                         label_map, max_num_classes=NUM_CLASSES, use_display_name=True)
    category_index = label_map_util.create_category_index(categories)

    detection_graph = tf.Graph()
    with detection_graph.as_default():
        od_graph_def = tf.compat.v1.GraphDef()
        with tf.compat.v2.io.gfile.GFile(PATH_TO_CKPT, 'rb') as fid:
            serialized_graph = fid.read()
            od_graph_def.ParseFromString(serialized_graph)
            tf.import_graph_def(od_graph_def, name='')
        sess = tf.compat.v1.Session(graph=detection_graph)
        image_tensor      = detection_graph.get_tensor_by_name('image_tensor:0')
        detection_boxes   = detection_graph.get_tensor_by_name('detection_boxes:0')
        detection_scores  = detection_graph.get_tensor_by_name('detection_scores:0')
        detection_classes = detection_graph.get_tensor_by_name('detection_classes:0')
        num_detections    = detection_graph.get_tensor_by_name('num_detections:0')
    MODEL_AVAILABLE = True
    print("[OK] Model loaded successfully")
except Exception as e:
    print(f"[WARNING] Model not available - running in demo mode")
    MODEL_AVAILABLE = False

default = r'/home/pi/Desktop/Dental Cavity Detection/object_detection/xrays0'
exe     = ('jpg', 'png', 'jpeg')
List    = []

try:
    if os.path.exists(default):
        List = [f for f in os.listdir(default) if f.endswith(exe)]
except:
    pass

if not List:
    try:
        current_dir_images = [f for f in os.listdir(CWD_PATH) if f.lower().endswith(exe)]
        if current_dir_images:
            List = current_dir_images
            default = CWD_PATH
    except:
        pass

if not List:
    print("[INFO] Creating demo X-ray placeholder image...")
    demo_img = Image.new("L", (400, 400), color=128)
    demo_path = os.path.join(CWD_PATH, "demo_xray.jpg")
    demo_img.save(demo_path)
    List = ["demo_xray.jpg"]
    default = CWD_PATH


# ══════════════════════════════════════════════════════════
#  PREMIUM DESIGN TOKENS
# ══════════════════════════════════════════════════════════

# ── Dark sidebar palette ─────────────────────────────────
NAVY         = "#07111E"       # sidebar base (near-black navy)
NAVY_HOVER   = "#0F1F31"       # sidebar hover
NAVY_SECTION = "#0D1C2E"       # section bg
NAVY_LINE    = "#162333"       # dividers
NAVY_BORDER  = "#1D3049"       # card borders in sidebar

# ── Content palette ──────────────────────────────────────
SURFACE      = "#EAF0F7"       # main bg (blue-tinted white)
SURFACE_2    = "#F2F6FB"       # card inner bg
PANEL_BG     = "#FFFFFF"
HEADER_BG    = "#FFFFFF"

# ── Brand blues ──────────────────────────────────────────
BLUE_DEEP    = "#1252A3"
BLUE_MID     = "#1D6DD4"
BLUE_BRIGHT  = "#3A87E8"
BLUE_LIGHT   = "#EAF1FB"
BLUE_XLIGHT  = "#F4F8FD"

# ── Stage accent colors ──────────────────────────────────
TEAL         = "#0A8A7A"
TEAL_DARK    = "#065C52"
TEAL_LIGHT   = "#E5F4F2"
AMBER        = "#B86D00"
AMBER_DARK   = "#7A4800"
AMBER_LIGHT  = "#FCF3E5"
EMERALD      = "#0B7244"
EMERALD_DARK = "#074D2E"
EMERALD_LIGHT= "#E5F3EC"
RED_SOFT     = "#B83232"
RED_LIGHT    = "#FDECEC"

# ── Borders & shadows ────────────────────────────────────
BORDER_LIGHT = "#DAE4F0"
BORDER_MED   = "#C2D0E2"
SHADOW_A     = "#C5D3E5"       # card shadow (right+bottom)
SHADOW_B     = "#D8E3EF"       # lighter shadow

# ── Text ─────────────────────────────────────────────────
TEXT_PRIM    = "#0F1E2E"
TEXT_SEC     = "#4A5F78"
TEXT_MUTED   = "#8098B3"
TEXT_WHITE   = "#FFFFFF"
TEXT_NAV     = "#7E9BB8"       # sidebar normal
TEXT_NAV_BRT = "#C4D8EE"       # sidebar bright
TEXT_NAV_HDR = "#3E6A9A"       # sidebar section heading

# ── Stage registry ───────────────────────────────────────
STAGES = [
    {
        "label":   "Original X-Ray",
        "short":   "ORIGINAL",
        "color":   BLUE_DEEP,
        "dark":    "#0B3A7A",
        "light":   BLUE_LIGHT,
        "xlight":  BLUE_XLIGHT,
        "icon":    "01",
        "letter":  "X",
        "desc":    "Source radiograph",
        "nav_lbl": "Original Scan",
        "nav_sub": "Source radiograph loaded",
    },
    {
        "label":   "Grayscale",
        "short":   "GRAYSCALE",
        "color":   TEAL,
        "dark":    TEAL_DARK,
        "light":   TEAL_LIGHT,
        "xlight":  "#F0FAF8",
        "icon":    "02",
        "letter":  "G",
        "desc":    "Luminance extraction",
        "nav_lbl": "Grayscale View",
        "nav_sub": "Luminance channel isolated",
    },
    {
        "label":   "Gamma Corrected",
        "short":   "GAMMA",
        "color":   AMBER,
        "dark":    AMBER_DARK,
        "light":   AMBER_LIGHT,
        "xlight":  "#FEF9F2",
        "icon":    "03",
        "letter":  "γ",
        "desc":    "Exposure enhancement",
        "nav_lbl": "Gamma Corrected",
        "nav_sub": "γ = 1.5 applied",
    },
    {
        "label":   "Cavity Detection",
        "short":   "DETECT",
        "color":   EMERALD,
        "dark":    EMERALD_DARK,
        "light":   EMERALD_LIGHT,
        "xlight":  "#F0FAF5",
        "icon":    "04",
        "letter":  "D",
        "desc":    "AI analysis result",
        "nav_lbl": "Cavity Detection",
        "nav_sub": "SSD MobileNet V2 inference",
    },
]

# ── Window dimensions ────────────────────────────────────
WIN_W    = 1400
WIN_H    = 900
SIDE_W   = 228
HEADER_H = 70
STATUS_H = 36
IMG_W    = 460
IMG_H    = 298


# ══════════════════════════════════════════════════════════
#  ROOT
# ══════════════════════════════════════════════════════════
root = Tk()
root.title("DentalVision  —  Radiographic Analysis System")
root.geometry(f"{WIN_W}x{WIN_H}")
root.configure(bg=NAVY)
root.resizable(True, True)


# ══════════════════════════════════════════════════════════
#  FONTS
# ══════════════════════════════════════════════════════════
def best(families, size, weight="normal"):
    avail = tkfont.families()
    for f in families:
        if f in avail:
            return (f, size, weight)
    return ("Helvetica", size, weight)

F_TITLE    = best(["Segoe UI","SF Pro Display","Helvetica Neue","Arial"], 17, "bold")
F_HEADER   = best(["Segoe UI","SF Pro Display","Helvetica Neue","Arial"], 11, "bold")
F_LABEL    = best(["Segoe UI","SF Pro Text","Helvetica Neue","Arial"],    9,  "bold")
F_BODY     = best(["Segoe UI","SF Pro Text","Helvetica Neue","Arial"],    10)
F_SMALL    = best(["Segoe UI","SF Pro Text","Helvetica Neue","Arial"],    8)
F_TINY     = best(["Segoe UI","SF Pro Text","Helvetica Neue","Arial"],    7)
F_MONO     = best(["Consolas","SF Mono","Menlo","Courier New","Courier"], 8)
F_NUM      = best(["Segoe UI","SF Pro Display","Helvetica Neue","Arial"], 28, "bold")
F_BTN      = best(["Segoe UI","SF Pro Text","Helvetica Neue","Arial"],    9,  "bold")
F_STAGE_N  = best(["Segoe UI","SF Pro Display","Helvetica Neue","Arial"], 12, "bold")
F_NAV_HDR  = best(["Segoe UI","SF Pro Text","Helvetica Neue","Arial"],    7,  "bold")
F_NAV_LBL  = best(["Segoe UI","SF Pro Text","Helvetica Neue","Arial"],    10, "bold")
F_NAV_SUB  = best(["Segoe UI","SF Pro Text","Helvetica Neue","Arial"],    8)
F_BADGE    = best(["Segoe UI","SF Pro Display","Helvetica Neue","Arial"], 9,  "bold")
F_ICON     = best(["Segoe UI Symbol","Segoe UI","SF Pro Text","Arial"],   12)


# ══════════════════════════════════════════════════════════
#  SIDEBAR ACCENT LIGHT COLORS (dark variants for dark bg)
# ══════════════════════════════════════════════════════════
def sidebar_icon_bg(color):
    """Return a dark-mode pill background for a given accent color."""
    m = {
        BLUE_DEEP:  "#0D2440",
        AMBER:      "#271400",
        TEAL:       "#022820",
        EMERALD:    "#022018",
        RED_SOFT:   "#280808",
    }
    return m.get(color, "#0D2440")


# ══════════════════════════════════════════════════════════
#  PLACEHOLDER IMAGE  (professional reticle style)
# ══════════════════════════════════════════════════════════
def make_placeholder(w, h, stage_idx):
    s = STAGES[stage_idx]
    bg_color = s["xlight"]
    img = Image.new("RGB", (w, h), bg_color)
    draw = ImageDraw.Draw(img)
    color = s["color"]
    cx, cy = w // 2, h // 2

    # Fine grid
    for x in range(0, w, 28):
        draw.line([x, 0, x, h], fill=s["light"], width=1)
    for y in range(0, h, 28):
        draw.line([0, y, w, y], fill=s["light"], width=1)

    # Corner brackets (medical crosshair corners)
    sz, gap = 18, 5
    corners = [(0, 0), (w, 0), (0, h), (w, h)]
    offsets = [(1, 1), (-1, 1), (1, -1), (-1, -1)]
    for (cx2, cy2), (dx, dy) in zip(corners, offsets):
        x0 = cx2 + dx * gap
        y0 = cy2 + dy * gap
        draw.line([x0, y0, x0 + dx * sz, y0], fill=color + "60", width=1)
        draw.line([x0, y0, x0, y0 + dy * sz], fill=color + "60", width=1)

    # Center reticle rings
    for r, alpha in [(56, "18"), (38, "28"), (22, "38")]:
        draw.ellipse([cx - r, cy - r, cx + r, cy + r],
                     outline=color + alpha, width=1)

    # Crosshair dashes
    seg = 6
    for i in range(-70, 70, seg * 2):
        if abs(i) > 8:
            draw.line([cx + i, cy, cx + i + seg, cy], fill=color + "50", width=1)
            draw.line([cx, cy + i, cx, cy + i + seg], fill=color + "50", width=1)

    # Center dot
    draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=color + "90")

    # Stage label watermark (bottom-right)
    lbl = f"STAGE {s['icon']}"
    draw.text((w - 52, h - 16), lbl, fill=color + "40")

    return ImageTk.PhotoImage(img)


# ══════════════════════════════════════════════════════════
#  MAIN LAYOUT SKELETON
# ══════════════════════════════════════════════════════════

# Sidebar (dark navy, LEFT side)
sidebar = Frame(root, bg=NAVY, width=SIDE_W)
sidebar.pack(side=LEFT, fill=Y)
sidebar.pack_propagate(False)

# 1px glow line between sidebar and content
Frame(root, bg=NAVY_BORDER, width=1).pack(side=LEFT, fill=Y)

# Right section (white header + grey content + white statusbar)
right = Frame(root, bg=SURFACE)
right.pack(side=LEFT, fill=BOTH, expand=True)

# Header
header = Frame(right, bg=HEADER_BG, height=HEADER_H)
header.pack(side=TOP, fill=X)
header.pack_propagate(False)

Frame(right, bg=BORDER_LIGHT, height=1).pack(side=TOP, fill=X)

# Content
content = Frame(right, bg=SURFACE)
content.pack(side=TOP, fill=BOTH, expand=True)

# Status bar
Frame(right, bg=BORDER_LIGHT, height=1).pack(side=BOTTOM, fill=X)
statusbar = Frame(right, bg=HEADER_BG, height=STATUS_H)
statusbar.pack(side=BOTTOM, fill=X)
statusbar.pack_propagate(False)


# ══════════════════════════════════════════════════════════
#  SIDEBAR  CONTENTS
# ══════════════════════════════════════════════════════════

# ── Logo area ───────────────────────────────────────────
logo_strip = Frame(sidebar, bg=NAVY, height=HEADER_H)
logo_strip.pack(fill=X, side=TOP)
logo_strip.pack_propagate(False)

logo_inner = Frame(logo_strip, bg=NAVY)
logo_inner.pack(side=LEFT, padx=16, pady=0, fill=Y)

# Canvas logo mark
logo_c = Canvas(logo_inner, width=34, height=34, bg=NAVY, highlightthickness=0)
logo_c.pack(side=LEFT, padx=(0, 11), pady=18)
# Outer ring
logo_c.create_oval(1, 1, 33, 33, outline=BLUE_BRIGHT, width=1, fill="#0D1F34")
# Inner ring
logo_c.create_oval(8, 8, 26, 26, outline=BLUE_BRIGHT, width=1, fill=NAVY)
# Crosshairs
logo_c.create_line(17, 1, 17, 33, fill=BLUE_BRIGHT, width=1)
logo_c.create_line(1, 17, 33, 17, fill=BLUE_BRIGHT, width=1)
# Center dot
logo_c.create_oval(14, 14, 20, 20, fill=BLUE_BRIGHT, outline="")

lbl_col = Frame(logo_inner, bg=NAVY)
lbl_col.pack(side=LEFT, pady=18)
Label(lbl_col, text="DentalVision", bg=NAVY, fg=TEXT_WHITE,
      font=F_TITLE).pack(anchor=W)
Label(lbl_col, text="RADIOGRAPHIC ANALYSIS", bg=NAVY,
      fg=TEXT_NAV, font=F_TINY).pack(anchor=W, pady=(1, 0))

# Bottom border of logo area
Frame(sidebar, bg=NAVY_LINE, height=1).pack(fill=X)


# ── Section header factory ───────────────────────────────
def nav_section(title):
    Frame(sidebar, bg=NAVY, height=14).pack(fill=X)
    hdr_row = Frame(sidebar, bg=NAVY, padx=16)
    hdr_row.pack(fill=X)
    # Colored left tick
    Frame(hdr_row, bg=TEXT_NAV_HDR, width=2, height=10).pack(side=LEFT, padx=(0, 7))
    Label(hdr_row, text=title, bg=NAVY, fg=TEXT_NAV_HDR,
          font=F_NAV_HDR).pack(side=LEFT)
    Frame(sidebar, bg=NAVY, height=4).pack(fill=X)


# ── Nav button factory ───────────────────────────────────
def nav_btn(icon_char, label_text, sub_text, cmd, accent=BLUE_DEEP, danger=False):
    acc = RED_SOFT if danger else accent

    outer = Frame(sidebar, bg=NAVY, cursor="hand2")
    outer.pack(fill=X)

    # Left indicator bar (hidden default → colored on hover)
    bar = Frame(outer, bg=NAVY, width=3)
    bar.pack(side=LEFT, fill=Y)

    # Main button body
    body = Frame(outer, bg=NAVY, padx=13, pady=9)
    body.pack(side=LEFT, fill=X, expand=True)

    row = Frame(body, bg=NAVY)
    row.pack(fill=X)

    # Icon pill
    pill_bg = sidebar_icon_bg(acc)
    pill = Frame(row, bg=pill_bg, padx=6, pady=3)
    pill.pack(side=LEFT, padx=(0, 10))
    Label(pill, text=icon_char, bg=pill_bg, fg=acc,
          font=F_ICON).pack()

    # Labels
    lbl = Label(row, text=label_text, bg=NAVY, fg=TEXT_NAV_BRT, font=F_NAV_LBL)
    lbl.pack(side=LEFT)

    sub = Label(body, text=sub_text, bg=NAVY, fg=TEXT_NAV, font=F_NAV_SUB)
    sub.pack(anchor=W, pady=(2, 0))

    def _enter(e):
        for w in [outer, body, row, pill, lbl, sub]:
            try:
                w.config(bg=NAVY_HOVER)
            except Exception:
                pass
        bar.config(bg=acc)
        # Use light variant for hover state based on accent color
        light_map = {
            BLUE_DEEP: BLUE_LIGHT,
            TEAL: TEAL_LIGHT,
            AMBER: AMBER_LIGHT,
            EMERALD: EMERALD_LIGHT
        }
        pill_hover_bg = light_map.get(acc, BLUE_LIGHT)  # default to BLUE_LIGHT
        pill.config(bg=pill_hover_bg)
        # Clear old labels and add new one
        for w in pill.winfo_children():
            w.destroy()
        Label(pill, text=icon_char, bg=pill_hover_bg, fg=acc,
              font=F_ICON).pack()

    def _leave(e):
        for w in [outer, body, row, lbl, sub]:
            try:
                w.config(bg=NAVY)
            except Exception:
                pass
        bar.config(bg=NAVY)
        pill.config(bg=pill_bg)

    for w in [outer, bar, body, row, pill, lbl, sub]:
        w.bind("<Button-1>", lambda e, c=cmd: c())
        w.bind("<Enter>",    _enter)
        w.bind("<Leave>",    _leave)


# ── Navigation ───────────────────────────────────────────
nav_section("NAVIGATION")
nav_btn("←", "Previous Scan",   "Load prior radiograph",    lambda: back())
nav_btn("→", "Next Scan",       "Load next radiograph",     lambda: next_img())

# ── Image Processing ─────────────────────────────────────
nav_section("IMAGE PROCESSING")
nav_btn("γ", "Gamma Correction", "Apply γ = 1.5 to scan",   lambda: gamma(),     AMBER)
nav_btn("◧", "CLAHE Enhance",   "Local contrast boost",     lambda: clahe(),     TEAL)

# ── Analysis ─────────────────────────────────────────────
nav_section("ANALYSIS")
nav_btn("⊕", "Detect Cavities", "Run AI detection model",   lambda: detection(), EMERALD)

# ── Pipeline status mini-view ────────────────────────────
Frame(sidebar, bg=NAVY_LINE, height=1).pack(fill=X, pady=(14, 0))
Frame(sidebar, bg=NAVY, height=12).pack(fill=X)

pl_hdr = Frame(sidebar, bg=NAVY, padx=16)
pl_hdr.pack(fill=X)
Frame(pl_hdr, bg=TEXT_NAV_HDR, width=2, height=10).pack(side=LEFT, padx=(0, 7))
Label(pl_hdr, text="PIPELINE STAGES", bg=NAVY, fg=TEXT_NAV_HDR,
      font=F_NAV_HDR).pack(side=LEFT)
Frame(sidebar, bg=NAVY, height=8).pack(fill=X)

for i, s in enumerate(STAGES):
    row = Frame(sidebar, bg=NAVY, padx=16, pady=4)
    row.pack(fill=X)

    # Stage color dot
    c = Canvas(row, width=7, height=7, bg=NAVY, highlightthickness=0)
    c.create_oval(0, 0, 7, 7, fill=s["color"], outline="")
    c.pack(side=LEFT, padx=(0, 9))

    Label(row, text=s["nav_lbl"], bg=NAVY, fg=TEXT_NAV,
          font=F_NAV_SUB).pack(side=LEFT)

    # Stage number badge right-aligned
    pill2 = Frame(row, bg=s["xlight"])
    pill2.pack(side=RIGHT)
    Label(pill2, text=f" {s['icon']} ", bg=s["xlight"], fg=s["color"],
          font=F_TINY).pack(pady=1)

    # Connector line between stages
    if i < 3:
        cline = Frame(sidebar, bg=NAVY, padx=19)
        cline.pack(fill=X)
        Frame(cline, bg=NAVY_LINE, width=1, height=8).pack(side=LEFT)

# ── Spacer + Exit ─────────────────────────────────────────
Frame(sidebar, bg=NAVY).pack(fill=Y, expand=True)
Frame(sidebar, bg=NAVY_LINE, height=1).pack(fill=X)
Frame(sidebar, bg=NAVY, height=6).pack(fill=X)
nav_btn("✕", "Exit Application", "Close DentalVision", lambda: root.destroy(),
        danger=True)
Frame(sidebar, bg=NAVY, height=8).pack(fill=X)


# ══════════════════════════════════════════════════════════
#  HEADER  CONTENTS
# ══════════════════════════════════════════════════════════

# Left: page title block
hdr_title = Frame(header, bg=HEADER_BG)
hdr_title.pack(side=LEFT, padx=(22, 0), fill=Y)
Frame(hdr_title, bg=HEADER_BG, height=12).pack()
Label(hdr_title, text="Radiographic Analysis", bg=HEADER_BG,
      fg=TEXT_PRIM, font=F_HEADER).pack(anchor=W)
Label(hdr_title, text="Dental Cavity Detection System",
      bg=HEADER_BG, fg=TEXT_MUTED, font=F_TINY).pack(anchor=W, pady=(1, 0))

# Vertical separator
Frame(header, bg=BORDER_LIGHT, width=1).pack(side=LEFT, fill=Y, pady=16, padx=18)

# Center: pipeline indicator
pipe = Frame(header, bg=HEADER_BG)
pipe.pack(side=LEFT, fill=Y)
Frame(pipe, bg=HEADER_BG, height=14).pack()
inner_pipe = Frame(pipe, bg=HEADER_BG)
inner_pipe.pack(anchor=W)

for i, s in enumerate(STAGES):
    step = Frame(inner_pipe, bg=HEADER_BG)
    step.pack(side=LEFT)

    # Badge circle
    badge = Canvas(step, width=24, height=24, bg=HEADER_BG, highlightthickness=0)
    badge.create_oval(0, 0, 24, 24, fill=s["light"], outline=s["color"], width=1)
    badge.create_text(12, 12, text=s["icon"], fill=s["color"], font=F_TINY)
    badge.pack(side=LEFT, padx=(0, 6))

    Label(step, text=s["short"], bg=HEADER_BG, fg=s["color"],
          font=F_LABEL).pack(side=LEFT)

    if i < 3:
        # Arrow connector
        arrow = Label(inner_pipe, text="  ›  ", bg=HEADER_BG,
                      fg=TEXT_MUTED, font=F_BODY)
        arrow.pack(side=LEFT)

# Right: scan counter
hdr_right = Frame(header, bg=HEADER_BG)
hdr_right.pack(side=RIGHT, padx=22, fill=Y)

counter_wrap = Frame(hdr_right, bg=BORDER_MED)
counter_wrap.pack(side=RIGHT, anchor=CENTER, pady=10)

counter_inner = Frame(counter_wrap, bg=BLUE_LIGHT, padx=18, pady=8)
counter_inner.pack(padx=1, pady=1)

count_var = StringVar(value="01")
Label(counter_inner, textvariable=count_var, bg=BLUE_LIGHT,
      fg=BLUE_DEEP, font=F_NUM).pack()
Label(counter_inner, text=f"of {len(List):02d}  scans",
      bg=BLUE_LIGHT, fg=TEXT_SEC, font=F_TINY).pack()


# ══════════════════════════════════════════════════════════
#  2 × 2  CARD GRID
# ══════════════════════════════════════════════════════════
grid_wrap = Frame(content, bg=SURFACE)
grid_wrap.pack(fill=BOTH, expand=True, padx=16, pady=16)

grid_wrap.columnconfigure(0, weight=1)
grid_wrap.columnconfigure(1, weight=1)
grid_wrap.rowconfigure(0, weight=1)
grid_wrap.rowconfigure(1, weight=1)

image_labels   = []   # 4 image Label widgets
status_labels  = []   # 4 StringVars
status_dots    = []   # 4 Canvas dot widgets
conf_var_detect = None


def make_card(parent, row, col, stage_idx):
    global conf_var_detect
    s = STAGES[stage_idx]

    pad_x = (0, 10) if col == 0 else (0, 0)
    pad_y = (0, 10) if row == 0 else (0, 0)

    # ── Drop-shadow wrapper ──────────────────────────────
    # Simulates box-shadow via layered frames
    shadow_outer = Frame(parent, bg=SHADOW_A)
    shadow_outer.grid(row=row, column=col,
                      padx=(pad_x[0], pad_x[1] + 3),
                      pady=(pad_y[0], pad_y[1] + 3),
                      sticky=NSEW)

    shadow_mid = Frame(shadow_outer, bg=SHADOW_B)
    shadow_mid.pack(fill=BOTH, expand=True, padx=(0, 1), pady=(0, 1))

    card = Frame(shadow_mid, bg=PANEL_BG,
                 highlightbackground=BORDER_LIGHT, highlightthickness=1)
    card.pack(fill=BOTH, expand=True, padx=(0, 1), pady=(0, 1))

    # ── Top accent bar (3-layer gradient feel) ───────────
    Frame(card, bg=s["color"],       height=3).pack(fill=X, side=TOP)
    Frame(card, bg=s["light"], height=1).pack(fill=X, side=TOP)
    Frame(card, bg=s["xlight"], height=1).pack(fill=X, side=TOP)

    # ── Card header ──────────────────────────────────────
    card_hdr = Frame(card, bg=PANEL_BG, padx=14, pady=11)
    card_hdr.pack(fill=X)

    # Circular stage badge
    badge_c = Canvas(card_hdr, width=30, height=30, bg=PANEL_BG,
                     highlightthickness=0)
    badge_c.create_oval(1, 1, 29, 29, fill=s["light"], outline=s["color"], width=1)
    badge_c.create_text(15, 15, text=s["letter"], fill=s["color"], font=F_BADGE)
    badge_c.pack(side=LEFT, padx=(0, 11))

    # Title + description stack
    title_stk = Frame(card_hdr, bg=PANEL_BG)
    title_stk.pack(side=LEFT, fill=Y)
    Label(title_stk, text=s["label"], bg=PANEL_BG, fg=TEXT_PRIM,
          font=F_STAGE_N).pack(anchor=W)
    Label(title_stk, text=s["desc"], bg=PANEL_BG, fg=TEXT_MUTED,
          font=F_TINY).pack(anchor=W, pady=(1, 0))

    # Confidence badge (card 4 only)
    cv = StringVar(value="")
    if stage_idx == 3:
        conf_lbl = Label(card_hdr, textvariable=cv,
                         bg=EMERALD_LIGHT, fg=EMERALD,
                         font=F_LABEL, padx=8, pady=3)
        conf_lbl.pack(side=RIGHT)
        conf_var_detect = cv

    # Thin rule
    Frame(card, bg=BORDER_LIGHT, height=1).pack(fill=X, padx=12)

    # ── Image area ────────────────────────────────────────
    img_area = Frame(card, bg=SURFACE_2, padx=7, pady=7)
    img_area.pack(fill=BOTH, expand=True, padx=12, pady=10)

    img_border = Frame(img_area, bg=PANEL_BG,
                       highlightbackground=BORDER_MED, highlightthickness=1)
    img_border.pack(fill=BOTH, expand=True)

    ph = make_placeholder(IMG_W, IMG_H, stage_idx)
    img_lbl = Label(img_border, image=ph, bg=s["xlight"],
                    width=IMG_W, height=IMG_H)
    img_lbl.image = ph
    img_lbl.pack()

    # ── Status footer (stage-tinted background) ───────────
    Frame(card, bg=BORDER_LIGHT, height=1).pack(fill=X)
    footer = Frame(card, bg=s["light"], padx=14, pady=7)
    footer.pack(fill=X)

    dc = Canvas(footer, width=7, height=7, bg=s["light"], highlightthickness=0)
    dc.create_oval(0, 0, 7, 7, fill=BORDER_MED, outline="", tags="dot")
    dc.pack(side=LEFT, padx=(0, 8))

    sv = StringVar(value="Awaiting input")
    status_lbl = Label(footer, textvariable=sv, bg=s["light"],
                       fg=TEXT_SEC, font=F_MONO)
    status_lbl.pack(side=LEFT)

    # Stage short tag (right side of footer)
    Label(footer, text=f"[{s['short']}]", bg=s["light"],
          fg=s["dark"], font=F_TINY).pack(side=RIGHT)

    image_labels.append(img_lbl)
    status_labels.append(sv)
    status_dots.append(dc)

    return card


# Build 4 cards
for idx, (r, c) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
    make_card(grid_wrap, r, c, idx)


# ══════════════════════════════════════════════════════════
#  STATUS BAR
# ══════════════════════════════════════════════════════════
sb = Frame(statusbar, bg=HEADER_BG)
sb.pack(fill=BOTH, expand=True, padx=14)

# Left: pulse dot + status message
sb_l = Frame(sb, bg=HEADER_BG)
sb_l.pack(side=LEFT, fill=Y)

pulse_dot = Canvas(sb_l, width=8, height=8, bg=HEADER_BG, highlightthickness=0)
pulse_dot.create_oval(0, 0, 8, 8, fill=EMERALD, outline="", tags="d")
pulse_dot.pack(side=LEFT, padx=(0, 8), pady=14)

status_msg = Label(sb_l,
                   text="System ready  ·  Model loaded  ·  Awaiting scan selection",
                   bg=HEADER_BG, fg=TEXT_SEC, font=F_MONO)
status_msg.pack(side=LEFT)

# Right: metadata tags
sb_r = Frame(sb, bg=HEADER_BG)
sb_r.pack(side=RIGHT, fill=Y)

for text in ["© 2021 DentalVision", "SSD MobileNet V2", "Threshold: 0.30"]:
    Frame(sb_r, bg=BORDER_LIGHT, width=1).pack(side=RIGHT, fill=Y, pady=8)
    Label(sb_r, text=text, bg=HEADER_BG, fg=TEXT_MUTED,
          font=F_MONO).pack(side=RIGHT, padx=12)


# ══════════════════════════════════════════════════════════
#  HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════
def set_image(card_idx, pil_img):
    resized = pil_img.resize((IMG_W, IMG_H), Image.LANCZOS)
    photo   = ImageTk.PhotoImage(resized)
    lbl     = image_labels[card_idx]
    lbl.configure(image=photo)
    lbl.image = photo


def set_status(card_idx, text, active=True):
    s   = STAGES[card_idx]
    col = s["color"] if active else TEXT_MUTED
    status_labels[card_idx].set(text)
    dc  = status_dots[card_idx]
    dc.delete("dot")
    dc.create_oval(0, 0, 7, 7,
                   fill=col if active else BORDER_MED,
                   outline="", tags="dot")


def set_bar(msg, color=TEXT_SEC):
    status_msg.config(text=msg, fg=color)


def refresh_counter():
    count_var.set(f"{count + 1:02d}")


def reset_downstream(from_idx):
    for i in range(from_idx, 4):
        ph = make_placeholder(IMG_W, IMG_H, i)
        image_labels[i].configure(image=ph)
        image_labels[i].image = ph
        set_status(i, "Awaiting input", active=False)
    if conf_var_detect:
        conf_var_detect.set("")


# ══════════════════════════════════════════════════════════
#  INITIAL LOAD
# ══════════════════════════════════════════════════════════
count = 0


def load_current():
    global default, List
    if not List:
        set_status(0, "No images available", active=False)
        set_bar("No X-ray images found in current directory", TEXT_SEC)
        return
    try:
        path = os.path.join(default, List[count])
        if not os.path.exists(path):
            for alt in [os.path.join(CWD_PATH, List[count]), List[count]]:
                if os.path.exists(alt):
                    path = alt
                    break
        img = Image.open(path)
        set_image(0, img)
        set_status(0, f"Loaded: {List[count]}", active=True)
        reset_downstream(1)
        refresh_counter()
        set_bar(f"Scan loaded  ·  {List[count]}", BLUE_DEEP)
    except Exception as e:
        set_status(0, "Error loading image", active=False)
        set_bar(f"Failed to load: {str(e)}", RED_SOFT)


load_current()


# ══════════════════════════════════════════════════════════
#  BUTTON LOGIC  —  backend identical to original
# ══════════════════════════════════════════════════════════
def next_img():
    global count
    count = (count + 1) % len(List)
    load_current()


def back():
    global count
    count = (count - 1) % len(List)
    load_current()


def gamma():
    global count
    try:
        image = cv2.imread(os.path.join(default, List[count]))
        if image is None:
            set_bar("Error: Could not read image", RED_SOFT)
            return
        gray  = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gv    = 1.5
        gamma_corrected = np.array(255 * (gray / 255) ** gv, dtype='uint8')
        im    = Image.fromarray(gamma_corrected)
        set_image(1, Image.fromarray(gray))
        set_status(1, "Grayscale conversion complete", active=True)
        set_image(2, im)
        set_status(2, "γ = 1.5  ·  Gamma correction applied", active=True)
        set_bar("Gamma correction applied", AMBER)
    except Exception as e:
        set_bar(f"Error during gamma correction: {str(e)}", RED_SOFT)


def clahe():
    global count
    try:
        image = cv2.imread(os.path.join(default, List[count]))
        if image is None:
            set_bar("Error: Could not read image", RED_SOFT)
            return
        gray  = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gv    = 1.5
        gamma_corrected = np.array(255 * (gray / 255) ** gv, dtype='uint8')
        cl     = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl_img = cl.apply(gamma_corrected)
        write_dir = '/home/pi/Desktop/Dental Cavity Detection/object_detection/write/'
        if os.path.exists(write_dir):
            cv2.imwrite(os.path.join(write_dir, List[count]), cl_img)
        im = Image.fromarray(cl_img)
        set_image(1, Image.fromarray(gray))
        set_status(1, "Grayscale conversion complete", active=True)
        set_image(2, im)
        set_status(2, "CLAHE  ·  Contrast enhancement complete", active=True)
        set_bar("CLAHE contrast enhancement applied", TEAL)
    except Exception as e:
        set_bar(f"Error during CLAHE enhancement: {str(e)}", RED_SOFT)


def detection():
    global count
    if not MODEL_AVAILABLE:
        set_status(3, "Model not loaded — demo mode", active=False)
        set_bar("⚠ Detection model unavailable. Please train the model first.", RED_SOFT)
        try:
            write_dir = '/home/pi/Desktop/Dental Cavity Detection/object_detection/write/'
            if os.path.exists(os.path.join(write_dir, List[count])):
                image1 = cv2.imread(os.path.join(write_dir, List[count]))
            else:
                image1 = cv2.imread(os.path.join(default, List[count]))
            im = Image.fromarray(cv2.cvtColor(image1, cv2.COLOR_BGR2RGB))
            set_image(3, im)
        except Exception as e:
            set_status(3, "Unable to load image for display", active=False)
            set_bar(f"Error: {str(e)}", RED_SOFT)
        return

    try:
        write_dir = '/home/pi/Desktop/Dental Cavity Detection/object_detection/write/'
        if os.path.exists(os.path.join(write_dir, List[count])):
            image1 = cv2.imread(os.path.join(write_dir, List[count]))
        else:
            image1 = cv2.imread(os.path.join(default, List[count]))
        image_rgb = cv2.cvtColor(image1, cv2.COLOR_BGR2RGB)
        image_exp = np.expand_dims(image_rgb, axis=0)

        (boxes, scores, classes, num) = sess.run(
            [detection_boxes, detection_scores, detection_classes, num_detections],
            feed_dict={image_tensor: image_exp})

        vis_util.visualize_boxes_and_labels_on_image_array(
            image1,
            np.squeeze(boxes),
            np.squeeze(classes).astype(np.int32),
            np.squeeze(scores),
            category_index,
            use_normalized_coordinates=True,
            line_thickness=3,
            min_score_thresh=0.30)

        im    = Image.fromarray(cv2.cvtColor(image1, cv2.COLOR_BGR2RGB))
        set_image(3, im)

        n_det = int(np.sum(np.squeeze(scores) >= 0.30))
        top   = float(np.max(np.squeeze(scores))) if n_det else 0.0

        if n_det:
            set_status(3, f"Cavity detected  ·  {n_det} region(s) found", active=True)
            if conf_var_detect:
                conf_var_detect.set(f"  {top * 100:.0f}% conf.  ")
            set_bar(f"Detection complete  ·  {n_det} cavity region(s) above threshold", EMERALD)
        else:
            set_status(3, "No cavity detected above threshold", active=True)
            if conf_var_detect:
                conf_var_detect.set("")
            set_bar("Detection complete  ·  No findings above 0.30 threshold", TEXT_SEC)
    except Exception as e:
        set_status(3, "Detection error", active=False)
        set_bar(f"Error during detection: {str(e)}", RED_SOFT)


# ══════════════════════════════════════════════════════════
#  PULSE ANIMATION  (status bar indicator)
# ══════════════════════════════════════════════════════════
_pulse = [True]


def pulse():
    col = EMERALD if _pulse[0] else "#B8DDC8"
    pulse_dot.delete("d")
    pulse_dot.create_oval(0, 0, 8, 8, fill=col, outline="", tags="d")
    _pulse[0] = not _pulse[0]
    root.after(900, pulse)


pulse()

# ══════════════════════════════════════════════════════════
root.mainloop()