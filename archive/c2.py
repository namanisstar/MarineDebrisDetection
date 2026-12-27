import csv
import hashlib
import io
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from datetime import datetime
from urllib.parse import quote_plus

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import torch
from streamlit import runtime
from ultralytics import YOLO

try:
    from ultralytics import YOLOWorld
except ImportError:
    YOLOWorld = None

try:
    from ultralytics import YOLOE
except ImportError:
    YOLOE = None

if not runtime.exists() and os.environ.get("STREAMLIT_LAUNCHED") != "1":
    env = os.environ.copy()
    env["STREAMLIT_LAUNCHED"] = "1"
    py_exe = sys.executable.replace("pythonw.exe", "python.exe")
    flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
    subprocess.Popen(
        [
            py_exe,
            "-m",
            "streamlit",
            "run",
            os.path.abspath(__file__),
            "--client.toolbarMode",
            "minimal",
        ],
        env=env,
        creationflags=flags,
    )
    sys.exit(0)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(BASE_DIR, "marine_debris_model.pt")
BOX_COLOR = (0, 235, 255)
USE_GPU = torch.cuda.is_available()

TARGET_CLASSES = [
    # Plastics & Packaging
    "plastic bottle",
    "plastic bag",
    "clear plastic",
    "floating plastic",
    "plastic cup",
    "plastic container",
    "plastic wrapper",
    "plastic fragment",
    "plastic cap",
    "plastic straw",
    "plastic jug",
    "plastic bucket",
    "plastic crate",
    "plastic tarp",
    "plastic cutlery",
    "food packaging",
    "takeout box",
    "bubble wrap",
    "shrink wrap",
    # Foam & Polystyrene
    "styrofoam",
    "foam block",
    "foam cup",
    "polystyrene",
    # Fishing & Maritime Gear
    "fishing net",
    "fishing line",
    "rope",
    "buoy",
    "fishing float",
    "crab trap",
    "nylon mesh",
    # Metal
    "tin can",
    "aluminum can",
    "soda can",
    "aerosol can",
    "metal barrel",
    "scrap metal",
    # Glass
    "glass bottle",
    "glass jar",
    "broken glass",
    # Rubber & Footwear
    "tire",
    "flip flop",
    "shoe",
    "sandal",
    "rubber glove",
    "balloon",
    # Paper, Wood, Textiles & Personal Waste
    "cardboard box",
    "drink carton",
    "paper cup",
    "wooden plank",
    "wooden pallet",
    "cloth",
    "clothing",
    "face mask",
    "cigarette butt",
    # General Catch-alls
    "marine debris",
    "floating trash",
    "garbage",
    "litter",
]

WATER_BG_CLASSES = [
    "water",
    "ocean",
    "wave",
    "water ripple",
    "water surface",
    "reflection",
    "sunlight",
    "foam",
    "bubble",
    "sky",
    "sand",
    "fish",
    "coral",
    "rock",
    "bird",
    "boat",
    "person",
]

SKIP_BG_WORDS = {
    "water", "ocean", "sea", "wave", "ripple", "reflection", "foam", "bubble",
    "sky", "cloud", "sun", "sunlight", "glare", "sand", "seafloor", "seabed",
    "surface", "lake", "river", "pond", "background", "fish", "coral",
    "rock", "reef", "swimmer", "person", "boat", "ship", "kayak", "surfboard",
    "bird", "seagull", "tree", "plant", "shadow", "light", "surf", "splash",
    "spray", "underwater",
}


@st.cache_resource
def load_model(custom_path, extra_classes=()):
    if custom_path and os.path.exists(custom_path):
        return {"model": YOLO(custom_path), "mode": "custom", "bg_ids": set()}

    try:
        import clip  # noqa: F401
        has_clip = True
    except ImportError:
        has_clip = False

    if YOLOWorld is not None and has_clip:
        target_list = list(dict.fromkeys(TARGET_CLASSES + list(extra_classes)))
        bg_list = [c for c in WATER_BG_CLASSES if c not in target_list]
        combined = target_list + bg_list
        bg_ids = set(range(len(target_list), len(combined)))

        for weights in ("yolov8s-worldv2.pt", "yolov8m-worldv2.pt"):
            try:
                m = YOLOWorld(weights)
                m.set_classes(combined)
                return {"model": m, "mode": "world", "bg_ids": bg_ids}
            except Exception:
                continue

    if YOLOE is not None:
        for weights in ("yoloe-11s-seg-pf.pt", "yoloe-11m-seg-pf.pt"):
            try:
                return {"model": YOLOE(weights), "mode": "pf", "bg_ids": set()}
            except Exception:
                continue

    return {"model": YOLO("yolov8n.pt"), "mode": "base", "bg_ids": set()}


def boost_contrast(img_bgr):
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8))
    return cv2.cvtColor(cv2.merge([clahe.apply(l_ch), a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def make_tiles(w, h, n=2, overlap=0.18):
    step_x, step_y = w / n, h / n
    pad_x, pad_y = int(step_x * overlap), int(step_y * overlap)
    tiles = []
    for r in range(n):
        for c in range(n):
            x1 = max(0, int(c * step_x) - pad_x)
            y1 = max(0, int(r * step_y) - pad_y)
            x2 = min(w, int((c + 1) * step_x) + pad_x)
            y2 = min(h, int((r + 1) * step_y) + pad_y)
            if (x2 - x1) >= 140 and (y2 - y1) >= 140:
                tiles.append((x1, y1, x2, y2))
    return tiles


def is_water_bg(label_name):
    words = set(label_name.lower().replace("-", " ").replace("_", " ").split())
    return bool(words & SKIP_BG_WORDS)


def filter_and_merge(raw_boxes, iou_thresh=0.38):
    if not raw_boxes:
        return []

    xywh = [[x1, y1, max(1, x2 - x1), max(1, y2 - y1)] for x1, y1, x2, y2, _ in raw_boxes]
    scores = [s for _, _, _, _, s in raw_boxes]

    keep = cv2.dnn.NMSBoxes(xywh, scores, score_threshold=0.01, nms_threshold=iou_thresh)
    if len(keep) == 0:
        return []

    picked = [raw_boxes[i] for i in np.array(keep).flatten()]
    picked.sort(key=lambda b: b[4], reverse=True)

    merged = []
    for bx1, by1, bx2, by2, bconf in picked:
        b_area = max(1, (bx2 - bx1) * (by2 - by1))
        dup = False
        for fx1, fy1, fx2, fy2, _ in merged:
            ix1, iy1 = max(bx1, fx1), max(by1, fy1)
            ix2, iy2 = min(bx2, fx2), min(by2, fy2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if inter == 0:
                continue
            f_area = max(1, (fx2 - fx1) * (fy2 - fy1))
            if (inter / min(b_area, f_area)) > 0.72:
                dup = True
                break
        if not dup:
            merged.append((bx1, by1, bx2, by2, bconf))

    merged.sort(key=lambda b: (b[1], b[0]))
    return merged


def run_detection(bundle, raw_bgr, enh_bgr, conf_thresh, deep_scan):
    model = bundle["model"]
    mode = bundle["mode"]
    bg_ids = bundle["bg_ids"]

    h, w = raw_bgr.shape[:2]
    full_area = float(w * h)
    found = []

    def extract_boxes(res, tx1, ty1, tx2, ty2, is_tile):
        tile_area = float((tx2 - tx1) * (ty2 - ty1))
        names = res.names
        for box in res.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])

            if mode == "world" and cls_id in bg_ids:
                continue
            if mode in ("pf", "base"):
                lbl = names[cls_id] if isinstance(names, (list, tuple)) else names.get(cls_id, "")
                if is_water_bg(str(lbl)):
                    continue

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            gx1 = max(0, int(x1 + tx1))
            gy1 = max(0, int(y1 + ty1))
            gx2 = min(w, int(x2 + tx1))
            gy2 = min(h, int(y2 + ty1))

            area = max(0, gx2 - gx1) * max(0, gy2 - gy1)
            if area < 40:
                continue
            if is_tile and (area / tile_area) > 0.72:
                continue
            if (area / full_area) > 0.72:
                continue

            found.append((gx1, gy1, gx2, gy2, conf))

    # 1. Fast full-frame pass on original image
    full_res = model.predict(
        raw_bgr,
        conf=conf_thresh,
        iou=0.45,
        imgsz=640,
        half=USE_GPU,
        agnostic_nms=True,
        max_det=200,
        verbose=False,
    )[0]
    extract_boxes(full_res, 0, 0, w, h, is_tile=False)

    # 2. Single batched 2x2 tile pass on contrast-enhanced image (for smaller/faint debris)
    if deep_scan and w >= 420 and h >= 320:
        coords = make_tiles(w, h, n=2, overlap=0.18)
        crops = [enh_bgr[ty1:ty2, tx1:tx2] for tx1, ty1, tx2, ty2 in coords]
        if crops:
            tile_results = model.predict(
                crops,
                conf=conf_thresh,
                iou=0.45,
                imgsz=640,
                half=USE_GPU,
                agnostic_nms=True,
                max_det=150,
                verbose=False,
            )
            for res, (tx1, ty1, tx2, ty2) in zip(tile_results, coords):
                extract_boxes(res, tx1, ty1, tx2, ty2, is_tile=True)

    return filter_and_merge(found, iou_thresh=0.38)


def map_sector(cx, cy, w, h):
    col = min(max(int((cx / w) * 3), 0), 2)
    row = min(max(int((cy / h) * 3), 0), 2)
    row_codes = ["A", "B", "C"]
    row_names = ["Top", "Middle", "Bottom"]
    col_names = ["Left", "Center", "Right"]
    return {
        "sector": f"{row_codes[row]}{col + 1}",
        "zone": f"{row_names[row]}-{col_names[col]}",
        "row_idx": row,
        "col_idx": col,
    }


def get_hotspot(records):
    if not records:
        return None

    groups = defaultdict(list)
    for rec in records:
        groups[rec["sector"]].append(rec)

    top_sec, items = max(
        groups.items(),
        key=lambda item: (len(item[1]), sum(r["area"] for r in item[1])),
    )
    return {
        "sector": top_sec,
        "zone": items[0]["zone"],
        "row_idx": items[0]["row_idx"],
        "col_idx": items[0]["col_idx"],
        "count": len(items),
        "share_percent": round((len(items) / len(records)) * 100, 1),
    }


def draw_grid_and_boxes(img_bgr, records, hotspot):
    out = img_bgr.copy()
    h, w = out.shape[:2]
    thick = max(2, int(round(min(w, h) / 480)))

    if hotspot:
        r, c = hotspot["row_idx"], hotspot["col_idx"]
        x1, y1 = int(w * c / 3), int(h * r / 3)
        x2, y2 = int(w * (c + 1) / 3), int(h * (r + 1) / 3)

        overlay = out.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (30, 30, 230), -1)
        cv2.addWeighted(overlay, 0.16, out, 0.84, 0, out)
        cv2.rectangle(out, (x1 + 2, y1 + 2), (x2 - 2, y2 - 2), (50, 50, 255), 3)
        cv2.putText(out, "HOTSPOT", (x1 + 8, y2 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (70, 70, 255), 2)

    grid_color = (230, 230, 230)
    for i in range(1, 3):
        cv2.line(out, (int(w * i / 3), 0), (int(w * i / 3), h), grid_color, 1)
        cv2.line(out, (0, int(h * i / 3)), (w, int(h * i / 3)), grid_color, 1)

    row_codes = ["A", "B", "C"]
    for r in range(3):
        for c in range(3):
            pos = (int(w * c / 3) + 8, int(h * r / 3) + 24)
            cv2.putText(out, f"{row_codes[r]}{c + 1}", pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, grid_color, 2)

    for rec in records:
        x1, y1, x2, y2 = rec["box"]
        cv2.rectangle(out, (x1, y1), (x2, y2), BOX_COLOR, thick)

    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def make_csv(records):
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["ID", "Sector", "Zone"])
    for r in records:
        writer.writerow([r["id"], r["sector"], r["zone"]])
    return buf.getvalue()


def sector_counts(records):
    counts = defaultdict(int)
    zones = {}
    for r in records:
        counts[r["sector"]] += 1
        zones[r["sector"]] = r["zone"]
    return [
        {"Sector": sec, "Zone": zones[sec], "Count": cnt}
        for sec, cnt in sorted(counts.items(), key=lambda x: x[1], reverse=True)
    ]


def process_image(raw_img, bundle, conf_thresh, deep_scan):
    h, w = raw_img.shape[:2]
    if w > 1280:
        scale = 1280.0 / w
        raw_img = cv2.resize(raw_img, (1280, int(h * scale)), interpolation=cv2.INTER_AREA)
        h, w = raw_img.shape[:2]

    enh_img = boost_contrast(raw_img)
    boxes = run_detection(bundle, raw_img, enh_img, conf_thresh, deep_scan)

    records = []
    for idx, (x1, y1, x2, y2, _) in enumerate(boxes, start=1):
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        info = map_sector(cx, cy, w, h)
        records.append({
            "id": idx,
            "area": max(1, (x2 - x1) * (y2 - y1)),
            "box": (x1, y1, x2, y2),
            **info,
        })

    hotspot = get_hotspot(records)
    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "orig_rgb": draw_grid_and_boxes(raw_img, records, hotspot),
        "enh_rgb": draw_grid_and_boxes(enh_img, records, hotspot),
        "records": records,
        "hotspot": hotspot,
        "summary": sector_counts(records),
        "csv": make_csv(records),
    }


st.set_page_config(page_title="Marine Debris Detector", initial_sidebar_state="collapsed")

st.markdown(
    """
    <style>
    .stAppDeployButton, [data-testid="stAppDeployButton"],
    [data-testid="stToolbar"], [data-testid="stDecoration"],
    #MainMenu, footer, header {
        display: none !important;
        visibility: hidden !important;
    }
    .block-container {
        padding-top: 2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Marine Debris Detector")

custom_model_path = MODEL_FILE if os.path.exists(MODEL_FILE) else None

with st.expander("Debris Classes & Custom Weights"):
    extra_classes_text = st.text_input(
        "Add extra debris types (comma-separated, used in YOLO-World mode)",
        placeholder="e.g., syringe, oil sheen, battery, fishing trap",
    )
    custom_pt = st.file_uploader("Upload weights file (.pt)", type=["pt"])
    if custom_pt is not None:
        raw_bytes = custom_pt.getvalue()
        h_id = hashlib.md5(raw_bytes).hexdigest()[:10]
        tmp_path = os.path.join(tempfile.gettempdir(), f"weights_{h_id}.pt")
        if not os.path.exists(tmp_path):
            with open(tmp_path, "wb") as f:
                f.write(raw_bytes)
        custom_model_path = tmp_path

extra_classes = tuple(
    c.strip().lower() for c in extra_classes_text.split(",") if c.strip()
)

uploaded_img = st.file_uploader("Upload image", type=["png", "jpg", "jpeg"])
scan_area = st.text_input("Location (for map)", value="Panambur Beach, Mangalore")

col1, col2 = st.columns(2)
with col1:
    conf_thresh = st.slider(
        "Sensitivity (lower picks up fainter debris)",
        min_value=0.04,
        max_value=0.50,
        value=0.09,
        step=0.01,
    )
with col2:
    deep_scan = st.checkbox("Deep tile scan (2x2)", value=True)

if st.button("Scan Image", type="primary"):
    if uploaded_img is None:
        st.error("Upload an image first.")
    else:
        arr = np.frombuffer(uploaded_img.getvalue(), dtype=np.uint8)
        raw_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if raw_img is None:
            st.error("Could not open this image.")
        else:
            with st.spinner("Scanning..."):
                bundle = load_model(custom_model_path, extra_classes)
                st.session_state["result"] = process_image(raw_img, bundle, conf_thresh, deep_scan)

if "result" in st.session_state:
    res = st.session_state["result"]
    st.divider()
    st.caption(f"Completed: {res['timestamp']}")

    hotspot = res["hotspot"]
    if hotspot:
        st.warning(
            f"**Hotspot Sector: {hotspot['sector']} ({hotspot['zone']})**\n\n"
            f"Detected in sector: **{hotspot['count']}** ({hotspot['share_percent']}% of total)"
        )
    else:
        st.info("No debris found at this sensitivity. Try lowering the slider.")

    st.write(f"**Total Detected:** {len(res['records'])}")

    view_mode = st.radio("View", options=["Original", "Contrast Enhanced"], horizontal=True)
    img_to_show = res["orig_rgb"] if view_mode == "Original" else res["enh_rgb"]
    st.image(img_to_show, caption="3x3 Sector Grid")

    if scan_area.strip():
        st.subheader(f"Survey Location: {scan_area}")
        q = quote_plus(scan_area.strip())
        embed_url = f"https://maps.google.com/maps?q={q}&t=h&z=15&output=embed"
        direct_url = f"https://www.google.com/maps/search/?api=1&query={q}"
        st.write(f"[Open in Google Maps]({direct_url})")
        components.iframe(embed_url, height=380)

    if res["summary"]:
        st.subheader("Sector Breakdown")
        st.table(res["summary"])
        st.download_button(
            label="Export CSV",
            data=res["csv"],
            file_name="debris_report.csv",
            mime="text/csv",
        )
