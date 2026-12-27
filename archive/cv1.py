import os
import shutil
from ultralytics import YOLO


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_yaml = os.path.join(base_dir, "dataset", "data.yaml")
    output_model = os.path.join(base_dir, "marine_debris_model.pt")

    if not os.path.exists(data_yaml):
        print("[ERROR] Dataset not found at:", data_yaml)
        print("Download a YOLOv8 marine debris dataset from Roboflow Universe")
        print("and extract it into a folder named 'dataset' next to this script.")
        return

    print("[INFO] Starting YOLOv8 training on real marine debris images...")
    model = YOLO("yolov8n.pt")  # Small, fast base model for laptops

    results = model.train(
        data=data_yaml,
        epochs=25,       # Increase to 50 if you have a GPU
        imgsz=640,
        batch=8,
        workers=0,       # Keeps training stable on Windows
        name="marine_debris_run",
    )

    best_weights = os.path.join(str(results.save_dir), "weights", "best.pt")
    if os.path.exists(best_weights):
        shutil.copy(best_weights, output_model)
        print(f"\n[DONE] Trained model saved to: {output_model}")
        print("You can now run cv1.py and it will load this trained model automatically.")
    else:
        print("[WARN] Training finished, but best.pt was not found automatically.")


if __name__ == "__main__":
    main()
    import csv
import io
import os
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime
from urllib.parse import quote_plus

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from streamlit import runtime
from ultralytics import YOLO

# Launch Streamlit in a visible window when run via F5 in IDLE
if not runtime.exists() and os.environ.get("STREAMLIT_LAUNCHED") != "1":
    env = os.environ.copy()
    env["STREAMLIT_LAUNCHED"] = "1"
    py_exe = sys.executable.replace("pythonw.exe", "python.exe")
    flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
    subprocess.Popen(
        [py_exe, "-m", "streamlit", "run", os.path.abspath(__file__)],
        env=env,
        creationflags=flags,
    )
    sys.exit(0)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAINED_MODEL_PATH = os.path.join(BASE_DIR, "marine_debris_model.pt")

# Bright BGR colors for bounding boxes
COLOR_PALETTE = [
    (255, 200, 0),   # Cyan-Blue
    (255, 0, 255),   # Magenta
    (0, 165, 255),   # Orange
    (60, 220, 60),   # Green
    (0, 255, 255),   # Yellow
    (230, 230, 230), # Silver
    (80, 120, 255),  # Coral Red
]


def get_class_color(label):
    """Returns a consistent BGR box color for any debris class name."""
    idx = sum(ord(ch) for ch in label.lower()) % len(COLOR_PALETTE)
    return COLOR_PALETTE[idx]


@st.cache_resource
def load_yolo_model(model_path):
    """Loads and caches the YOLO model so it only loads once."""
    return YOLO(model_path)


def run_yolo_boxes(model, img_bgr, conf_thresh, high_density=True):
    """
    Runs YOLOv8 detection. When high_density=True, scans both the full image
    and 4 overlapping tiles so large numbers of small debris items are caught.
    """
    h, w = img_bgr.shape[:2]
    raw_detections = []

    def predict_region(crop, offset_x, offset_y):
        results = model.predict(
            crop,
            conf=conf_thresh,
            iou=0.45,
            max_det=300,
            verbose=False,
        )
        names = results[0].names
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label = str(names[cls_id])
            raw_detections.append((
                int(x1 + offset_x),
                int(y1 + offset_y),
                int(x2 + offset_x),
                int(y2 + offset_y),
                conf,
                label,
            ))

    # 1. Full image pass
    predict_region(img_bgr, 0, 0)

    # 2. Overlapping 2x2 tile pass for crowded / small floating debris
    if high_density and w >= 500 and h >= 400:
        overlap_x = int(w * 0.12)
        overlap_y = int(h * 0.12)
        mid_x, mid_y = w // 2, h // 2

        tiles = [
            (0, 0, min(w, mid_x + overlap_x), min(h, mid_y + overlap_y)),
            (max(0, mid_x - overlap_x), 0, w, min(h, mid_y + overlap_y)),
            (0, max(0, mid_y - overlap_y), min(w, mid_x + overlap_x), h),
            (max(0, mid_x - overlap_x), max(0, mid_y - overlap_y), w, h),
        ]
        for tx1, ty1, tx2, ty2 in tiles:
            predict_region(img_bgr[ty1:ty2, tx1:tx2], tx1, ty1)

    if not raw_detections:
        return []

    # Merge duplicate overlapping boxes across tiles using Non-Maximum Suppression
    boxes_xywh = [
        [x1, y1, max(1, x2 - x1), max(1, y2 - y1)]
        for x1, y1, x2, y2, _, _ in raw_detections
    ]
    scores = [conf for _, _, _, _, conf, _ in raw_detections]

    keep = cv2.dnn.NMSBoxes(
        boxes_xywh, scores, score_threshold=conf_thresh, nms_threshold=0.45
    )
    if len(keep) == 0:
        return []

    final_boxes = [raw_detections[i] for i in np.array(keep).flatten()]
    # Sort top-to-bottom, left-to-right for tidy numbering
    final_boxes.sort(key=lambda b: (b[1], b[0]))
    return final_boxes


def get_sector_info(cx, cy, img_w, img_h):
    """Maps a detected debris center onto a 3x3 sector grid (A1 to C3)."""
    col_idx = min(max(int((cx / img_w) * 3), 0), 2)
    row_idx = min(max(int((cy / img_h) * 3), 0), 2)

    col_names = ["Left", "Center", "Right"]
    row_names = ["Top", "Middle", "Bottom"]
    row_codes = ["A", "B", "C"]

    return {
        "sector": f"{row_codes[row_idx]}{col_idx + 1}",
        "zone": f"{row_names[row_idx]}-{col_names[col_idx]}",
        "row_idx": row_idx,
        "col_idx": col_idx,
    }


def find_hotspot_sector(records):
    """Finds which 3x3 sector contains the highest concentration of debris."""
    if not records:
        return None

    grouped = defaultdict(list)
    for rec in records:
        grouped[rec["sector"]].append(rec)

    top_sector, top_items = max(
        grouped.items(),
        key=lambda item: (len(item[1]), sum(r["area"] for r in item[1])),
    )

    dominant_type = Counter(r["type"] for r in top_items).most_common(1)[0][0]
    share_pct = round((len(top_items) / len(records)) * 100, 1)

    return {
        "sector": top_sector,
        "zone": top_items[0]["zone"],
        "row_idx": top_items[0]["row_idx"],
        "col_idx": top_items[0]["col_idx"],
        "count": len(top_items),
        "share_percent": share_pct,
        "dominant_type": dominant_type,
    }


def draw_annotated_image(img_bgr, records, hotspot):
    """Draws the 3x3 sector grid, red hotspot highlight, and labeled boxes."""
    out = img_bgr.copy()
    h, w = out.shape[:2]

    # Shade the hotspot sector in light red
    if hotspot:
        r, c = hotspot["row_idx"], hotspot["col_idx"]
        x1, y1 = int(w * c / 3), int(h * r / 3)
        x2, y2 = int(w * (c + 1) / 3), int(h * (r + 1) / 3)

        overlay = out.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (30, 30, 230), -1)
        cv2.addWeighted(overlay, 0.20, out, 0.80, 0, out)
        cv2.rectangle(out, (x1 + 2, y1 + 2), (x2 - 2, y2 - 2), (50, 50, 255), 3)
        cv2.putText(
            out, "MOST DEBRIS (HOTSPOT)", (x1 + 8, y2 - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (70, 70, 255), 2,
        )

    # Draw 3x3 sector grid
    grid_color = (230, 230, 230)
    for i in range(1, 3):
        cv2.line(out, (int(w * i / 3), 0), (int(w * i / 3), h), grid_color, 1)
        cv2.line(out, (0, int(h * i / 3)), (w, int(h * i / 3)), grid_color, 1)

    row_codes = ["A", "B", "C"]
    for r in range(3):
        for c in range(3):
            pos = (int(w * c / 3) + 8, int(h * r / 3) + 24)
            cv2.putText(out, f"{row_codes[r]}{c + 1}", pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, grid_color, 2)

    # Use compact labels when many items are detected so text stays readable
    compact_labels = len(records) > 15
    for rec in records:
        x1, y1, x2, y2 = rec["box"]
        color = get_class_color(rec["type"])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        tag = f"#{rec['id']}" if compact_labels else f"#{rec['id']} {rec['type']} ({rec['conf']}%)"
        text_y = y1 - 6 if y1 > 22 else y2 + 16
        cv2.putText(out, tag, (x1, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)

    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def build_csv(records):
    """Creates downloadable CSV text without per-debris GPS coordinates."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["ID", "Debris_Type", "Confidence_Percent", "Sector", "Zone"])
    for r in records:
        writer.writerow([r["id"], r["type"], r["conf"], r["sector"], r["zone"]])
    return buf.getvalue()


def analyze_image(raw_img, model, conf_thresh, high_density):
    """Main detection pipeline."""
    # Standardize very large images to 1000px width for fast, consistent scanning
    h, w = raw_img.shape[:2]
    if w > 1000:
        scale = 1000.0 / w
        raw_img = cv2.resize(raw_img, (1000, int(h * scale)))
        h, w = raw_img.shape[:2]

    boxes = run_yolo_boxes(model, raw_img, conf_thresh, high_density=high_density)

    records = []
    for idx, (x1, y1, x2, y2, conf, label) in enumerate(boxes, start=1):
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        sector_info = get_sector_info(cx, cy, w, h)
        records.append({
            "id": idx,
            "type": label,
            "conf": round(conf * 100, 1),
            "area": max(1, (x2 - x1) * (y2 - y1)),
            "box": (x1, y1, x2, y2),
            **sector_info,
        })

    hotspot = find_hotspot_sector(records)
    annotated_rgb = draw_annotated_image(raw_img, records, hotspot)
    type_counts = dict(Counter(r["type"] for r in records))
    most_common = max(type_counts, key=type_counts.get) if type_counts else "None"

    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "annotated_rgb": annotated_rgb,
        "records": records,
        "hotspot": hotspot,
        "type_counts": type_counts,
        "most_common": most_common,
        "csv_text": build_csv(records),
    }


# ==================== STREAMLIT FRONTEND ====================

st.set_page_config(page_title="Marine Debris Detection System")

st.title("Marine Debris Detection System")
st.write(
    "Upload a real underwater, river, or coastal image to detect marine debris, "
    "classify each item using YOLOv8, and find which zone has the highest debris concentration."
)

# Choose trained model if available, else fallback to base YOLOv8n
active_model_path = TRAINED_MODEL_PATH if os.path.exists(TRAINED_MODEL_PATH) else "yolov8n.pt"
using_custom = os.path.exists(TRAINED_MODEL_PATH)

with st.expander("Model Settings (Optional)"):
    custom_pt = st.file_uploader("Upload a trained YOLO model (.pt)", type=["pt"])
    if custom_pt is not None:
        temp_model_path = os.path.join(tempfile.gettempdir(), "uploaded_debris_model.pt")
        with open(temp_model_path, "wb") as f:
            f.write(custom_pt.getvalue())
        active_model_path = temp_model_path
        using_custom = True

if using_custom:
    st.success("Loaded custom trained Marine Debris YOLOv8 model.")
else:
    st.info(
        "Currently running base pretrained YOLOv8n. Run `train_model.py` on a real marine debris "
        "dataset (or upload your trained `best.pt` above) for full ocean-debris classes."
    )

# Upload & Detection Controls
uploaded_img = st.file_uploader("Upload Real Marine Debris Image (PNG / JPG)", type=["png", "jpg", "jpeg"])
scan_area = st.text_input("General Scan Area / Beach Name (for Google Maps)", value="Panambur Beach, Mangalore")

col1, col2 = st.columns(2)
with col1:
    conf_thresh = st.slider(
        "Detection Sensitivity (lower = detects more debris)",
        min_value=0.10, max_value=0.70, value=0.20, step=0.05,
    )
with col2:
    high_density = st.checkbox(
        "High-Density Scan (better for large numbers of small debris)",
        value=True,
    )

if st.button("Detect Marine Debris", type="primary"):
    if uploaded_img is None:
        st.error("Please upload a real marine debris photo first.")
    else:
        file_bytes = np.frombuffer(uploaded_img.getvalue(), dtype=np.uint8)
        raw_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if raw_img is None:
            st.error("Could not read this image. Please try a valid PNG or JPG file.")
        else:
            with st.spinner("Running YOLOv8 detection..."):
                model = load_yolo_model(active_model_path)
                st.session_state["result"] = analyze_image(
                    raw_img, model, conf_thresh, high_density
                )

# Display Results
if "result" in st.session_state:
    res = st.session_state["result"]
    st.divider()
    st.caption(f"Scan completed at {res['timestamp']}")

    # 1. Highest Concentration Zone (Hotspot)
    hotspot = res["hotspot"]
    if hotspot:
        st.warning(
            f"**Where Debris Is Located the Most: Sector {hotspot['sector']} ({hotspot['zone']})**\n\n"
            f"- Items in this sector: **{hotspot['count']}** ({hotspot['share_percent']}% of total detected debris)\n"
            f"- Most frequent debris in this zone: **{hotspot['dominant_type']}**"
        )
    else:
        st.info("No debris detected at this sensitivity. Try lowering the Detection Sensitivity slider.")

    # 2. Summary Counts
    st.write(
        f"**Total Debris Detected:** {len(res['records'])}  |  "
        f"**Most Common Type:** {res['most_common']}"
    )
    if res["type_counts"]:
        breakdown = " | ".join(f"{k}: {v}" for k, v in res["type_counts"].items())
        st.write(f"**Count by Debris Type:** {breakdown}")

    # 3. Annotated Image
    st.subheader("Detected Debris & Concentration Grid")
    st.image(res["annotated_rgb"], caption="3x3 Sector Grid (Red Zone = Highest Debris Concentration)")

    # 4. General Area on Google Maps (No per-debris coordinates)
    if scan_area.strip():
        st.subheader(f"Survey Area on Google Maps: {scan_area}")
        encoded_area = quote_plus(scan_area.strip())
        embed_url = f"https://maps.google.com/maps?q={encoded_area}&t=h&z=15&output=embed"
        direct_url = f"https://www.google.com/maps/search/?api=1&query={encoded_area}"
        st.write(f"[Open {scan_area} in Google Maps]({direct_url})")
        components.iframe(embed_url, height=380)

    # 5. Table & CSV Download
    st.subheader("Detected Debris Table")
    if res["records"]:
        table_rows = [
            {
                "ID": f"#{r['id']}",
                "Debris Type": r["type"],
                "Confidence (%)": r["conf"],
                "Sector": r["sector"],
                "Zone": r["zone"],
            }
            for r in res["records"]
        ]
        st.table(table_rows)

        st.download_button(
            label="Download CSV Report",
            data=res["csv_text"],
            file_name="marine_debris_report.csv",
            mime="text/csv",
        )
