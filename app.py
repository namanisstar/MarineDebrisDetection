"""Marine Debris Detection — Single-Page Streamlit Application."""

from __future__ import annotations

import hashlib
import html
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from streamlit import runtime

# Ensure src/ is importable without requiring `pip install -e .`
APP_ROOT = Path(__file__).resolve().parent
SRC_DIR = APP_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from marine_debris import (  # noqa: E402
    DEFAULT_CONF_THRESH,
    MAX_IMAGE_WIDTH,
    analyze_scene,
    boost_contrast,
    build_csv,
    build_map_urls,
    classify_and_filter_boxes,
    clear_history,
    decode_image_bytes,
    draw_grid_and_boxes,
    encode_png_bytes,
    extract_image_metadata,
    fetch_recent_scans,
    filter_and_merge,
    init_db,
    load_clip_verifier,
    load_named_model,
    map_sector,
    reverse_geocode,
    run_detection,
    save_scan,
    select_model_route,
    summarize_verdict,
)

# Launch Streamlit automatically when executed directly (e.g., via IDLE F5)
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

MODE_LABELS = {
    "scene_gate": "Scene Gate",
    "sonar": "Side-Scan Sonar (YOLOE + CLIP)",
    "fathomnet": "MBARI FathomNet (YOLOv8x)",
    "clip+yoloe": "CLIP Scene Gate + YOLOE",
    "custom": "Custom Trained YOLO",
    "world": "YOLO-World (Open-Vocab)",
    "pf": "YOLOE (Prompt-Free)",
    "base": "Base YOLOv8",
}

CUSTOM_CSS = """
<style>
[data-testid="stSidebar"],
[data-testid="collapsedControl"],
[data-testid="stToolbar"],
#MainMenu,
footer {
    display: none !important;
    visibility: hidden !important;
}

.block-container {
    max-width: 1040px;
    margin: 0 auto;
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
}

.hero-bar {
    padding: 1.25rem 1.5rem;
    border-radius: 14px;
    background: linear-gradient(135deg, rgba(14, 116, 144, 0.14), rgba(15, 23, 42, 0.08));
    border: 1px solid rgba(14, 116, 144, 0.28);
    margin-bottom: 1.2rem;
}

.hero-title {
    margin: 0;
    font-size: 1.85rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.2;
}

.hero-subtitle {
    margin: 0.35rem 0 0 0;
    font-size: 0.96rem;
    opacity: 0.82;
}

.verdict-card {
    padding: 1.25rem 1.4rem;
    border-radius: 14px;
    margin: 0.75rem 0 1.15rem 0;
    border: 1px solid rgba(128, 128, 128, 0.24);
}

.verdict-card.debris {
    border-left: 6px solid #ef4444;
    background: rgba(239, 68, 68, 0.09);
}

.verdict-card.clean {
    border-left: 6px solid #10b981;
    background: rgba(16, 185, 129, 0.09);
}

.verdict-title {
    margin: 0;
    font-size: 1.35rem;
    font-weight: 700;
    letter-spacing: 0.01em;
}

.verdict-card.debris .verdict-title {
    color: #ef4444;
}

.verdict-card.clean .verdict-title {
    color: #10b981;
}

.verdict-summary {
    margin: 0.35rem 0 0.75rem 0;
    font-size: 0.96rem;
    line-height: 1.45;
}

.meta-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
}

.meta-pill {
    display: inline-block;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    font-size: 0.78rem;
    background: rgba(148, 163, 184, 0.16);
    border: 1px solid rgba(148, 163, 184, 0.28);
}

.location-card {
    padding: 1.15rem 1.35rem;
    border-radius: 14px;
    border: 1px solid rgba(14, 116, 144, 0.28);
    background: rgba(14, 116, 144, 0.06);
    margin-bottom: 1rem;
}

.no-gps-card {
    padding: 1.25rem 1.4rem;
    border-radius: 14px;
    border: 1px solid rgba(148, 163, 184, 0.35);
    background: rgba(148, 163, 184, 0.08);
}

.no-gps-title {
    margin: 0 0 0.3rem 0;
    font-size: 1.05rem;
    font-weight: 600;
}

.no-gps-desc {
    margin: 0;
    font-size: 0.92rem;
    opacity: 0.85;
    line-height: 1.45;
}

.loc-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 0.85rem;
    margin-bottom: 0.65rem;
}

.loc-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    opacity: 0.68;
    margin-bottom: 0.18rem;
}

.loc-value {
    font-size: 0.95rem;
    font-weight: 600;
}

.loc-link {
    display: inline-block;
    margin-top: 0.2rem;
    font-size: 0.86rem;
    font-weight: 600;
    text-decoration: none;
}

.map-frame-wrap iframe {
    border-radius: 12px;
    border: 1px solid rgba(128, 128, 128, 0.25);
}

.exif-badge {
    display: inline-block;
    padding: 0.18rem 0.6rem;
    border-radius: 999px;
    font-size: 0.78rem;
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.35);
    margin: 0.25rem 0 0.5rem 0;
}
</style>
"""


@st.cache_resource
def get_clip_router():
    return load_clip_verifier()


@st.cache_resource
def get_detector_bundle(model_key: str):
    return load_named_model(model_key)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_reverse_geocode(lat: float, lon: float) -> str | None:
    return reverse_geocode(lat, lon)


def analyze_image_bytes(
    image_bytes: bytes,
    conf_thresh: float,
    deep_scan: bool,
) -> dict | None:
    raw_img = decode_image_bytes(image_bytes)
    if raw_img is None:
        return None

    h, w = raw_img.shape[:2]
    if w > MAX_IMAGE_WIDTH:
        scale = MAX_IMAGE_WIDTH / float(w)
        raw_img = cv2.resize(
            raw_img,
            (MAX_IMAGE_WIDTH, max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        h, w = raw_img.shape[:2]

    enh_img = boost_contrast(raw_img)
    clip_router = get_clip_router()
    scene_info = analyze_scene(clip_router, raw_img)
    candidate_keys, route_reason = select_model_route(scene_info)
    scene_prob = scene_info["debris_prob"] if scene_info is not None else None

    boxes = []
    if not candidate_keys:
        used_model = "CLIP ViT-B/32 (Scene Gate)"
        used_mode = "scene_gate"
        used_device = clip_router["device"] if clip_router is not None else "cpu"
    elif candidate_keys[:2] == ["fathomnet", "yoloe"]:
        fathom_bundle = get_detector_bundle("fathomnet")
        primary_boxes = run_detection(
            fathom_bundle, raw_img, enh_img, conf_thresh, deep_scan
        )
        primary_labeled = classify_and_filter_boxes(
            clip_router,
            raw_img,
            primary_boxes,
            is_sonar=False,
            reject_wildlife=False,
            enh_bgr=enh_img,
        )
        yoloe_bundle = get_detector_bundle("yoloe")
        secondary_conf = max(conf_thresh, 0.22)
        secondary_boxes = [
            b
            for b in run_detection(
                yoloe_bundle, raw_img, enh_img, secondary_conf, deep_scan
            )
            if ((b[2] - b[0]) * (b[3] - b[1])) >= 1500
        ]
        secondary_labeled = classify_and_filter_boxes(
            clip_router,
            raw_img,
            secondary_boxes,
            is_sonar=False,
            reject_wildlife=True,
            enh_bgr=enh_img,
        )
        boxes = filter_and_merge(
            primary_labeled + secondary_labeled, iou_thresh=0.38
        )
        if secondary_labeled:
            used_model = "FathomNet (YOLOv8x) + YOLOE-11s"
            used_mode = "fathomnet"
        else:
            used_model = fathom_bundle["model_name"]
            used_mode = fathom_bundle["mode"]
        used_device = fathom_bundle["device"]
    else:
        used_model = ""
        used_mode = ""
        used_device = "cpu"
        for key in candidate_keys:
            bundle = get_detector_bundle(key)
            raw_boxes = run_detection(bundle, raw_img, enh_img, conf_thresh, deep_scan)
            boxes = classify_and_filter_boxes(
                clip_router,
                raw_img,
                raw_boxes,
                is_sonar=(bundle["mode"] == "sonar"),
            )
            used_model = bundle["model_name"]
            used_mode = bundle["mode"]
            used_device = bundle["device"]
            if boxes:
                break
            if scene_prob is not None and scene_prob < 0.70:
                break

    records = []
    for idx, (x1, y1, x2, y2, conf, label) in enumerate(boxes, start=1):
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        sector_info = map_sector(cx, cy, w, h)
        records.append(
            {
                "id": idx,
                "label": label,
                "conf": round(conf * 100.0, 1),
                "area": max(1, (x2 - x1) * (y2 - y1)),
                "box": (x1, y1, x2, y2),
                **sector_info,
            }
        )

    verdict = summarize_verdict(records, w, h)
    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "raw_bgr": raw_img,
        "enh_bgr": enh_img,
        "records": records,
        "verdict": verdict,
        "scene_info": scene_info,
        "scene_prob": scene_prob,
        "route_reason": route_reason,
        "csv": build_csv(records, verdict),
        "model_name": used_model,
        "mode": used_mode,
        "device": used_device,
        "conf_thresh": conf_thresh,
        "deep_scan": deep_scan,
    }


def _render_verdict_card(res: dict) -> None:
    verdict = res["verdict"]
    hotspot = verdict["hotspot"]
    mode_label = MODE_LABELS.get(res["mode"], res["mode"])
    model_name = html.escape(str(res["model_name"]))
    mode_esc = html.escape(mode_label)
    device_esc = html.escape(str(res["device"]).upper())
    ts_esc = html.escape(str(res["timestamp"]))
    source_esc = html.escape(str(res.get("source_name", "uploaded image")))

    if verdict["has_debris"]:
        card_cls = "debris"
        title = "DEBRIS DETECTED"
        top_type = html.escape(str(verdict.get("top_type", "Marine Debris")))
        hotspot_part = (
            f" &bull; Hotspot: <strong>Sector {html.escape(str(hotspot['sector']))} "
            f"({html.escape(str(hotspot['zone']))})</strong>"
            if hotspot
            else ""
        )
        summary = (
            f"Found <strong>{verdict['total_count']}</strong> debris item(s) in "
            f"<code>{source_esc}</code> &bull; Severity: <strong>{html.escape(verdict['severity'])}</strong> "
            f"&bull; Coverage: <strong>{verdict['coverage_percent']:.2f}%</strong> "
            f"&bull; Top Category: <strong>{top_type}</strong>{hotspot_part}"
        )
    else:
        card_cls = "clean"
        title = "NO DEBRIS DETECTED"
        summary = (
            f"No marine debris items were detected in <code>{source_esc}</code> "
            f"at sensitivity <code>{res['conf_thresh']:.2f}</code>. "
            f"Lower the sensitivity slider above if faint or small debris is expected."
        )

    scene_info = res.get("scene_info")
    scene_prob = res.get("scene_prob")
    route_reason = res.get("route_reason", "")
    pills = [
        f'<span class="meta-pill">Model: <strong>{model_name}</strong> ({mode_esc})</span>'
    ]
    res_meta = res.get("img_meta") or {}
    res_coords = res_meta.get("coords")
    res_place = res.get("place_name")
    if res_place and res_coords is not None:
        loc_pill = f"{html.escape(str(res_place))} ({res_coords[0]:.4f}, {res_coords[1]:.4f})"
        pills.append(f'<span class="meta-pill">Location: <strong>{loc_pill}</strong></span>')
    elif res_coords is not None:
        pills.append(
            f'<span class="meta-pill">Location: <strong>{res_coords[0]:.5f}, {res_coords[1]:.5f}</strong></span>'
        )
    elif res_place:
        pills.append(
            f'<span class="meta-pill">Location: <strong>{html.escape(str(res_place))}</strong></span>'
        )
    if scene_info is not None and scene_prob is not None:
        scene_lbl_esc = html.escape(str(scene_info["scene_label"]))
        pills.append(
            f'<span class="meta-pill">Scene: <strong>{scene_lbl_esc}</strong> ({scene_prob * 100:.1f}%)</span>'
        )
    elif scene_prob is not None:
        pills.append(
            f'<span class="meta-pill">Debris Scene: <strong>{scene_prob * 100:.1f}%</strong></span>'
        )
    pills.extend(
        [
            f'<span class="meta-pill">Device: <strong>{device_esc}</strong></span>',
            f'<span class="meta-pill">Sensitivity: <strong>{res["conf_thresh"]:.2f}</strong></span>',
            f'<span class="meta-pill">Scanned: <strong>{ts_esc}</strong></span>',
        ]
    )
    pills_html = "".join(pills)
    route_html = (
        f'<div class="verdict-summary" style="font-size:0.84rem;opacity:0.78;margin:0 0 0.65rem 0;">'
        f"Routing: {html.escape(str(route_reason))}</div>"
        if route_reason
        else ""
    )

    st.markdown(
        f'<div class="verdict-card {card_cls}">'
        f'<div class="verdict-title">{title}</div>'
        f'<div class="verdict-summary">{summary}</div>'
        f"{route_html}"
        f'<div class="meta-row">{pills_html}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def _render_location_tab(res: dict) -> None:
    meta = res.get("img_meta") or {}
    coords = meta.get("coords")
    place_name = res.get("place_name")
    gps_source = meta.get("gps_source", "None")
    alt_m = meta.get("altitude_m")
    captured_at = meta.get("captured_at")
    camera = meta.get("camera")
    dimensions = meta.get("dimensions")
    img_format = meta.get("format")

    if coords is None and not place_name:
        meta_items = []
        if img_format:
            meta_items.append(f'<div><div class="loc-label">Format</div><div class="loc-value">{html.escape(str(img_format))}</div></div>')
        if dimensions:
            meta_items.append(f'<div><div class="loc-label">Dimensions</div><div class="loc-value">{html.escape(str(dimensions))}</div></div>')
        if camera:
            meta_items.append(f'<div><div class="loc-label">Camera / Device</div><div class="loc-value">{html.escape(str(camera))}</div></div>')
        if captured_at:
            meta_items.append(f'<div><div class="loc-label">Captured At</div><div class="loc-value">{html.escape(str(captured_at))}</div></div>')
        meta_grid = f'<div class="loc-grid" style="margin-top:0.8rem;">{"".join(meta_items)}</div>' if meta_items else ""

        st.markdown(
            f'<div class="no-gps-card">'
            f'<div class="no-gps-title">No GPS / location metadata found in this image</div>'
            f'<p class="no-gps-desc">'
            f"Survey location is extracted automatically from EXIF GPS, XMP/drone GPS, and IPTC place tags. "
            f"Note that web downloads, screenshots, and messaging apps (like WhatsApp) usually strip GPS metadata. "
            f"Original photos from a smartphone or drone with location tagging enabled will populate the map automatically."
            f"</p>{meta_grid}</div>",
            unsafe_allow_html=True,
        )
        return

    coords_text = f"{coords[0]:.6f}, {coords[1]:.6f}" if coords is not None else "Not embedded"
    map_query = f"{coords[0]:.6f}, {coords[1]:.6f}" if coords is not None else str(place_name)
    display_place = str(place_name) if place_name else coords_text
    top_type_display = str(res["verdict"].get("top_type", "None"))

    map_style = st.radio(
        "Map Style",
        options=["Satellite Hybrid", "Standard Map"],
        horizontal=True,
    )
    map_layer = "h" if map_style == "Satellite Hybrid" else "m"
    embed_url, direct_url = build_map_urls(map_query, map_type=map_layer)

    card_fields = [
        f'<div><div class="loc-label">Detected Place</div><div class="loc-value">{html.escape(display_place)}</div></div>',
        f'<div><div class="loc-label">Coordinates</div><div class="loc-value">{html.escape(coords_text)}</div></div>',
        f'<div><div class="loc-label">Metadata Source</div><div class="loc-value">{html.escape(str(gps_source))}</div></div>',
        f'<div><div class="loc-label">Top Category</div><div class="loc-value">{html.escape(top_type_display)}</div></div>',
    ]
    if alt_m is not None:
        card_fields.append(f'<div><div class="loc-label">Altitude</div><div class="loc-value">{alt_m:.1f} m</div></div>')
    if captured_at:
        card_fields.append(f'<div><div class="loc-label">Captured At</div><div class="loc-value">{html.escape(str(captured_at))}</div></div>')
    if camera:
        card_fields.append(f'<div><div class="loc-label">Camera / Device</div><div class="loc-value">{html.escape(str(camera))}</div></div>')

    st.markdown(
        f'<div class="location-card">'
        f'<div class="loc-grid">{"".join(card_fields)}</div>'
        f'<a class="loc-link" href="{html.escape(direct_url)}" target="_blank" rel="noopener noreferrer">'
        f"Open in Google Maps &rarr;</a></div>",
        unsafe_allow_html=True,
    )

    if coords is not None:
        lat, lon = coords
        pin_col, gmap_col = st.columns([1, 1.35])
        with pin_col:
            st.caption("Interactive Pin Map")
            st.map(pd.DataFrame({"lat": [lat], "lon": [lon]}), zoom=13)
        with gmap_col:
            st.caption(f"Google Maps ({map_style})")
            st.markdown('<div class="map-frame-wrap">', unsafe_allow_html=True)
            components.iframe(embed_url, height=390)
            st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.caption(f"Google Maps ({map_style})")
        st.markdown('<div class="map-frame-wrap">', unsafe_allow_html=True)
        components.iframe(embed_url, height=390)
        st.markdown("</div>", unsafe_allow_html=True)


def _render_history_tab() -> None:
    scans = fetch_recent_scans(limit=25)
    if scans:
        st.dataframe(scans, use_container_width=True, hide_index=True)
        if st.button("Clear History", type="secondary"):
            clear_history()
            st.rerun()
    else:
        st.info("No scan history recorded yet.")


def main() -> None:
    init_db()
    st.set_page_config(
        page_title="Marine Debris Detection",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # ==================== HERO HEADER ====================
    st.markdown(
        """
        <div class="hero-bar">
            <h1 class="hero-title">Marine Debris Detection</h1>
            <p class="hero-subtitle">
                Upload a coastal, underwater, or side-scan sonar image to detect debris, measure coverage, and map GPS-tagged survey sites.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ==================== UPLOAD & INLINE CONTROLS ====================
    uploaded_img = st.file_uploader(
        "Upload coastal, river, or underwater image",
        type=["png", "jpg", "jpeg", "webp"],
    )

    image_bytes: bytes | None = None
    image_source = ""
    img_meta: dict = {}
    exif_coords: tuple[float, float] | None = None
    place_name: str | None = None
    if uploaded_img is not None:
        image_bytes = uploaded_img.getvalue()
        image_source = uploaded_img.name
        img_meta = extract_image_metadata(image_bytes)
        exif_coords = img_meta.get("coords")
        if exif_coords is not None:
            place_name = (
                cached_reverse_geocode(exif_coords[0], exif_coords[1])
                or img_meta.get("place_hint")
            )
        else:
            place_name = img_meta.get("place_hint")

    if exif_coords is not None and place_name:
        st.markdown(
            f'<span class="exif-badge">Detected Location: <strong>{html.escape(place_name)}</strong> '
            f'({exif_coords[0]:.6f}, {exif_coords[1]:.6f})</span>',
            unsafe_allow_html=True,
        )
    elif exif_coords is not None:
        st.markdown(
            f'<span class="exif-badge">GPS metadata detected ({html.escape(img_meta.get("gps_source", "EXIF GPS"))}): '
            f'<strong>{exif_coords[0]:.6f}, {exif_coords[1]:.6f}</strong></span>',
            unsafe_allow_html=True,
        )
    elif place_name:
        st.markdown(
            f'<span class="exif-badge">Location metadata detected: '
            f'<strong>{html.escape(place_name)}</strong></span>',
            unsafe_allow_html=True,
        )

    slider_col, btn_col = st.columns([3, 1.1], vertical_alignment="bottom")
    with slider_col:
        conf_thresh = st.slider(
            "Detection Sensitivity (lower = more sensitive)",
            min_value=0.05,
            max_value=0.60,
            value=DEFAULT_CONF_THRESH,
            step=0.01,
        )
    with btn_col:
        scan_clicked = st.button(
            "Scan Image", type="primary", use_container_width=True
        )

    opt1, opt2, opt3, opt4 = st.columns(4)
    with opt1:
        deep_scan = st.checkbox("Deep tile scan (2x2)", value=True)
    with opt2:
        auto_scan = st.checkbox("Auto-scan on upload", value=True)
    with opt3:
        show_labels = st.checkbox("Show category labels & confidence", value=True)
    with opt4:
        save_to_history = st.checkbox("Save scan to history", value=True)

    # ==================== RUN DETECTION ====================
    if image_bytes is not None:
        img_hash = hashlib.md5(image_bytes).hexdigest()
        scan_key = (
            img_hash,
            round(conf_thresh, 2),
            deep_scan,
        )
        should_run = scan_clicked or (
            auto_scan and st.session_state.get("last_scan_key") != scan_key
        )
        if should_run:
            with st.spinner(f"Analyzing `{image_source}` & selecting best model..."):
                result = analyze_image_bytes(image_bytes, conf_thresh, deep_scan)
            if result is None:
                st.error(
                    "Could not decode this image format. Please try a PNG, JPG, JPEG, or WebP file."
                )
            else:
                result["source_name"] = image_source
                result["img_meta"] = img_meta
                result["place_name"] = place_name
                st.session_state["result"] = result
                st.session_state["last_scan_key"] = scan_key
                if save_to_history:
                    if place_name and exif_coords is not None:
                        area_label = f"{place_name} ({exif_coords[0]:.5f}, {exif_coords[1]:.5f})"
                    elif exif_coords is not None:
                        area_label = f"{exif_coords[0]:.6f}, {exif_coords[1]:.6f}"
                    elif place_name:
                        area_label = place_name
                    else:
                        area_label = "No GPS Metadata"
                    save_scan(area_label, result["verdict"], result["records"])
    elif scan_clicked:
        st.warning("Please upload an image first.")

    # ==================== RESULTS ====================
    if "result" in st.session_state:
        res = st.session_state["result"]
        verdict = res["verdict"]
        hotspot = verdict["hotspot"]

        _render_verdict_card(res)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Status", "Debris" if verdict["has_debris"] else "Clean")
        m2.metric("Items Detected", verdict["total_count"])
        m3.metric("Coverage (%)", f"{verdict['coverage_percent']:.2f}%")
        m4.metric("Top Category", verdict.get("top_type", "None"))

        tab_vis, tab_loc, tab_report = st.tabs(
            ["Visual Inspection", "Survey Location", "Detailed Report"]
        )

        with tab_vis:
            vc1, vc2 = st.columns([1.4, 1], vertical_alignment="bottom")
            with vc1:
                view_mode = st.radio(
                    "View Mode",
                    options=["Original", "Contrast Enhanced"],
                    horizontal=True,
                )
            with vc2:
                show_grid = st.checkbox("Show 3x3 Hotspot Grid (A1–C3)", value=True)
            base_bgr = res["raw_bgr"] if view_mode == "Original" else res["enh_bgr"]
            annotated_rgb = draw_grid_and_boxes(
                base_bgr,
                res["records"],
                hotspot,
                show_labels=show_labels,
                show_grid=show_grid,
            )
            img_caption = (
                "3x3 Sector Grid (Red Highlight = Hotspot Sector)"
                if show_grid
                else "Detected Marine Debris (grouped by material / waste category)"
            )
            st.image(
                annotated_rgb,
                caption=img_caption,
                use_container_width=True,
            )
            st.download_button(
                label="Download Annotated PNG",
                data=encode_png_bytes(annotated_rgb),
                file_name="annotated_marine_debris.png",
                mime="image/png",
            )

        with tab_loc:
            _render_location_tab(res)

        with tab_report:
            if verdict["type_summary"]:
                st.subheader("Debris Category Breakdown")
                st.table(verdict["type_summary"])

                st.subheader("Detected Items")
                item_rows = [
                    {
                        "ID": f"#{r['id']}",
                        "Category": r["label"],
                        "Confidence (%)": r["conf"],
                        "Sector": r["sector"],
                        "Zone": r["zone"],
                        "Area (px)": r["area"],
                    }
                    for r in res["records"]
                ]
                st.dataframe(item_rows, use_container_width=True, hide_index=True)

                st.download_button(
                    label="Download CSV Report",
                    data=res["csv"],
                    file_name="marine_debris_report.csv",
                    mime="text/csv",
                )
            else:
                st.info("No debris items to report for this scan.")

    # ==================== SCAN HISTORY ====================
    st.divider()
    st.subheader("Scan History")
    st.caption("Saved scans across sessions (stored in `data/marine_debris.db`).")
    _render_history_tab()


if __name__ == "__main__":
    main()
