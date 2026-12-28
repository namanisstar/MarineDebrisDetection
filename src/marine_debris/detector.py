"""Model loading, CLIP scene routing, dynamic selection, enhancement, tiled inference, and NMS."""

from __future__ import annotations

import io
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .config import (
    CLIP_BOX_BG_PROMPTS,
    CLIP_BOX_BG_THRESHOLD,
    CLIP_DEBRIS_THRESHOLD,
    CLIP_MATERIAL_GROUPS,
    CLIP_SCENE_GROUPS,
    CLIP_SONAR_BG_PROMPTS,
    CLIP_SONAR_OBJECT_PROMPTS,
    CLIP_WILDLIFE_PROMPTS,
    CUSTOM_MODEL_PATH,
    DEFAULT_CONF_THRESH,
    FATHOMNET_DEBRIS_CLASSES,
    FATHOMNET_MODEL_PATH,
    FATHOMNET_MODEL_URL,
    MODELS_DIR,
    SCENE_LABELS,
    SKIP_BG_WORDS,
    TARGET_CLASSES,
    WATER_BG_CLASSES,
    WORLD_BG_CLASSES,
    WORLD_DEBRIS_CLASSES,
)


def _has_clip() -> bool:
    try:
        import clip  # noqa: F401

        return True
    except ImportError:
        return False


def _get_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def list_available_models() -> list[Path]:
    """Return sorted list of .pt model weight files in MODELS_DIR."""
    if not MODELS_DIR.exists():
        return []
    return sorted(MODELS_DIR.glob("*.pt"), key=lambda p: p.name.lower())


def load_clip_verifier(device: str | None = None) -> dict[str, Any] | None:
    """Load CLIP ViT-B/32 multi-group scene router & debris verifier."""
    try:
        import clip
        import torch

        dev = device or _get_device()
        model, preprocess = clip.load("ViT-B/32", device=dev)
        model.eval()

        flat_prompts: list[str] = []
        group_slices: dict[str, tuple[int, int]] = {}
        idx = 0
        for group_key, prompts in CLIP_SCENE_GROUPS.items():
            group_slices[group_key] = (idx, idx + len(prompts))
            flat_prompts.extend(prompts)
            idx += len(prompts)

        tokens = clip.tokenize(flat_prompts).to(dev)
        box_prompts: list[str] = []
        box_group_slices: dict[str, tuple[int, int]] = {}
        b_idx = 0
        for group_name, sub_prompts in CLIP_MATERIAL_GROUPS.items():
            box_group_slices[group_name] = (b_idx, b_idx + len(sub_prompts))
            box_prompts.extend(sub_prompts)
            b_idx += len(sub_prompts)
        box_bg_prompts = box_prompts + CLIP_BOX_BG_PROMPTS
        box_tokens = clip.tokenize(box_bg_prompts).to(dev)
        box_wildlife_prompts = box_bg_prompts + CLIP_WILDLIFE_PROMPTS
        box_wildlife_tokens = clip.tokenize(box_wildlife_prompts).to(dev)
        sonar_labels = [lbl for lbl, _ in CLIP_SONAR_OBJECT_PROMPTS]
        sonar_prompts = [p for _, p in CLIP_SONAR_OBJECT_PROMPTS] + CLIP_SONAR_BG_PROMPTS
        sonar_tokens = clip.tokenize(sonar_prompts).to(dev)
        with torch.no_grad():
            text_feats = model.encode_text(tokens)
            text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)
            box_text_feats = model.encode_text(box_tokens)
            box_text_feats = box_text_feats / box_text_feats.norm(dim=-1, keepdim=True)
            box_wildlife_text_feats = model.encode_text(box_wildlife_tokens)
            box_wildlife_text_feats = box_wildlife_text_feats / box_wildlife_text_feats.norm(dim=-1, keepdim=True)
            sonar_text_feats = model.encode_text(sonar_tokens)
            sonar_text_feats = sonar_text_feats / sonar_text_feats.norm(dim=-1, keepdim=True)
        return {
            "model": model,
            "preprocess": preprocess,
            "text_feats": text_feats,
            "group_slices": group_slices,
            "box_text_feats": box_text_feats,
            "box_wildlife_text_feats": box_wildlife_text_feats,
            "box_group_slices": box_group_slices,
            "num_box_obj": len(box_prompts),
            "sonar_text_feats": sonar_text_feats,
            "sonar_labels": sonar_labels,
            "num_sonar_obj": len(sonar_labels),
            "device": dev,
        }
    except Exception:
        return None


def analyze_scene(
    clip_verifier: dict[str, Any] | None, img_bgr: np.ndarray
) -> dict[str, Any] | None:
    """Classify the uploaded image into a marine debris scene type using CLIP."""
    if clip_verifier is None:
        return None
    try:
        import torch

        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        device = clip_verifier["device"]
        tensor = clip_verifier["preprocess"](pil_img).unsqueeze(0).to(device)
        with torch.no_grad():
            img_feat = clip_verifier["model"].encode_image(tensor)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            probs = (100.0 * img_feat @ clip_verifier["text_feats"].T).softmax(dim=-1)[0]

        scores: dict[str, float] = {}
        for group_key, (start, end) in clip_verifier["group_slices"].items():
            scores[group_key] = round(float(probs[start:end].sum()), 4)

        non_debris_keys = {"clean_non_debris", "wildlife_animal"}
        debris_keys = [k for k in scores if k not in non_debris_keys]
        debris_prob = round(min(1.0, sum(scores[k] for k in debris_keys)), 4)

        if debris_prob < CLIP_DEBRIS_THRESHOLD or not debris_keys:
            present_non_debris = [k for k in non_debris_keys if k in scores]
            scene_key = (
                max(present_non_debris, key=lambda k: scores[k])
                if present_non_debris
                else "clean_non_debris"
            )
        else:
            scene_key = max(debris_keys, key=lambda k: scores[k])

        return {
            "scene_key": scene_key,
            "scene_label": SCENE_LABELS.get(scene_key, scene_key),
            "debris_prob": debris_prob,
            "scores": scores,
        }
    except Exception:
        return None


def classify_debris_scene(
    clip_verifier: dict[str, Any] | None, img_bgr: np.ndarray
) -> float | None:
    """Return CLIP probability (0.0-1.0) that the scene contains marine debris."""
    result = analyze_scene(clip_verifier, img_bgr)
    return None if result is None else float(result["debris_prob"])


def classify_and_filter_boxes(
    clip_verifier: dict[str, Any] | None,
    img_bgr: np.ndarray,
    boxes: list[tuple[int, int, int, int, float, str]],
    bg_threshold: float = CLIP_BOX_BG_THRESHOLD,
    is_sonar: bool = False,
    reject_wildlife: bool = False,
    enh_bgr: np.ndarray | None = None,
) -> list[tuple[int, int, int, int, float, str]]:
    """Filter out water/seabed/wildlife noise and label each box with its object type."""
    if clip_verifier is None or not boxes:
        return boxes
    try:
        import torch

        h, w = img_bgr.shape[:2]
        crops = []
        for x1, y1, x2, y2, conf, _ in boxes:
            bw, bh = max(1, x2 - x1), max(1, y2 - y1)
            if is_sonar:
                pad_ratio = 0.15
            else:
                pad_ratio = 0.22 if max(bw, bh) < 120 else 0.15
            px, py = int(bw * pad_ratio), int(bh * pad_ratio)
            cx1, cy1 = max(0, x1 - px), max(0, y1 - py)
            cx2, cy2 = min(w, x2 + px), min(h, y2 + py)
            if cx2 <= cx1 or cy2 <= cy1:
                cx1, cy1, cx2, cy2 = 0, 0, w, h
            src_img = (
                enh_bgr
                if (enh_bgr is not None and not is_sonar and conf < 0.45)
                else img_bgr
            )
            crop_rgb = cv2.cvtColor(src_img[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2RGB)
            crops.append(clip_verifier["preprocess"](Image.fromarray(crop_rgb)))

        use_sonar = is_sonar and "sonar_text_feats" in clip_verifier
        if use_sonar:
            feats_table = clip_verifier["sonar_text_feats"]
            num_obj = clip_verifier["num_sonar_obj"]
            sonar_labels = clip_verifier["sonar_labels"]
        elif reject_wildlife and "box_wildlife_text_feats" in clip_verifier:
            feats_table = clip_verifier["box_wildlife_text_feats"]
            num_obj = clip_verifier["num_box_obj"]
            group_slices = clip_verifier["box_group_slices"]
        else:
            feats_table = clip_verifier["box_text_feats"]
            num_obj = clip_verifier["num_box_obj"]
            group_slices = clip_verifier["box_group_slices"]

        device = clip_verifier["device"]
        batch = torch.stack(crops).to(device)
        with torch.no_grad():
            img_feats = clip_verifier["model"].encode_image(batch)
            img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
            all_probs = (100.0 * img_feats @ feats_table.T).softmax(dim=-1)

        kept: list[tuple[int, int, int, int, float, str]] = []
        for (x1, y1, x2, y2, conf, _), probs in zip(boxes, all_probs):
            bg_prob = float(probs[num_obj:].sum())
            if use_sonar:
                if (bg_prob >= bg_threshold and conf < 0.25) or bg_prob >= 0.70:
                    continue
                best_idx = int(probs[:num_obj].argmax())
                kept.append((x1, y1, x2, y2, conf, sonar_labels[best_idx]))
            else:
                if reject_wildlife and bg_prob >= 0.30:
                    continue
                if not reject_wildlife and bg_prob >= 0.82 and conf < 0.30:
                    continue
                best_group = max(
                    group_slices.items(),
                    key=lambda item: float(probs[item[1][0] : item[1][1]].max()),
                )[0]
                kept.append((x1, y1, x2, y2, conf, best_group))
        return kept
    except Exception:
        return boxes


def select_model_route(scene_info: dict[str, Any] | None) -> tuple[list[str], str]:
    """Select an ordered list of detector model keys for the analyzed scene."""
    if CUSTOM_MODEL_PATH.exists():
        return (["custom"], "Custom fine-tuned marine debris model")

    if scene_info is None:
        return (["fathomnet", "yoloe", "base"], "Default marine debris detector")

    scene_key = scene_info.get("scene_key", "")
    if scene_key == "wildlife_animal":
        return ([], "Rejected as wildlife/animal (no debris) by CLIP ViT-B/32")
    if scene_key == "clean_non_debris":
        return ([], "Rejected as non-debris scene by CLIP ViT-B/32")
    if scene_key == "side_scan_sonar":
        return (
            ["sonar_yoloe"],
            "Side-scan sonar imagery -> YOLOE-11s + CLIP Seabed Filter",
        )
    if scene_key == "underwater_debris":
        return (
            ["fathomnet", "yoloe"],
            "Underwater debris detected -> MBARI FathomNet specialist",
        )
    if scene_key == "coastal_surface_debris":
        return (
            ["fathomnet", "yoloe"],
            "Surface/coastal debris detected -> MBARI FathomNet with YOLOE fallback",
        )
    if scene_key == "beach_dry_litter":
        return (
            ["world", "fathomnet", "yoloe"],
            "Dry beach/shoreline litter -> YOLO-World open-vocab with FathomNet fallback",
        )

    return (["fathomnet", "yoloe", "base"], "Default marine debris detector")


def _configure_world_classes(
    model: Any,
    debris_classes: list[str] | None = None,
    bg_classes: list[str] | None = None,
    extra_classes: tuple[str, ...] = (),
) -> set[int]:
    base_targets = debris_classes if debris_classes is not None else TARGET_CLASSES
    base_bg = bg_classes if bg_classes is not None else WATER_BG_CLASSES
    target_list = list(dict.fromkeys(base_targets + list(extra_classes)))
    bg_list = [c for c in base_bg if c not in target_list]
    combined = target_list + bg_list
    bg_ids = set(range(len(target_list), len(combined)))
    model.set_classes(combined)
    return bg_ids


def _ensure_file_downloaded(dest: Path, url: str) -> Path | None:
    """Download a model weight file atomically if it does not exist locally."""
    if dest.exists():
        return dest.resolve()
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, tmp)
        if tmp.stat().st_size < 1_000_000:
            tmp.unlink(missing_ok=True)
            return None
        tmp.replace(dest)
        return dest.resolve()
    except Exception:
        tmp.unlink(missing_ok=True)
        return None


def load_named_model(model_key: str, device: str | None = None) -> dict[str, Any]:
    """Load one of the unique, distinct detector models by key (auto-downloading if needed)."""
    from ultralytics import YOLO

    dev = device or _get_device()

    if model_key == "custom" and CUSTOM_MODEL_PATH.exists():
        cp = CUSTOM_MODEL_PATH.resolve()
        return {
            "model": YOLO(str(cp)),
            "mode": "custom",
            "model_name": cp.name,
            "device": dev,
            "bg_ids": set(),
        }

    if model_key == "fathomnet":
        fp = _ensure_file_downloaded(FATHOMNET_MODEL_PATH, FATHOMNET_MODEL_URL)
        if fp is not None:
            return {
                "model": YOLO(str(fp)),
                "mode": "fathomnet",
                "model_name": "FathomNet/trash-detector (YOLOv8x)",
                "device": dev,
                "bg_ids": set(),
            }

    if model_key == "sonar_yoloe":
        yoloe_path = (MODELS_DIR / "yoloe-11s-seg-pf.pt").resolve()
        from ultralytics import YOLOE

        model_arg = str(yoloe_path) if yoloe_path.exists() else "yoloe-11s-seg-pf.pt"
        return {
            "model": YOLOE(model_arg),
            "mode": "sonar",
            "model_name": "YOLOE-11s (Side-Scan Sonar)",
            "device": dev,
            "bg_ids": set(),
        }

    if model_key == "yoloe":
        yoloe_path = (MODELS_DIR / "yoloe-11s-seg-pf.pt").resolve()
        from ultralytics import YOLOE

        model_arg = str(yoloe_path) if yoloe_path.exists() else "yoloe-11s-seg-pf.pt"
        return {
            "model": YOLOE(model_arg),
            "mode": "pf",
            "model_name": "YOLOE-11s Prompt-Free",
            "device": dev,
            "bg_ids": set(),
        }

    if model_key == "world" and _has_clip():
        world_path = (MODELS_DIR / "yolov8m-worldv2.pt").resolve()
        from ultralytics import YOLOWorld

        model_arg = str(world_path) if world_path.exists() else "yolov8m-worldv2.pt"
        model = YOLOWorld(model_arg)
        bg_ids = _configure_world_classes(
            model,
            debris_classes=WORLD_DEBRIS_CLASSES,
            bg_classes=WORLD_BG_CLASSES,
        )
        return {
            "model": model,
            "mode": "world",
            "model_name": "YOLO-World v2 (yolov8m)",
            "device": dev,
            "bg_ids": bg_ids,
        }

    fallback = (MODELS_DIR / "yolov8n.pt").resolve()
    model_arg = str(fallback) if fallback.exists() else "yolov8n.pt"
    return {
        "model": YOLO(model_arg),
        "mode": "base",
        "model_name": "YOLOv8n Base",
        "device": dev,
        "bg_ids": set(),
    }


def load_model_bundle(
    custom_path: str | Path | None = None,
    preferred_weight: str | Path | None = None,
    extra_classes: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Legacy convenience loader returning a detector bundle with optional CLIP verifier."""
    from ultralytics import YOLO

    device = _get_device()
    if custom_path is not None:
        cp = Path(custom_path).resolve()
        if cp.exists():
            return {
                "model": YOLO(str(cp)),
                "mode": "custom",
                "model_name": cp.name,
                "device": device,
                "bg_ids": set(),
                "clip_verifier": None,
            }
    if preferred_weight is not None:
        pw = Path(preferred_weight)
        lower = pw.name.lower()
        if "trash_mbari" in lower:
            bundle = load_named_model("fathomnet", device=device)
        elif "yoloe" in lower:
            bundle = load_named_model("yoloe", device=device)
        elif "world" in lower:
            bundle = load_named_model("world", device=device)
        else:
            bundle = load_named_model("base", device=device)
        bundle["clip_verifier"] = None
        return bundle

    _ = extra_classes
    if CUSTOM_MODEL_PATH.exists():
        bundle = load_named_model("custom", device=device)
    elif FATHOMNET_MODEL_PATH.exists():
        bundle = load_named_model("fathomnet", device=device)
    else:
        bundle = load_named_model("yoloe", device=device)
    bundle["clip_verifier"] = load_clip_verifier(device) if _has_clip() else None
    return bundle


def decode_image_bytes(data: bytes) -> np.ndarray | None:
    """Decode raw image bytes into an OpenCV BGR array with Pillow fallback."""
    if not data:
        return None
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is not None:
        return img
    try:
        with Image.open(io.BytesIO(data)) as pil_img:
            rgb = np.array(pil_img.convert("RGB"))
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def boost_contrast(img_bgr: np.ndarray) -> np.ndarray:
    """Enhance local contrast using CLAHE on the LAB lightness channel."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.4, tileGridSize=(8, 8))
    return cv2.cvtColor(cv2.merge([clahe.apply(l_ch), a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def make_tiles(
    w: int, h: int, n: int = 2, overlap: float = 0.18
) -> list[tuple[int, int, int, int]]:
    """Generate overlapping (x1, y1, x2, y2) tile coordinates for an image."""
    step_x, step_y = w / n, h / n
    pad_x, pad_y = int(step_x * overlap), int(step_y * overlap)
    tiles: list[tuple[int, int, int, int]] = []
    for r in range(n):
        for c in range(n):
            x1 = max(0, int(c * step_x) - pad_x)
            y1 = max(0, int(r * step_y) - pad_y)
            x2 = min(w, int((c + 1) * step_x) + pad_x)
            y2 = min(h, int((r + 1) * step_y) + pad_y)
            if (x2 - x1) >= 140 and (y2 - y1) >= 140:
                tiles.append((x1, y1, x2, y2))
    return tiles


def is_water_bg(label_name: str) -> bool:
    """Return True if a predicted class label matches environment/background noise."""
    words = set(label_name.lower().replace("-", " ").replace("_", " ").split())
    return bool(words & SKIP_BG_WORDS)


def filter_and_merge(
    raw_boxes: list[tuple[int, int, int, int, float, str]],
    iou_thresh: float = 0.38,
    prefer_larger: bool = False,
) -> list[tuple[int, int, int, int, float, str]]:
    """Apply NMS and containment suppression while preserving labels."""
    if not raw_boxes:
        return []

    xywh = [
        [x1, y1, max(1, x2 - x1), max(1, y2 - y1)]
        for x1, y1, x2, y2, _, _ in raw_boxes
    ]
    scores = [float(s) for _, _, _, _, s, _ in raw_boxes]
    nms_thresh = 0.55 if prefer_larger else iou_thresh

    keep = cv2.dnn.NMSBoxes(
        xywh, scores, score_threshold=0.01, nms_threshold=nms_thresh
    )
    if len(keep) == 0:
        return []

    picked = [raw_boxes[int(i)] for i in np.array(keep).flatten()]
    if prefer_larger:
        # Prefer enclosing whole-wreck boxes over higher-confidence nested sub-parts
        picked.sort(key=lambda b: ((b[2] - b[0]) * (b[3] - b[1]), b[4]), reverse=True)
    else:
        # Sort descending by confidence so highest-confidence box/label wins merges
        picked.sort(key=lambda b: b[4], reverse=True)

    merged: list[tuple[int, int, int, int, float, str]] = []
    for bx1, by1, bx2, by2, bconf, blabel in picked:
        b_area = max(1, (bx2 - bx1) * (by2 - by1))
        dup = False
        for fx1, fy1, fx2, fy2, _, _ in merged:
            ix1, iy1 = max(bx1, fx1), max(by1, fy1)
            ix2, iy2 = min(bx2, fx2), min(by2, fy2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if inter == 0:
                continue
            f_area = max(1, (fx2 - fx1) * (fy2 - fy1))
            contain_thresh = 0.55 if prefer_larger else 0.72
            if (inter / min(b_area, f_area)) > contain_thresh:
                dup = True
                break
        if not dup:
            merged.append((bx1, by1, bx2, by2, bconf, blabel))

    # Order top-to-bottom, left-to-right for tidy numbering
    merged.sort(key=lambda b: (b[1], b[0]))
    return merged


def run_detection(
    bundle: dict[str, Any],
    raw_bgr: np.ndarray,
    enh_bgr: np.ndarray,
    conf_thresh: float = DEFAULT_CONF_THRESH,
    deep_scan: bool = True,
) -> list[tuple[int, int, int, int, float, str]]:
    """Run full-frame detection plus optional batched 2x2 tile pass."""
    model = bundle["model"]
    mode = bundle["mode"]
    bg_ids: set[int] = bundle["bg_ids"]
    use_half = bundle.get("device") == "cuda"

    h, w = raw_bgr.shape[:2]
    full_area = float(w * h)
    found: list[tuple[int, int, int, int, float, str]] = []

    def extract_boxes(
        res: Any, tx1: int, ty1: int, tx2: int, ty2: int, is_tile: bool
    ) -> None:
        tile_area = float((tx2 - tx1) * (ty2 - ty1))
        names = res.names
        for box in res.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            lbl = (
                names[cls_id]
                if isinstance(names, (list, tuple))
                else names.get(cls_id, str(cls_id))
            )
            lbl_str = str(lbl)

            if mode == "fathomnet" and lbl_str.lower() not in FATHOMNET_DEBRIS_CLASSES:
                continue
            if mode == "world" and cls_id in bg_ids:
                continue
            if mode in ("pf", "clip+yoloe", "base") and is_water_bg(lbl_str):
                continue

            # Normalize proxy labels so reports show clean debris labels
            if mode in ("pf", "clip+yoloe"):
                lbl_str = "marine debris"
            elif mode == "fathomnet":
                lbl_str = "trash"
            elif mode == "sonar":
                lbl_str = "sonar target"

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            gx1 = max(0, int(x1 + tx1))
            gy1 = max(0, int(y1 + ty1))
            gx2 = min(w, int(x2 + tx1))
            gy2 = min(h, int(y2 + ty1))

            bw = max(0, gx2 - gx1)
            bh = max(0, gy2 - gy1)
            area = bw * bh
            if area < 40:
                continue
            if mode == "fathomnet" and area < 900 and conf < 0.65:
                continue
            if mode == "sonar" and ((bh / float(h)) > 0.88 or (bw / float(w)) > 0.88):
                continue
            if is_tile and (area / tile_area) > 0.72:
                continue
            if (area / full_area) > 0.72:
                continue

            found.append((gx1, gy1, gx2, gy2, conf, lbl_str))

    effective_conf = min(conf_thresh, 0.20) if mode == "sonar" else conf_thresh
    pred_iou = 0.65 if mode == "sonar" else 0.45
    pred_agnostic = mode != "sonar"
    full_res = model.predict(
        raw_bgr,
        conf=effective_conf,
        iou=pred_iou,
        imgsz=640,
        half=use_half,
        agnostic_nms=pred_agnostic,
        max_det=200,
        verbose=False,
    )[0]
    extract_boxes(full_res, 0, 0, w, h, is_tile=False)

    faint_conf = min(effective_conf, 0.12) if mode == "fathomnet" else effective_conf

    # Full-frame pass on CLAHE-enhanced image to catch faint translucent covers
    if deep_scan and mode in ("fathomnet", "pf", "custom"):
        enh_full_res = model.predict(
            enh_bgr,
            conf=faint_conf,
            iou=pred_iou,
            imgsz=640,
            half=use_half,
            agnostic_nms=pred_agnostic,
            max_det=200,
            verbose=False,
        )[0]
        extract_boxes(enh_full_res, 0, 0, w, h, is_tile=False)

    run_tiles = deep_scan and w >= 420 and h >= 320 and (mode != "sonar" or not found)
    if run_tiles:
        coords = make_tiles(w, h, n=2, overlap=0.18)
        crops = [enh_bgr[ty1:ty2, tx1:tx2] for tx1, ty1, tx2, ty2 in coords]
        if crops:
            tile_results = model.predict(
                crops,
                conf=faint_conf,
                iou=pred_iou,
                imgsz=640,
                half=use_half,
                agnostic_nms=pred_agnostic,
                max_det=150,
                verbose=False,
            )
            for res, (tx1, ty1, tx2, ty2) in zip(tile_results, coords):
                extract_boxes(res, tx1, ty1, tx2, ty2, is_tile=True)

    return filter_and_merge(found, iou_thresh=0.38, prefer_larger=(mode == "sonar"))
