"""Image annotation and export helpers."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .config import (
    GRID_COLOR,
    HOTSPOT_BORDER_COLOR,
    HOTSPOT_FILL_COLOR,
    HOTSPOT_TEXT_COLOR,
)

# High-contrast BGR colors mapped deterministically per object type
LABEL_PALETTE: list[tuple[int, int, int]] = [
    (255, 200, 0),    # Cyan-Blue
    (0, 215, 255),    # Amber Yellow
    (80, 220, 80),    # Vivid Green
    (255, 110, 220),  # Magenta-Pink
    (0, 145, 255),    # Orange
    (110, 110, 255),  # Coral Red
    (230, 230, 80),   # Aqua
    (200, 140, 255),  # Lavender
]


def get_label_color(label: str) -> tuple[int, int, int]:
    """Return a consistent bright BGR color for any debris object label."""
    idx = sum(ord(ch) for ch in label.lower()) % len(LABEL_PALETTE)
    return LABEL_PALETTE[idx]


def draw_grid_and_boxes(
    img_bgr: np.ndarray,
    records: list[dict[str, Any]],
    hotspot: dict[str, Any] | None = None,
    show_labels: bool = True,
    show_grid: bool = False,
) -> np.ndarray:
    """Draw color-coded bounding boxes and crisp object-type pill labels. Returns RGB."""
    out = img_bgr.copy()
    h, w = out.shape[:2]
    thick = max(2, int(round(min(w, h) / 380)))

    if show_grid:
        if hotspot:
            r, c = hotspot["row_idx"], hotspot["col_idx"]
            x1, y1 = int(w * c / 3), int(h * r / 3)
            x2, y2 = int(w * (c + 1) / 3), int(h * (r + 1) / 3)

            overlay = out.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), HOTSPOT_FILL_COLOR, -1)
            cv2.addWeighted(overlay, 0.16, out, 0.84, 0, out)
            cv2.rectangle(
                out, (x1 + 2, y1 + 2), (x2 - 2, y2 - 2), HOTSPOT_BORDER_COLOR, 3
            )
            cv2.putText(
                out,
                "HOTSPOT",
                (x1 + 8, max(24, y2 - 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                HOTSPOT_TEXT_COLOR,
                2,
            )

        for i in range(1, 3):
            cv2.line(out, (int(w * i / 3), 0), (int(w * i / 3), h), GRID_COLOR, 1)
            cv2.line(out, (0, int(h * i / 3)), (w, int(h * i / 3)), GRID_COLOR, 1)

        row_codes = ["A", "B", "C"]
        for r in range(3):
            for c in range(3):
                pos = (int(w * c / 3) + 8, int(h * r / 3) + 24)
                cv2.putText(
                    out,
                    f"{row_codes[r]}{c + 1}",
                    pos,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    GRID_COLOR,
                    2,
                )

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.45, min(0.68, min(w, h) / 1000.0))
    font_thick = max(1, int(round(font_scale * 2.2)))

    for rec in records:
        x1, y1, x2, y2 = rec["box"]
        label = str(rec.get("label", "Marine Debris"))
        color = get_label_color(label)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)

        if show_labels:
            tag = f"{label} {rec.get('conf', 0):.0f}%"
            (tw, th), baseline = cv2.getTextSize(tag, font, font_scale, font_thick)
            pad_x, pad_y = 6, 4
            pill_w = tw + pad_x * 2
            pill_h = th + baseline + pad_y * 2

            # Clamp horizontally so pill never clips off the right edge
            px1 = min(max(0, x1), max(0, w - pill_w))
            px2 = min(w, px1 + pill_w)

            # Place above box when space permits, otherwise inside top of box
            if y1 - pill_h >= 0:
                py1, py2 = y1 - pill_h, y1
            else:
                py1, py2 = max(0, y1), min(h, y1 + pill_h)

            cv2.rectangle(out, (px1, py1), (px2, py2), color, -1)

            # Choose dark text on bright colors, white text on darker colors
            luminance = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
            text_color = (15, 23, 42) if luminance > 140 else (255, 255, 255)
            cv2.putText(
                out,
                tag,
                (px1 + pad_x, py2 - baseline - pad_y),
                font,
                font_scale,
                text_color,
                font_thick,
                cv2.LINE_AA,
            )

    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def encode_png_bytes(img_rgb: np.ndarray) -> bytes:
    """Encode an RGB numpy image to PNG bytes."""
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise ValueError("Failed to encode image as PNG.")
    return buf.tobytes()
