"""Spatial sector mapping, coverage, severity, verdict, and CSV export."""

from __future__ import annotations

import csv
import io
from collections import defaultdict
from typing import Any

import numpy as np


def map_sector(cx: int, cy: int, w: int, h: int) -> dict[str, Any]:
    """Map a box center coordinate onto a 3x3 sector grid (A1 to C3)."""
    col = min(max(int((cx / max(1, w)) * 3), 0), 2)
    row = min(max(int((cy / max(1, h)) * 3), 0), 2)
    row_codes = ["A", "B", "C"]
    row_names = ["Top", "Middle", "Bottom"]
    col_names = ["Left", "Center", "Right"]
    return {
        "sector": f"{row_codes[row]}{col + 1}",
        "zone": f"{row_names[row]}-{col_names[col]}",
        "row_idx": row,
        "col_idx": col,
    }


def get_hotspot(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Return the 3x3 sector with the highest debris count (tie-break by area)."""
    if not records:
        return None

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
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


def sector_counts(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarize detection counts per sector sorted descending."""
    counts: dict[str, int] = defaultdict(int)
    zones: dict[str, str] = {}
    for rec in records:
        counts[rec["sector"]] += 1
        zones[rec["sector"]] = rec["zone"]
    return [
        {"Sector": sec, "Zone": zones[sec], "Count": cnt}
        for sec, cnt in sorted(counts.items(), key=lambda x: x[1], reverse=True)
    ]


def compute_coverage_percent(
    records: list[dict[str, Any]], img_w: int, img_h: int
) -> float:
    """Compute union bounding-box area percentage without double-counting overlaps."""
    if not records or img_w <= 0 or img_h <= 0:
        return 0.0

    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    for rec in records:
        x1, y1, x2, y2 = rec["box"]
        cx1 = min(max(int(x1), 0), img_w)
        cy1 = min(max(int(y1), 0), img_h)
        cx2 = min(max(int(x2), 0), img_w)
        cy2 = min(max(int(y2), 0), img_h)
        if cx2 > cx1 and cy2 > cy1:
            mask[cy1:cy2, cx1:cx2] = 1

    covered = int(mask.sum())
    return round((covered / float(img_w * img_h)) * 100.0, 2)


def classify_severity(count: int, coverage_pct: float) -> str:
    """Classify debris contamination severity from item count and coverage %."""
    if count <= 0:
        return "Clean"
    if count > 10 or coverage_pct >= 15.0:
        return "High"
    if count >= 4 or coverage_pct >= 5.0:
        return "Moderate"
    return "Low"


def type_counts(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarize detection counts and average confidence per object type."""
    grouped: dict[str, list[float]] = defaultdict(list)
    for rec in records:
        lbl = str(rec.get("label", "Marine Debris"))
        grouped[lbl].append(float(rec.get("conf", 0.0)))
    return [
        {
            "Object Type": lbl,
            "Count": len(confs),
            "Avg Confidence (%)": round(sum(confs) / len(confs), 1),
        }
        for lbl, confs in sorted(
            grouped.items(),
            key=lambda item: (len(item[1]), sum(item[1]) / len(item[1])),
            reverse=True,
        )
    ]


def summarize_verdict(
    records: list[dict[str, Any]], img_w: int, img_h: int
) -> dict[str, Any]:
    """Build a structured debris/no-debris verdict dictionary."""
    total_count = len(records)
    has_debris = total_count > 0
    coverage_pct = compute_coverage_percent(records, img_w, img_h)
    severity = classify_severity(total_count, coverage_pct)
    hotspot = get_hotspot(records)
    types = type_counts(records)
    top_type = types[0]["Object Type"] if types else "None"
    confs = [float(r["conf"]) for r in records]
    avg_conf = round(sum(confs) / len(confs), 1) if confs else 0.0
    max_conf = round(max(confs), 1) if confs else 0.0

    return {
        "has_debris": has_debris,
        "status": "Debris Detected" if has_debris else "No Debris Detected",
        "total_count": total_count,
        "avg_confidence": avg_conf,
        "max_confidence": max_conf,
        "coverage_percent": coverage_pct,
        "severity": severity,
        "hotspot": hotspot,
        "top_type": top_type,
        "type_summary": types,
        "sector_summary": sector_counts(records),
    }


def build_csv(records: list[dict[str, Any]], verdict: dict[str, Any] | None = None) -> str:
    """Build downloadable CSV text for detected debris items."""
    _ = verdict  # Reserved for future metadata export without changing signature
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["ID", "Label", "Confidence_Percent", "Sector", "Zone", "Area_Px"])
    for r in records:
        writer.writerow(
            [
                r["id"],
                r.get("label", "debris"),
                r.get("conf", 0.0),
                r["sector"],
                r["zone"],
                r["area"],
            ]
        )
    return buf.getvalue()
