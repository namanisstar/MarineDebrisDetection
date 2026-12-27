"""Survey location parsing, EXIF GPS extraction, and map URL builders."""

from __future__ import annotations

import io
import re
from typing import Any
from urllib.parse import quote_plus

from PIL import Image

_COORD_PATTERN = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*$"
)
_EXIF_GPS_IFD_TAG = 34853


def parse_coordinates(text: str) -> tuple[float, float] | None:
    """Parse a 'lat, lon' string into rounded (lat, lon) or return None."""
    if not text:
        return None
    match = _COORD_PATTERN.match(text)
    if not match:
        return None
    try:
        lat = float(match.group(1))
        lon = float(match.group(2))
    except ValueError:
        return None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None
    return (round(lat, 6), round(lon, 6))


def _dms_to_decimal(dms: Any, ref: str) -> float | None:
    if not dms or len(dms) != 3:
        return None
    try:
        degrees = float(dms[0])
        minutes = float(dms[1])
        seconds = float(dms[2])
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    value = degrees + (minutes / 60.0) + (seconds / 3600.0)
    if ref.upper() in {"S", "W"}:
        value = -value
    return value


def extract_exif_gps(image_bytes: bytes) -> tuple[float, float] | None:
    """Extract (lat, lon) from image EXIF GPS metadata, or return None."""
    if not image_bytes:
        return None
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            exif = img.getexif()
            if not exif:
                return None
            gps_ifd = exif.get_ifd(_EXIF_GPS_IFD_TAG)
            if not gps_ifd:
                return None

            lat_dms = gps_ifd.get(2)
            lat_ref = str(gps_ifd.get(1, "")).strip()
            lon_dms = gps_ifd.get(4)
            lon_ref = str(gps_ifd.get(3, "")).strip()

            if not (lat_dms and lat_ref and lon_dms and lon_ref):
                return None

            lat = _dms_to_decimal(lat_dms, lat_ref)
            lon = _dms_to_decimal(lon_dms, lon_ref)
            if lat is None or lon is None:
                return None
            if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                return None
            return (round(lat, 6), round(lon, 6))
    except Exception:
        return None


def build_map_urls(
    location_query: str, map_type: str = "h"
) -> tuple[str, str]:
    """Return (embed_url, direct_url) for Google Maps.

    map_type: 'h' for hybrid satellite, 'm' for standard road map.
    """
    layer = map_type if map_type in {"h", "m"} else "h"
    encoded = quote_plus(location_query.strip())
    embed_url = f"https://maps.google.com/maps?q={encoded}&t={layer}&z=15&output=embed"
    direct_url = f"https://www.google.com/maps/search/?api=1&query={encoded}"
    return (embed_url, direct_url)
