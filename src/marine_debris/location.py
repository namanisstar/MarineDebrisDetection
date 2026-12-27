"""Survey location parsing, EXIF/XMP/drone GPS extraction, reverse geocoding, and map URLs."""

from __future__ import annotations

import io
import json
import re
import urllib.request
from typing import Any
from urllib.parse import quote_plus

from PIL import Image

_COORD_PATTERN = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*$"
)
_XMP_BLOCK_RE = re.compile(
    rb"<x:xmpmeta\b[^>]*>.*?</x:xmpmeta>", re.DOTALL | re.IGNORECASE
)
_XMP_DMS_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)(?:\s*,\s*(\d+(?:\.\d+)?))?\s*([NSEWnsew])\s*$"
)

_EXIF_MAKE_TAG = 271
_EXIF_MODEL_TAG = 272
_EXIF_DATETIME_TAG = 306
_EXIF_IFD_TAG = 34665
_EXIF_DATETIME_ORIGINAL_TAG = 36867
_EXIF_GPS_IFD_TAG = 34853

_NOMINATIM_USER_AGENT = "MarineDebrisDetection/2.0"


def _clean_str(val: Any) -> str:
    """Normalize EXIF/XMP string or bytes values, stripping null bytes and whitespace."""
    if val is None:
        return ""
    if isinstance(val, bytes):
        text = val.decode("utf-8", errors="ignore")
    else:
        text = str(val)
    return text.replace("\x00", "").strip()


def _to_float(val: Any) -> float | None:
    """Safely convert IFDRational, (num, den) tuple, int, float, or str to float."""
    if val is None:
        return None
    if isinstance(val, tuple) and len(val) == 2:
        num, den = val
        try:
            den_f = float(den)
            if den_f == 0:
                return None
            return float(num) / den_f
        except (TypeError, ValueError):
            return None
    if hasattr(val, "numerator") and hasattr(val, "denominator"):
        try:
            den_f = float(val.denominator)
            if den_f == 0:
                return None
            return float(val.numerator) / den_f
        except (TypeError, ValueError):
            return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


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


def _dms_to_decimal(dms: Any, ref: Any) -> float | None:
    if not dms or len(dms) != 3:
        return None
    deg = _to_float(dms[0])
    minutes = _to_float(dms[1])
    seconds = _to_float(dms[2])
    if deg is None or minutes is None or seconds is None:
        return None
    value = deg + (minutes / 60.0) + (seconds / 3600.0)
    ref_str = _clean_str(ref).upper()
    if ref_str in {"S", "W"}:
        value = -value
    return value


def _parse_xmp_coord(raw: str) -> float | None:
    """Parse XMP coordinate in decimal or '12,56.52N' / '12,56,31.2S' format."""
    text = _clean_str(raw)
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        pass
    match = _XMP_DMS_RE.match(text)
    if not match:
        return None
    deg = float(match.group(1))
    minutes = float(match.group(2))
    seconds = float(match.group(3)) if match.group(3) else 0.0
    ref = match.group(4).upper()
    value = deg + (minutes / 60.0) + (seconds / 3600.0)
    if ref in {"S", "W"}:
        value = -value
    return value


def _find_xmp_field(xmp_text: str, tag_name: str) -> str:
    """Extract an XMP attribute or element text value matching tag_name."""
    # Attribute form: drone-dji:GpsLatitude="12.9420"
    attr_re = re.compile(
        rf'(?:[\w-]+:)?{re.escape(tag_name)}\s*=\s*"([^"]+)"',
        re.IGNORECASE,
    )
    m = attr_re.search(xmp_text)
    if m:
        return _clean_str(m.group(1))
    # Element form: <photoshop:City>Mangalore</photoshop:City>
    elem_re = re.compile(
        rf"<(?:[\w-]+:)?{re.escape(tag_name)}\b[^>]*>([^<]+)</(?:[\w-]+:)?{re.escape(tag_name)}>",
        re.IGNORECASE,
    )
    m = elem_re.search(xmp_text)
    if m:
        return _clean_str(m.group(1))
    return ""


def _extract_xmp_metadata(image_bytes: bytes) -> dict[str, Any]:
    """Parse embedded XMP/DJI drone GPS and IPTC/Photoshop place metadata."""
    result: dict[str, Any] = {
        "coords": None,
        "altitude_m": None,
        "place_hint": None,
    }
    if not image_bytes:
        return result
    match = _XMP_BLOCK_RE.search(image_bytes)
    if not match:
        return result
    xmp_text = match.group(0).decode("utf-8", errors="ignore")

    # GPS: prefer DJI drone decimal tags, fallback to XMP exif:GPS*
    lat_raw = _find_xmp_field(xmp_text, "GpsLatitude") or _find_xmp_field(
        xmp_text, "GPSLatitude"
    )
    lon_raw = _find_xmp_field(xmp_text, "GpsLongitude") or _find_xmp_field(
        xmp_text, "GPSLongitude"
    )
    lat = _parse_xmp_coord(lat_raw)
    lon = _parse_xmp_coord(lon_raw)
    if (
        lat is not None
        and lon is not None
        and -90.0 <= lat <= 90.0
        and -180.0 <= lon <= 180.0
    ):
        result["coords"] = (round(lat, 6), round(lon, 6))

    alt_raw = _find_xmp_field(xmp_text, "AbsoluteAltitude") or _find_xmp_field(
        xmp_text, "RelativeAltitude"
    )
    alt = _to_float(alt_raw)
    if alt is not None:
        result["altitude_m"] = round(alt, 1)

    place_parts: list[str] = []
    for field in ("Location", "City", "State", "Country"):
        val = _find_xmp_field(xmp_text, field)
        if val and val not in place_parts:
            place_parts.append(val)
    if place_parts:
        result["place_hint"] = ", ".join(place_parts)

    return result


def extract_image_metadata(image_bytes: bytes) -> dict[str, Any]:
    """Extract location (EXIF/XMP/drone GPS & place tags), altitude, camera, and timestamp."""
    meta: dict[str, Any] = {
        "coords": None,
        "altitude_m": None,
        "gps_source": "None",
        "place_hint": None,
        "captured_at": None,
        "camera": None,
        "dimensions": None,
        "format": None,
    }
    if not image_bytes:
        return meta

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            meta["format"] = img.format
            meta["dimensions"] = f"{img.width} x {img.height}"

            exif = img.getexif()
            if exif:
                make = _clean_str(exif.get(_EXIF_MAKE_TAG))
                model = _clean_str(exif.get(_EXIF_MODEL_TAG))
                if make and model:
                    meta["camera"] = (
                        model if model.lower().startswith(make.lower()) else f"{make} {model}"
                    )
                elif make or model:
                    meta["camera"] = make or model

                captured = _clean_str(exif.get(_EXIF_DATETIME_TAG))
                try:
                    exif_ifd = exif.get_ifd(_EXIF_IFD_TAG)
                    if exif_ifd:
                        orig = _clean_str(exif_ifd.get(_EXIF_DATETIME_ORIGINAL_TAG))
                        if orig:
                            captured = orig
                except Exception:
                    pass
                if captured:
                    meta["captured_at"] = captured

                try:
                    gps_ifd = exif.get_ifd(_EXIF_GPS_IFD_TAG)
                except Exception:
                    gps_ifd = None

                if gps_ifd:
                    lat_dms = gps_ifd.get(2)
                    lat_ref = _clean_str(gps_ifd.get(1))
                    lon_dms = gps_ifd.get(4)
                    lon_ref = _clean_str(gps_ifd.get(3))

                    if lat_dms and lat_ref and lon_dms and lon_ref:
                        lat = _dms_to_decimal(lat_dms, lat_ref)
                        lon = _dms_to_decimal(lon_dms, lon_ref)
                        if (
                            lat is not None
                            and lon is not None
                            and -90.0 <= lat <= 90.0
                            and -180.0 <= lon <= 180.0
                        ):
                            meta["coords"] = (round(lat, 6), round(lon, 6))
                            meta["gps_source"] = "EXIF GPS"

                    alt_val = _to_float(gps_ifd.get(6))
                    if alt_val is not None:
                        alt_ref = gps_ifd.get(5, 0)
                        if isinstance(alt_ref, bytes):
                            is_below = alt_ref[:1] == b"\x01"
                        else:
                            is_below = str(alt_ref).strip() == "1"
                        meta["altitude_m"] = round(-alt_val if is_below else alt_val, 1)
    except Exception:
        pass

    xmp = _extract_xmp_metadata(image_bytes)
    if meta["coords"] is None and xmp["coords"] is not None:
        meta["coords"] = xmp["coords"]
        meta["gps_source"] = "XMP / Drone GPS"
    if meta["altitude_m"] is None and xmp["altitude_m"] is not None:
        meta["altitude_m"] = xmp["altitude_m"]
    if xmp["place_hint"]:
        meta["place_hint"] = xmp["place_hint"]
        if meta["coords"] is None:
            meta["gps_source"] = "XMP Place Metadata"

    return meta


def extract_exif_gps(image_bytes: bytes) -> tuple[float, float] | None:
    """Extract (lat, lon) from image EXIF/XMP/drone GPS metadata, or return None."""
    return extract_image_metadata(image_bytes)["coords"]


def reverse_geocode(
    lat: float, lon: float, timeout: float = 4.0
) -> str | None:
    """Resolve (lat, lon) into a concise human-readable place name via Nominatim."""
    url = (
        f"https://nominatim.openstreetmap.org/reverse"
        f"?format=jsonv2&lat={lat:.6f}&lon={lon:.6f}&zoom=14"
    )
    req = urllib.request.Request(
        url,
        headers={"User-Agent": _NOMINATIM_USER_AGENT},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            data = json.loads(resp.read().decode("utf-8"))
        address = data.get("address") or {}
        parts: list[str] = []
        for key in (
            "beach",
            "tourism",
            "suburb",
            "neighbourhood",
            "village",
            "town",
            "city",
            "county",
            "state",
            "country",
        ):
            val = str(address.get(key, "")).strip()
            if val and val not in parts:
                parts.append(val)
        if parts:
            return ", ".join(parts[:4])
        display = str(data.get("display_name", "")).strip()
        return display or None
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
