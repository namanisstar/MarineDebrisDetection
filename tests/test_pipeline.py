"""Unit tests for the marine_debris package."""

from __future__ import annotations

import csv
import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from marine_debris.analysis import (  # noqa: E402
    build_csv,
    classify_severity,
    compute_coverage_percent,
    get_hotspot,
    map_sector,
    summarize_verdict,
)
from marine_debris.database import (  # noqa: E402
    clear_history,
    fetch_recent_scans,
    init_db,
    save_scan,
)
from marine_debris.detector import (  # noqa: E402
    boost_contrast,
    filter_and_merge,
    select_model_route,
)
from marine_debris.location import (  # noqa: E402
    build_map_urls,
    extract_exif_gps,
    extract_image_metadata,
    parse_coordinates,
)
from marine_debris.visualization import (  # noqa: E402
    draw_grid_and_boxes,
    encode_png_bytes,
)


class TestAnalysis(unittest.TestCase):
    def test_map_sector_corners_and_center(self) -> None:
        self.assertEqual(map_sector(10, 10, 300, 300)["sector"], "A1")
        self.assertEqual(map_sector(150, 150, 300, 300)["sector"], "B2")
        self.assertEqual(map_sector(299, 299, 300, 300)["sector"], "C3")

    def test_get_hotspot(self) -> None:
        self.assertIsNone(get_hotspot([]))
        records = [
            {"sector": "A1", "zone": "Top-Left", "row_idx": 0, "col_idx": 0, "area": 100},
            {"sector": "B2", "zone": "Middle-Center", "row_idx": 1, "col_idx": 1, "area": 50},
            {"sector": "B2", "zone": "Middle-Center", "row_idx": 1, "col_idx": 1, "area": 60},
        ]
        hotspot = get_hotspot(records)
        self.assertIsNotNone(hotspot)
        self.assertEqual(hotspot["sector"], "B2")
        self.assertEqual(hotspot["count"], 2)
        self.assertAlmostEqual(hotspot["share_percent"], 66.7)

    def test_compute_coverage_percent_no_double_count(self) -> None:
        records = [
            {"box": (0, 0, 50, 50)},
            {"box": (0, 0, 50, 50)},  # Identical overlapping box
        ]
        cov = compute_coverage_percent(records, img_w=100, img_h=100)
        self.assertAlmostEqual(cov, 25.0)
        self.assertEqual(compute_coverage_percent([], 100, 100), 0.0)

    def test_classify_severity(self) -> None:
        self.assertEqual(classify_severity(0, 0.0), "Clean")
        self.assertEqual(classify_severity(2, 2.0), "Low")
        self.assertEqual(classify_severity(4, 3.0), "Moderate")
        self.assertEqual(classify_severity(2, 6.0), "Moderate")
        self.assertEqual(classify_severity(11, 2.0), "High")
        self.assertEqual(classify_severity(2, 16.0), "High")

    def test_summarize_verdict_clean_and_debris(self) -> None:
        clean = summarize_verdict([], 200, 200)
        self.assertFalse(clean["has_debris"])
        self.assertEqual(clean["status"], "No Debris Detected")
        self.assertEqual(clean["severity"], "Clean")
        self.assertIsNone(clean["hotspot"])

        records = [
            {
                "id": 1,
                "label": "plastic bottle",
                "conf": 80.0,
                "area": 400,
                "box": (10, 10, 30, 30),
                "sector": "A1",
                "zone": "Top-Left",
                "row_idx": 0,
                "col_idx": 0,
            }
        ]
        found = summarize_verdict(records, 200, 200)
        self.assertTrue(found["has_debris"])
        self.assertEqual(found["status"], "Debris Detected")
        self.assertEqual(found["total_count"], 1)
        self.assertAlmostEqual(found["avg_confidence"], 80.0)
        self.assertAlmostEqual(found["coverage_percent"], 1.0)

    def test_build_csv(self) -> None:
        records = [
            {
                "id": 1,
                "label": "bottle",
                "conf": 75.5,
                "sector": "A2",
                "zone": "Top-Center",
                "area": 250,
            }
        ]
        text = build_csv(records, {})
        rows = list(csv.reader(io.StringIO(text)))
        self.assertEqual(
            rows[0],
            ["ID", "Label", "Confidence_Percent", "Sector", "Zone", "Area_Px"],
        )
        self.assertEqual(rows[1], ["1", "bottle", "75.5", "A2", "Top-Center", "250"])


class TestDetectorAndVisualization(unittest.TestCase):
    def test_filter_and_merge_preserves_top_label(self) -> None:
        raw = [
            (10, 10, 60, 60, 0.45, "low_conf_label"),
            (12, 12, 58, 58, 0.85, "plastic_bottle"),
            (150, 150, 200, 200, 0.60, "can"),
        ]
        merged = filter_and_merge(raw, iou_thresh=0.38)
        self.assertEqual(len(merged), 2)
        labels = [b[5] for b in merged]
        self.assertIn("plastic_bottle", labels)
        self.assertIn("can", labels)
        self.assertNotIn("low_conf_label", labels)

    def test_filter_and_merge_prefer_larger_keeps_whole_wreck(self) -> None:
        raw = [
            (240, 80, 580, 430, 0.28, "sonar target"),  # Whole wreck
            (370, 85, 440, 220, 0.34, "sonar target"),  # Nested wing sub-part
        ]
        merged = filter_and_merge(raw, iou_thresh=0.38, prefer_larger=True)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0][:4], (240, 80, 580, 430))

    def test_boost_contrast_and_render_png(self) -> None:
        img = np.zeros((180, 240, 3), dtype=np.uint8)
        img[:, :, 0] = 120
        enh = boost_contrast(img)
        self.assertEqual(enh.shape, img.shape)

        records = [
            {
                "id": 1,
                "label": "debris",
                "conf": 70.0,
                "box": (20, 20, 80, 80),
                "sector": "A1",
                "zone": "Top-Left",
                "row_idx": 0,
                "col_idx": 0,
                "area": 3600,
            }
        ]
        hotspot = get_hotspot(records)
        rgb = draw_grid_and_boxes(enh, records, hotspot, show_labels=True)
        self.assertEqual(rgb.shape, img.shape)

        png_bytes = encode_png_bytes(rgb)
        self.assertTrue(png_bytes.startswith(b"\x89PNG"))


class TestDatabase(unittest.TestCase):
    def test_save_fetch_and_clear(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test_debris.db"
            init_db(db_path)

            records = [
                {
                    "id": 1,
                    "label": "bottle",
                    "conf": 82.5,
                    "sector": "B2",
                    "zone": "Middle-Center",
                    "row_idx": 1,
                    "col_idx": 1,
                    "area": 400,
                    "box": (50, 50, 70, 70),
                }
            ]
            verdict = summarize_verdict(records, 200, 200)
            scan_id = save_scan("Test Beach", verdict, records, db_path=db_path)
            self.assertGreater(scan_id, 0)

            rows = fetch_recent_scans(limit=10, db_path=db_path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["scan_area"], "Test Beach")
            self.assertEqual(rows[0]["total_debris"], 1)
            self.assertEqual(rows[0]["hotspot_sector"], "B2")

            clear_history(db_path=db_path)
            self.assertEqual(fetch_recent_scans(limit=10, db_path=db_path), [])


class TestLocation(unittest.TestCase):
    def test_parse_coordinates(self) -> None:
        self.assertEqual(parse_coordinates("12.9420, 74.8012"), (12.942, 74.8012))
        self.assertEqual(parse_coordinates(" -33.8688 , 151.2093 "), (-33.8688, 151.2093))
        self.assertIsNone(parse_coordinates("95.0, 10.0"))
        self.assertIsNone(parse_coordinates("12.0, 200.0"))
        self.assertIsNone(parse_coordinates("Panambur Beach, Mangalore"))
        self.assertIsNone(parse_coordinates(""))

    def test_extract_exif_gps_without_exif(self) -> None:
        buf = io.BytesIO()
        Image.new("RGB", (32, 32), color=(10, 20, 30)).save(buf, format="PNG")
        self.assertIsNone(extract_exif_gps(buf.getvalue()))
        self.assertIsNone(extract_exif_gps(b""))

    def test_extract_image_metadata_exif_gps_and_camera(self) -> None:
        exif = Image.Exif()
        exif[271] = "DJI"
        exif[272] = "Mavic 3"
        exif[306] = "2026:12:27 10:15:30"
        exif[34853] = {
            1: "N",
            2: (12.0, 56.0, 31.2),
            3: "E",
            4: (74.0, 48.0, 4.32),
            5: 0,
            6: 45.5,
        }
        buf = io.BytesIO()
        Image.new("RGB", (64, 48), color=(0, 80, 140)).save(
            buf, format="JPEG", exif=exif.tobytes()
        )
        meta = extract_image_metadata(buf.getvalue())
        self.assertIsNotNone(meta["coords"])
        self.assertAlmostEqual(meta["coords"][0], 12.942, places=3)
        self.assertAlmostEqual(meta["coords"][1], 74.8012, places=3)
        self.assertEqual(meta["gps_source"], "EXIF GPS")
        self.assertAlmostEqual(meta["altitude_m"], 45.5, places=1)
        self.assertEqual(meta["camera"], "DJI Mavic 3")
        self.assertEqual(meta["captured_at"], "2026:12:27 10:15:30")
        self.assertEqual(meta["dimensions"], "64 x 48")
        self.assertEqual(meta["format"], "JPEG")

    def test_extract_image_metadata_xmp_drone_gps_and_place(self) -> None:
        xmp_drone = (
            b'<x:xmpmeta xmlns:x="adobe:ns:meta/">'
            b'<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            b'<rdf:Description drone-dji:GpsLatitude="-33.8688" '
            b'drone-dji:GpsLongitude="151.2093" '
            b'drone-dji:AbsoluteAltitude="12.4" />'
            b"</rdf:RDF></x:xmpmeta>"
        )
        meta = extract_image_metadata(xmp_drone)
        self.assertEqual(meta["coords"], (-33.8688, 151.2093))
        self.assertEqual(meta["gps_source"], "XMP / Drone GPS")
        self.assertAlmostEqual(meta["altitude_m"], 12.4, places=1)

        xmp_place = (
            b'<x:xmpmeta xmlns:x="adobe:ns:meta/">'
            b"<rdf:Description><photoshop:City>Mangalore</photoshop:City>"
            b"<photoshop:Country>India</photoshop:Country></rdf:Description>"
            b"</x:xmpmeta>"
        )
        meta_place = extract_image_metadata(xmp_place)
        self.assertIsNone(meta_place["coords"])
        self.assertEqual(meta_place["place_hint"], "Mangalore, India")
        self.assertEqual(meta_place["gps_source"], "XMP Place Metadata")

    def test_extract_image_metadata_xmp_exif_dms(self) -> None:
        xmp_dms = (
            b'<x:xmpmeta xmlns:x="adobe:ns:meta/">'
            b'<rdf:Description exif:GPSLatitude="12,56.52N" exif:GPSLongitude="74,48.072E" />'
            b"</x:xmpmeta>"
        )
        meta = extract_image_metadata(xmp_dms)
        self.assertIsNotNone(meta["coords"])
        self.assertAlmostEqual(meta["coords"][0], 12.942, places=3)
        self.assertAlmostEqual(meta["coords"][1], 74.8012, places=3)
        self.assertEqual(meta["gps_source"], "XMP / Drone GPS")

    def test_build_map_urls(self) -> None:
        embed_h, direct_h = build_map_urls("Panambur Beach, Mangalore", map_type="h")
        self.assertIn("t=h", embed_h)
        self.assertIn("Panambur+Beach", embed_h)
        self.assertIn("output=embed", embed_h)
        self.assertIn("google.com/maps/search", direct_h)

        embed_m, _ = build_map_urls("12.942, 74.8012", map_type="m")
        self.assertIn("t=m", embed_m)


class TestDynamicRouting(unittest.TestCase):
    def test_select_model_route(self) -> None:
        keys, _ = select_model_route({"scene_key": "clean_non_debris", "debris_prob": 0.0})
        self.assertEqual(keys, [])

        keys, _ = select_model_route({"scene_key": "wildlife_animal", "debris_prob": 0.0})
        self.assertEqual(keys, [])

        keys, _ = select_model_route({"scene_key": "side_scan_sonar", "debris_prob": 0.99})
        self.assertEqual(keys, ["sonar_yoloe"])

        keys, _ = select_model_route({"scene_key": "underwater_debris", "debris_prob": 0.9})
        self.assertEqual(keys, ["fathomnet", "yoloe"])

        keys, _ = select_model_route({"scene_key": "coastal_surface_debris", "debris_prob": 0.85})
        self.assertEqual(keys, ["fathomnet", "yoloe"])

        keys, _ = select_model_route({"scene_key": "beach_dry_litter", "debris_prob": 0.88})
        self.assertEqual(keys, ["world", "fathomnet", "yoloe"])

        keys, _ = select_model_route(None)
        self.assertEqual(keys, ["fathomnet", "yoloe", "base"])


if __name__ == "__main__":
    unittest.main()
