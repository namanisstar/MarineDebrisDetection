# Marine Debris Detection System

A single-page computer-vision web application built with **Streamlit**, **OpenCV**, **CLIP ViT-B/32**, and **Ultralytics YOLO/YOLOE/YOLO-World** to detect whether an uploaded coastal, underwater, or side-scan sonar image contains marine debris, classify each detected item by object type, map EXIF GPS-tagged survey locations, and persist scan history in SQLite.

## Key Features

- **Single-Page Modern UI:** Drag-and-drop uploader, inline sensitivity & scan controls, verdict card with model/scene metadata pills, KPI summary metrics, and 3 per-image tabs (`Visual Inspection`, `Survey Location`, `Detailed Report`) plus a standalone **Scan History** section backed by SQLite.
- **Dynamic CLIP Scene Routing:** Automatically selects the best detector per uploaded image:
  - **Clean / Non-Debris Scene** (e.g., wildlife, birds, empty water, blank sonar seabed) → Rejected by `CLIP ViT-B/32 (Scene Gate)` → **No Debris Detected**.
  - **Underwater / Coastal Surface Debris** → **`FathomNet/trash-detector (YOLOv8x)`** supplemented with wildlife-safe **`YOLOE-11s`** (`reject_wildlife=True`) to boost recall without boxing marine animals.
  - **Beach / Shoreline Litter** → **`YOLO-World v2 (yolov8m)`** with FathomNet/YOLOE fallback.
  - **Side-Scan Sonar (SSS)** → **`YOLOE-11s (Side-Scan Sonar)`** with whole-target containment merging (`prefer_larger=True`) and CLIP seabed/nadir stripe filtering, labeled honestly as **`Submerged Sonar Debris`**.
- **Per-Box Object-Type Labeling:** Batched CLIP classification labels each detected optical item (`Plastic Bag`, `Plastic Bottle`, `Fishing Net / Rope`, `Plastic Container / Cup`, `Food Wrapper / Packaging`, `Styrofoam / Foam`, `Can / Metal`, `Glass Bottle`, `Cardboard / Paper`, `Rubber / Footwear`, `E-Waste / Electronics`) with color-coded bounding boxes and non-clipping pill labels.
- **Automatic EXIF GPS Extraction:** Extracts GPS coordinates directly from uploaded image metadata to display a Location Summary Card, Satellite/Standard map toggle, interactive pin map, and Google Maps link.

## Project Structure

```text
MarineDebrisDetection/
├── app.py                   # Single-page Streamlit entry point
├── requirements.txt         # Python dependencies
├── README.md
├── .gitignore
├── src/
│   └── marine_debris/
│       ├── __init__.py      # Package exports (v2.0.0)
│       ├── config.py        # Paths, prompts, thresholds, and class lists
│       ├── detector.py      # CLIP scene router, dynamic model loading, tiled inference, NMS
│       ├── analysis.py      # Coverage %, severity, object-type breakdown, verdict, CSV
│       ├── visualization.py # Color-coded object boxes, pill labels, PNG encoding
│       ├── location.py      # EXIF GPS extraction, coordinate parsing, map URLs
│       └── database.py      # SQLite scan history persistence
├── scripts/
│   └── train_model.py       # CLI script to fine-tune YOLOv8 on a custom dataset
├── models/                  # Model weights (.pt files, gitignored)
├── sample_images/           # Example ocean/plastic photos for testing
├── data/                    # SQLite scan history database (gitignored)
├── tests/
│   └── test_pipeline.py     # Unit tests (unittest)
└── archive/                 # Legacy scripts from earlier prototypes
```

## Quick Start

1. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   pip install "https://github.com/ultralytics/CLIP/archive/refs/heads/main.zip"
   ```

2. **Download model weights into `models/`:**
   - Download MBARI's `FathomNet/trash-detector` (`trash_mbari_09072023_640imgsz_50epochs_yolov8.pt`):
     ```powershell
     python -c "import urllib.request; urllib.request.urlretrieve('https://huggingface.co/FathomNet/trash-detector/resolve/main/trash_mbari_09072023_640imgsz_50epochs_yolov8.pt', 'models/trash_mbari_09072023_640imgsz_50epochs_yolov8.pt')"
     ```
   - Place `yoloe-11s-seg-pf.pt`, `yolov8m-worldv2.pt`, and `yolov8n.pt` in `models/` (Ultralytics auto-downloads them if missing).

3. **Run the Streamlit app:**
   ```powershell
   streamlit run app.py
   ```
   Open [http://localhost:8501](http://localhost:8501) in your browser.

## Training a Custom Model

Download a YOLOv8-formatted marine debris dataset (e.g., from Roboflow Universe) and run:

```powershell
python scripts/train_model.py --data dataset/data.yaml --epochs 25 --imgsz 640 --batch 8
```

The best weights are saved to `models/marine_debris_model.pt`, which the router loads automatically when present.

## Running Tests

```powershell
python -m unittest discover -s tests -v
```
