"""SQLite persistence for scan history using the existing marine_debris.db schema."""

from __future__ import annotations

import sqlite3
from collections import Counter
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import DB_PATH


def _connect(db_path: Path | str) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path: Path | str = DB_PATH) -> None:
    """Ensure database directory and tables exist."""
    with closing(_connect(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                scan_area TEXT,
                total_debris INTEGER NOT NULL,
                most_common_type TEXT,
                hotspot_sector TEXT,
                hotspot_zone TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scan_id INTEGER NOT NULL,
                item_number INTEGER NOT NULL,
                debris_type TEXT NOT NULL,
                confidence_percent REAL NOT NULL,
                sector TEXT NOT NULL,
                zone TEXT NOT NULL,
                FOREIGN KEY (scan_id) REFERENCES scans(id) ON DELETE CASCADE
            )
            """
        )
        conn.commit()


def save_scan(
    scan_area: str,
    verdict: dict[str, Any],
    records: list[dict[str, Any]],
    db_path: Path | str = DB_PATH,
) -> int:
    """Insert a scan summary and all detection records, returning the scan ID."""
    init_db(db_path)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total_debris = int(verdict["total_count"])

    if records:
        most_common_type = Counter(
            str(r.get("label", "debris")) for r in records
        ).most_common(1)[0][0]
    else:
        most_common_type = "None"

    hotspot = verdict.get("hotspot")
    hotspot_sector = hotspot["sector"] if hotspot else None
    hotspot_zone = hotspot["zone"] if hotspot else None

    with closing(_connect(db_path)) as conn:
        cur = conn.execute(
            """
            INSERT INTO scans (
                timestamp, scan_area, total_debris,
                most_common_type, hotspot_sector, hotspot_zone
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                scan_area.strip() if scan_area else "",
                total_debris,
                most_common_type,
                hotspot_sector,
                hotspot_zone,
            ),
        )
        scan_id = int(cur.lastrowid)

        if records:
            conn.executemany(
                """
                INSERT INTO detections (
                    scan_id, item_number, debris_type,
                    confidence_percent, sector, zone
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        scan_id,
                        int(r["id"]),
                        str(r.get("label", "debris")),
                        float(r.get("conf", 0.0)),
                        str(r["sector"]),
                        str(r["zone"]),
                    )
                    for r in records
                ],
            )
        conn.commit()
    return scan_id


def fetch_recent_scans(
    limit: int = 20, db_path: Path | str = DB_PATH
) -> list[dict[str, Any]]:
    """Return recent scan rows ordered newest-first."""
    init_db(db_path)
    with closing(_connect(db_path)) as conn:
        rows = conn.execute(
            """
            SELECT id, timestamp, scan_area, total_debris,
                   most_common_type, hotspot_sector, hotspot_zone
            FROM scans
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
    return [dict(row) for row in rows]


def clear_history(db_path: Path | str = DB_PATH) -> None:
    """Remove all scan and detection history rows."""
    init_db(db_path)
    with closing(_connect(db_path)) as conn:
        conn.execute("DELETE FROM detections")
        conn.execute("DELETE FROM scans")
        conn.commit()
