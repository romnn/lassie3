"""Reference events from the user's own catalog, for `lassie3 ssst-terms --catalog`.

Two formats are read:

- Nordic, as written by SEISAN: the first type 1 line of every event block, its
  hypocentre and magnitude. Picks and further solutions are ignored.
- CSV with the columns `time`, `latitude`, `longitude`, `depth_km` and optionally
  `magnitude`; times are UTC unless they say otherwise.
"""

from __future__ import annotations

import csv
import datetime as dt
import logging
import re
from pathlib import Path

from pyrocko import orthodrome as od

from lassie3.settings import RunSettings

logger = logging.getLogger(__name__)


class CatalogFile:
    """Events of one or more files, or of all files in a folder."""

    def __init__(self, paths: list[Path]):
        files = []
        for path in paths:
            if not path.exists():
                raise SystemExit(f"no catalog at {path}")
            files += sorted(p for p in path.iterdir() if p.is_file()) if path.is_dir() else [path]
        self.events = []
        self.files = []
        for file in files:
            events = _read_csv(file) if file.suffix.lower() == ".csv" else _read_nordic(file)
            if events:
                self.events += events
                self.files.append(file.name)
        if not self.events:
            raise SystemExit(f"no events in {', '.join(map(str, paths))}: expected Nordic (SEISAN) files or CSV")
        self.events.sort(key=lambda event: event["time"])
        #: Used in the name of the folder the terms are written to.
        self.name = re.sub(r"[^\w.-]+", "_", paths[0].resolve().stem)
        logger.info("%d events in %d files of catalog %s", len(self.events), len(self.files), self.name)

    def __str__(self) -> str:
        shown = self.files if len(self.files) <= 3 else [self.files[0], "...", self.files[-1]]
        return f"{self.name} ({', '.join(shown)})"

    def load(self, settings: RunSettings) -> list[dict]:
        """Events in the run window and the search volume, as `reference.load` returns them."""
        return [
            event for event in self.events
            if settings.tmin <= event["time"] < settings.tmax and _inside(event, settings.grid)
        ]


def _inside(event: dict, grid) -> bool:
    north, east = od.latlon_to_ne(grid.lat, grid.lon, event["lat"], event["lon"])
    return all(
        low <= value <= high for value, (low, high) in (
            (north, grid.north_bounds), (east, grid.east_bounds), (event["depth"], grid.depth_bounds))
    )


def _read_nordic(path: Path) -> list[dict]:
    events = []
    header = None
    # Collm and SEISAN files are ASCII; Latin-1 accepts whatever else a comment holds.
    for line in path.read_text(encoding="latin-1").splitlines():
        if not line.strip():
            header = None
        elif header is None and line.ljust(80)[79] == "1":
            header = line.ljust(80)
            event = _nordic_event(header)
            if event:
                events.append(event)
    return events


def _nordic_event(line: str) -> dict | None:
    """One type 1 line; None for explosions and for events without a full hypocentre."""
    # Column 23 marks explosions (E) and probable ones (P).
    if line[22] in "EP":
        return None

    def number(first: int, last: int, kind=float, default=None):
        text = line[first - 1:last].strip()
        return kind(text) if text else default

    try:
        lat, lon, depth, second = number(24, 30), number(31, 38), number(39, 43), number(17, 20)
        if None in (lat, lon, depth, second):
            return None
        # Seconds may read 60.0, so they are added instead of passed on.
        time = dt.datetime(
            number(2, 5, int), number(7, 8, int), number(9, 10, int),
            number(12, 13, int, 0), number(14, 15, int, 0), tzinfo=dt.timezone.utc,
        ) + dt.timedelta(seconds=second)
        return _event(time, lat, lon, depth, number(56, 59))
    except (TypeError, ValueError):
        logger.warning("unreadable Nordic line skipped: %s", line.rstrip())
        return None


def _read_csv(path: Path) -> list[dict]:
    events = []
    with open(path, newline="", encoding="utf-8-sig") as file:
        table = csv.DictReader(file)
        missing = {"time", "latitude", "longitude", "depth_km"} - set(table.fieldnames or ())
        if missing:
            raise SystemExit(f"{path} has no column {', '.join(sorted(missing))}")
        for row in table:
            time = dt.datetime.fromisoformat(row["time"].strip().replace("Z", "+00:00"))
            if time.tzinfo is None:
                time = time.replace(tzinfo=dt.timezone.utc)
            magnitude = (row.get("magnitude") or "").strip()
            events.append(_event(
                time.astimezone(dt.timezone.utc), float(row["latitude"]), float(row["longitude"]),
                float(row["depth_km"]), float(magnitude) if magnitude else None,
            ))
    return events


def _event(time: dt.datetime, lat: float, lon: float, depth_km: float, magnitude: float | None) -> dict:
    return {"time": time, "author": "catalog", "lat": lat, "lon": lon, "depth": depth_km * 1e3, "magnitude": magnitude}
