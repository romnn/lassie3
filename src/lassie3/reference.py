"""Fetch an independent catalog to validate the detectors against.

Neither detector's output means much on its own: both produce hundreds of
detections per day on this array, and whether those are earthquakes can only be
settled against a catalog nobody in this pipeline produced.

ISC is used because it redistributes the **WBNET** (West Bohemia Network)
catalog, the dense local network operated over this exact swarm zone. WBNET
reports events down to about ML 0.0, which matters enormously here: on
2024-03-20 the EMSC/BGR catalog contains zero events in the region while WBNET
contains thirteen, all between ML 0.13 and 0.69. A regional catalog with an
ML ~1.5 completeness limit would have wrongly implied that every detection on
this day was a false alarm.
"""

from __future__ import annotations

import datetime as dt
import logging
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from pyrocko import orthodrome as od

from lassie3.settings import Grid, RunSettings

logger = logging.getLogger(__name__)

ISC_EVENT_SERVICE = "http://www.isc.ac.uk/fdsnws/event/1/query"


def search_region(grid: Grid) -> dict[str, float]:
    """The query's bounds: the box of latitude and longitude around the search volume."""
    lats, lons = od.ne_to_latlon(
        grid.lat, grid.lon, np.array([*grid.north_bounds] * 2), np.repeat(grid.east_bounds, 2)
    )
    return {
        "minlatitude": float(lats.min()),
        "maxlatitude": float(lats.max()),
        "minlongitude": float(lons.min()),
        "maxlongitude": float(lons.max()),
    }


def catalog_path(settings: RunSettings) -> Path:
    return settings.results_dir / "_stage" / f"reference-{settings.day_str}.txt"


def fetch(settings: RunSettings) -> Path:
    """Download the reference catalog for the run's day, unless it is there already.

    The ISC keeps revising its bulletin, so a new copy could change the scores of
    runs that did not change.
    """
    out = catalog_path(settings)
    if out.exists():
        return out

    # ISC rejects percent-encoded colons in timestamps, so pass whole days.
    query = urllib.parse.urlencode({
        "starttime": settings.tmin.strftime("%Y-%m-%d"),
        "endtime": (settings.tmax + dt.timedelta(days=1)).strftime("%Y-%m-%d"),
        "format": "text",
        **search_region(settings.grid),
    })
    with urllib.request.urlopen(f"{ISC_EVENT_SERVICE}?{query}", timeout=90) as response:
        body = response.read().decode()
        # An FDSN event service answers 204 with no body when nothing matches.
        nothing_matches = response.status == 204

    # Read first, because a file that is no catalog would be kept from then on.
    if not nothing_matches and not _read(body):
        raise ValueError(f"the ISC answered without a catalog: {body[:200]!r}")
    events = parse(body, settings)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(body)
    logger.info("reference catalog: %d events -> %s", len(events), out)
    return out


def load(settings: RunSettings) -> list[dict]:
    """The cached catalog's events, or none when it was not fetched."""
    path = catalog_path(settings)
    return parse(path.read_text(), settings) if path.exists() else []


def parse(text: str, settings: RunSettings) -> list[dict]:
    """The catalog's events inside the run window and the search volume.

    Whole days are requested, so the window trims them. Neither detector can find
    an event outside the volume, so one there is not a miss.
    """
    grid = settings.grid
    return [
        event
        for event in _read(text)
        if settings.tmin <= event["time"] < settings.tmax
        and grid.contains(*od.latlon_to_ne(grid.lat, grid.lon, event["lat"], event["lon"]), event["depth"])
    ]


def _read(text: str) -> list[dict]:
    """Every event of an FDSN text catalog, in order of time."""
    events = []
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        fields = line.split("|")
        time = dt.datetime.fromisoformat(fields[1].replace("Z", "+00:00"))
        if time.tzinfo is None:
            time = time.replace(tzinfo=dt.timezone.utc)
        events.append({
            "time": time,
            "author": fields[5],
            "lat": float(fields[2]),
            "lon": float(fields[3]),
            # FDSN text reports depth in km; the detectors work in metres.
            "depth": float(fields[4]) * 1e3,
            "magnitude": float(fields[10]) if fields[10] else None,
        })
    return sorted(events, key=lambda e: e["time"])


def pair(first: list[dt.datetime], second: list[dt.datetime], tolerance: float, allowed=None) -> list[int | None]:
    """For each time in `first`, the index of its partner in `second`, or None.

    Partners lie within `tolerance` seconds of each other. The closest two are
    paired first, and each time is used at most once. `allowed(i, j)` can rule
    out a pair.
    """
    candidates = sorted(
        (delta, i, j)
        for i, one in enumerate(first)
        for j, other in enumerate(second)
        if (delta := abs((other - one).total_seconds())) <= tolerance and (allowed is None or allowed(i, j))
    )
    partners: list[int | None] = [None] * len(first)
    used = set()
    for _, i, j in candidates:
        if partners[i] is None and j not in used:
            partners[i] = j
            used.add(j)
    return partners


def match(detections, reference: list[dict], tolerance: float = 5.0,
          max_distance_km: float | None = None) -> list[tuple]:
    """Each reference event with the detection that recovers it, or None.

    Time alone is the key: a detection displaced by kilometres is still a
    recovery of the same earthquake, whereas one displaced by seconds is not.
    The tolerance is wide enough to absorb both the reference catalog's own
    origin-time error and the difference between the two velocity models.

    `max_distance_km` adds an epicentral gate: a detection 15 km away that
    happens to fall inside the time tolerance is an association, not a
    location, and the gate lets recall be reported both ways.
    """
    def near(i: int, j: int) -> bool:
        event, detection = reference[i], detections[j]
        distance = od.distance_accurate50m(event["lat"], event["lon"], detection.lat, detection.lon)
        return distance / 1e3 <= max_distance_km

    partners = pair(
        [event["time"] for event in reference],
        [detection.time for detection in detections],
        tolerance,
        near if max_distance_km is not None else None,
    )
    return [(event, None if j is None else detections[j]) for event, j in zip(reference, partners)]


def recall(pairs: list[tuple]) -> dict:
    """How many reference events a detector recovered, from `match`."""
    recovered = sum(detection is not None for _, detection in pairs)
    return {
        "reference_events": len(pairs),
        "recovered": recovered,
        "recall": round(recovered / len(pairs), 3) if pairs else None,
    }


def accuracy(pairs: list[tuple]) -> dict:
    """Median origin-time, epicentre and depth error against the reference.

    This is the comparison that means something. Detection counts depend on
    where each threshold was placed, but the error against thirteen
    independently located earthquakes is a property of the detector.
    """
    errors, offsets = [], []
    for event, detection in pairs:
        if detection is None:
            continue
        north, east = od.latlon_to_ne(event["lat"], event["lon"], detection.lat, detection.lon)
        errors.append((
            abs((detection.time - event["time"]).total_seconds()),
            od.distance_accurate50m(
                event["lat"], event["lon"], detection.lat, detection.lon
            ) / 1e3,
            abs(detection.depth - event["depth"]) / 1e3,
        ))
        offsets.append((
            (detection.time - event["time"]).total_seconds(),
            north / 1e3,
            east / 1e3,
            (detection.depth - event["depth"]) / 1e3,
        ))

    if not errors:
        return {"matched": 0}

    matrix = np.array(errors)
    bias = np.array(offsets).mean(axis=0)
    return {
        "matched": len(errors),
        "origin_time_median_s": round(float(np.median(matrix[:, 0])), 3),
        "epicentre_median_km": round(float(np.median(matrix[:, 1])), 2),
        "epicentre_max_km": round(float(matrix[:, 1].max()), 2),
        "depth_median_km": round(float(np.median(matrix[:, 2])), 2),
        # Means expose what medians hide: a bimodal depth error averages to
        # several kilometres even when its median is small.
        "origin_time_mean_s": round(float(matrix[:, 0].mean()), 3),
        "epicentre_mean_km": round(float(matrix[:, 1].mean()), 2),
        "depth_mean_km": round(float(matrix[:, 2].mean()), 2),
        # Signed mean offsets (detection minus reference): a systematic
        # displacement shows up here and not in the absolute errors.
        "bias_time_s": round(float(bias[0]), 3),
        "bias_north_km": round(float(bias[1]), 2),
        "bias_east_km": round(float(bias[2]), 2),
        "bias_depth_km": round(float(bias[3]), 2),
    }
