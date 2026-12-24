"""Repeat Lassie's peak search on a finished run, at any threshold.

One run at a low threshold then answers for every higher one. Filtering its
catalog by strength does not: Lassie searches a fixed time from the moment the
image function crosses the threshold, so a low threshold opens that window too
early on a strong event and reports its flank as further detections. This runs
the same `Trace.peaks` call on the saved image function instead.

A run refined by `lassie3.refine` is searched on its refined image function.
Levels still count from the noise of the scan, so that a threshold means the
same with and without refinement.

Lassie takes the highest value within the search time after the threshold is
crossed, so an event hides a weaker one shortly before or after it. The rule
"strongest" takes the highest peak of the day first and drops others only
within half the search time on either side, then goes on with the next.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
from pyrocko import guts, io, model, trace, util

from lassie import config as _lassie_config  # noqa: F401  registers the YAML types
from lassie import geo
from lassie.core import Detection
from lassie3 import lassie_phasenet as _phasenet  # noqa: F401  registers PhaseNetIFC
from lassie3 import lassie_ssst as _ssst  # noqa: F401  registers the corrected shifter
from lassie3.compare import Event, _at_boundary
from lassie3.settings import RunSettings


class SavedRun:
    """The image function of a full-day run, ready to be searched again."""

    def __init__(self, settings: RunSettings):
        self.settings = settings
        run_dir = settings.run_dir("lassie")
        rundir = run_dir / f"{settings.run_name}.turd"
        config = guts.load(filename=str(run_dir / f"{settings.run_name}.config.yaml"))
        self.grid = config.grid
        self.windows = _load_windows(rundir / "ifm")

        # `lassie.core.search` pads each window by T = pad + D + (D + s) and
        # advances by 10 D + 3 T, with D the range of travel times and s the
        # smoothing time, so the advance gives D and with it the search time.
        ifcs = config.image_function_contributions
        pad = max(ifc.get_tpad() for ifc in ifcs)
        smooth = 1.0 / min(ifc.get_fsmooth() for ifc in ifcs)
        advance = self.windows[2][0].tmin - self.windows[1][0].tmin
        self.search_time = (advance - 3.0 * (pad + smooth)) / 16.0 + smooth

        values = np.concatenate([values.ydata for values, _ in self.windows])
        self.median = float(np.median(values))
        self.mad = float(np.median(np.abs(values - self.median)))

        self.rule = settings.lassie_peaks or "lassie"
        refinement = rundir / "refined" / "refinement.json"
        if refinement.exists():
            from lassie3.refine import fine_grid

            made = json.loads(refinement.read_text())
            self.grid = fine_grid(config.grid, made["spacing_m"])
            # Unless told otherwise, search a run the way it was made.
            self.rule = settings.lassie_peaks or made.get("peaks", "lassie")
            self.windows = _load_windows(refinement.parent)
        self.maximum = max(float(values.ydata.max()) for values, _ in self.windows)

    def level(self, multiple: float) -> float:
        """`multiple` MADs above the median, the project's threshold rule."""
        return self.median + multiple * self.mad

    def detect(self, threshold: float) -> list[Event]:
        return [self._event(*peak) for peak in self.peaks(threshold)]

    def peaks(self, threshold: float) -> list[tuple[float, float, int]]:
        """Time, strength and grid node of every detection at `threshold`."""
        if self.rule == "strongest":
            return self._strongest(threshold)
        peaks = []
        for number, (values, nodes) in enumerate(self.windows):
            deltat = values.deltat
            margin = int(round(self.search_time / deltat))
            # Lassie searches a little beyond the window and keeps what falls inside.
            before = self.windows[number - 1][0].ydata[-margin:] if number else values.ydata[:0]
            after = (
                self.windows[number + 1][0].ydata[:margin]
                if number + 1 < len(self.windows) else values.ydata[:0]
            )
            padded = trace.Trace(
                "", "SMAX", tmin=values.tmin - len(before) * deltat, deltat=deltat,
                ydata=np.concatenate([before, values.ydata, after]).astype(float),
            )
            for time, strength in zip(*padded.peaks(threshold, self.search_time)):
                sample = int(round((time - values.tmin) / deltat))
                if 0 <= sample < values.ydata.size:
                    peaks.append((time, strength, int(nodes.ydata[sample])))
        return sorted(peaks)

    def _strongest(self, threshold: float) -> list[tuple[float, float, int]]:
        """Peaks in order of strength, none within half the search time of a stronger one.

        Not pyrocko's `Trace.peaks2`, which is meant to do this but discards the
        maxima and returns points on their flanks.
        """
        values = np.concatenate([values.ydata for values, _ in self.windows])
        nodes = np.concatenate([nodes.ydata for _, nodes in self.windows])
        times = np.concatenate([
            values.tmin + np.arange(values.ydata.size) * values.deltat for values, _ in self.windows
        ])
        inner = values[1:-1]
        tops = 1 + np.flatnonzero((inner > threshold) & (inner >= values[:-2]) & (inner > values[2:]))
        reach = self.search_time / 2.0
        free = np.ones(values.size, dtype=bool)
        peaks = []
        for top in tops[np.argsort(-values[tops], kind="stable")]:
            if free[top]:
                start, stop = np.searchsorted(times, (times[top] - reach, times[top] + reach))
                free[start:stop] = False
                peaks.append((float(times[top]), float(values[top]), int(nodes[top])))
        return sorted(peaks)

    def _event(self, time: float, strength: float, node: int) -> Event:
        lat, lon, north, east, depth = (float(v) for v in self.grid.index_to_location(node))
        point = geo.Point(lat=lat, lon=lon, x=north, y=east, z=depth)
        lat, lon = geo.point_coords(point, system="latlon")
        return Event(
            time=dt.datetime.fromtimestamp(time, dt.timezone.utc),
            strength=float(strength), lat=float(lat), lon=float(lon), depth=depth,
            boundary=_at_boundary(north, east, depth, self.settings),
        )

    def write(self, threshold: float, rundir: Path) -> int:
        """Write the detections at `threshold` to the two files Lassie writes itself."""
        lines, events = [], []
        for number, (time, strength, node) in enumerate(self.peaks(threshold), start=1):
            stamp = util.time_to_str(time, format="%Y-%m-%d %H:%M:%S.6FRAC")
            lat, lon, x, y, z = (float(value) for value in self.grid.index_to_location(node))
            lines.append(f"{number:06d} {stamp} {strength:g} {lat:g} {lon:g} {x:g} {y:g} {z:g}\n")
            events.append(Detection(
                id=f"{number:06d}", time=float(time), ifm=float(strength),
                location=geo.Point(lat=lat, lon=lon, x=x, y=y, z=z),
            ).get_event())
        (rundir / "detections.list").write_text("".join(lines))
        model.dump_events(events, str(rundir / "events.list"))
        return len(lines)

    def threshold_for(self, count: int) -> float:
        """Lowest threshold that leaves at most `count` detections."""
        low, high = self.level(3), self.maximum + 1.0
        for _ in range(18):
            middle = (low + high) / 2.0
            if len(self.detect(middle)) > count:
                low = middle
            else:
                high = middle
        return high


def _load_windows(directory: Path) -> list:
    """Image function and node index of every time window, in order."""
    windows = []
    for path in sorted(directory.glob("*.mseed")):
        traces = {tr.location: tr for tr in io.load(str(path))}
        windows.append((traces[""], traces["i"]))
    if len(windows) < 3:
        raise RuntimeError(f"no usable image function in {directory}")
    return windows
