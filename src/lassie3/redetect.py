"""Repeat Lassie's peak search on a finished run, at any threshold.

One run at a low threshold then answers for every higher one. Filtering its
catalog by strength does not: Lassie searches a fixed time from the moment the
image function crosses the threshold, so a low threshold opens that window too
early on a strong event and reports its flank as further detections. This runs
the same `Trace.peaks` call on the saved image function instead.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
from pyrocko import guts, io, trace

from lassie import config as _lassie_config  # noqa: F401  registers the YAML types
from lassie import geo
from lassie3 import lassie_phasenet as _phasenet  # noqa: F401  registers PhaseNetIFC
from lassie3 import lassie_ssst as _ssst  # noqa: F401  registers the corrected shifter
from lassie3.compare import Event, _at_boundary
from lassie3.settings import RunSettings


class SavedRun:
    """The image function of a full-day run, ready to be searched again."""

    def __init__(self, settings: RunSettings):
        self.settings = settings
        run_dir = settings.run_dir("lassie")
        config = guts.load(filename=str(run_dir / f"{settings.run_name}.config.yaml"))
        self.grid = config.grid

        self.windows = []
        for path in sorted((run_dir / f"{settings.run_name}.turd").glob("ifm/*.mseed")):
            traces = {tr.location: tr for tr in io.load(str(path))}
            self.windows.append((traces[""], traces["i"]))
        if len(self.windows) < 3:
            raise RuntimeError(f"no usable image function for {settings.run_name}")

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
        self.maximum = float(values.max())

    def level(self, multiple: float) -> float:
        """`multiple` MADs above the median, the project's threshold rule."""
        return self.median + multiple * self.mad

    def detect(self, threshold: float) -> list[Event]:
        events = []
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
                    events.append(self._event(time, strength, int(nodes.ydata[sample])))
        return sorted(events, key=lambda event: event.time)

    def _event(self, time: float, strength: float, node: int) -> Event:
        lat, lon, north, east, depth = (float(v) for v in self.grid.index_to_location(node))
        point = geo.Point(lat=lat, lon=lon, x=north, y=east, z=depth)
        lat, lon = geo.point_coords(point, system="latlon")
        return Event(
            time=dt.datetime.fromtimestamp(time, dt.timezone.utc),
            strength=float(strength), lat=float(lat), lon=float(lon), depth=depth,
            boundary=_at_boundary(north, east, depth, self.settings),
        )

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
