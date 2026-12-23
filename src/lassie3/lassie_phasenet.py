"""PhaseNet probabilities as a Lassie image function contribution.

Lassie accepts any `IFC` subclass, so this swaps only the characteristic
function: grid, travel times, stacking and peak detection are stock Lassie.
The network is driven the way Qseek drives it (same weights, same zero-phase
4th-order band-pass, same window overlap), so a difference between this and
Qseek comes from the search, and a difference between this and stock Lassie
comes from the characteristic function.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from functools import lru_cache

import numpy as np
from pyrocko import trace as pyrocko_trace
from pyrocko.guts import Float, Int, String, StringChoice
from scipy import signal

from lassie import ifc as lassie_ifc

logger = logging.getLogger(__name__)

guts_prefix = "lassie3"

#: Zero runs longer than this at a trace's ends are Lassie's gap filling, not data.
MAX_EDGE_ZEROS = 10

#: The P and S contributions ask for the same window one after the other; the
#: last annotation is kept so the network runs once per window.
_last_annotation: tuple | None = None


class PhaseNetIFC(lassie_ifc.IFC):
    """Stack PhaseNet's probability for one phase, without further smoothing."""

    phase = StringChoice.T(choices=["P", "S"], help="which PhaseNet output to stack")
    pretrained = String.T(default="original", help="SeisBench weights")
    overlap = Int.T(default=1500, help="overlap of PhaseNet's windows in samples (Qseek's default)")

    # Both only shape Lassie's time windows and its peak search. The defaults
    # are the values the stock characteristic functions of this project give,
    # so every run is cut into the same windows.
    tpad = Float.T(default=20.0, help="padding of each time window in seconds")
    fsmooth = Float.T(default=0.5, help="lowest smoothing frequency reported to the peak search")

    def get_tpad(self):
        return self.tpad

    def get_fsmooth(self):
        return self.fsmooth

    def deltat_cf_is_available(self, deltat_cf):
        # The limit of the stock onset function, i.e. 50 Hz for 100 Hz data.
        return deltat_cf < 0.025

    def preprocess(self, trs, wmin, wmax, tpad_new, deltat_cf):
        if self.trace_selector:
            trs = self.trace_selector(trs)
        if not trs:
            return []

        annotation = _annotate(trs, self.pretrained, (self.fmin, self.fmax), self.overlap)

        # Sampled on multiples of deltat_cf, the raster Lassie stacks on, so
        # its rounding of trace offsets costs nothing.
        first = int(np.floor((wmin - tpad_new) / deltat_cf))
        last = int(np.ceil((wmax + tpad_new) / deltat_cf))
        times = np.arange(first, last + 1) * deltat_cf

        dataset = []
        for nsl in sorted(annotation):
            values = np.zeros(times.size)
            for tmin, deltat, probability in annotation[nsl][self.phase]:
                segment = np.interp(
                    times - tmin, np.arange(probability.size) * deltat, probability, left=0.0, right=0.0
                )
                np.maximum(values, segment, out=values)
            dataset.append((
                nsl,
                pyrocko_trace.Trace(
                    *nsl, f"CF_{self.name}", tmin=times[0], deltat=deltat_cf, ydata=values
                ),
            ))
        return dataset


@lru_cache(maxsize=1)
def _model(pretrained: str):
    import seisbench.models as sbm

    model = sbm.PhaseNet.from_pretrained(pretrained)
    model.eval()
    return model


def _annotate(trs, pretrained: str, band: tuple[float, float], overlap: int) -> dict:
    """P and S probability segments `(tmin, deltat, values)` per station."""
    global _last_annotation

    key = (pretrained, band, overlap, tuple((tr.nslc_id, tr.tmin, tr.tmax) for tr in trs))
    if _last_annotation is not None and _last_annotation[0] == key:
        return _last_annotation[1]

    import obspy
    from pyrocko.obspy_compat.base import to_obspy_trace

    by_station = defaultdict(list)
    for tr in trs:
        by_station[tr.nslc_id[:3]].append(tr)

    stream = obspy.Stream()
    for station_traces in by_station.values():
        for tr in _without_filled_edges(station_traces):
            stream += to_obspy_trace(_bandpass(tr, band))

    result = {nsl: {"P": [], "S": []} for nsl in by_station}
    if len(stream):
        for out in _model(pretrained).annotate(stream, overlap=overlap, batch_size=128):
            phase = out.stats.channel[-1]
            nsl = (out.stats.network, out.stats.station, out.stats.location)
            if phase in "PS":
                result[nsl][phase].append(
                    (out.stats.starttime.timestamp, out.stats.delta, np.nan_to_num(np.asarray(out.data, dtype=float)))
                )

    _last_annotation = (key, result)
    return result


def _without_filled_edges(traces) -> list:
    """Cut a station's traces to where all of them hold data.

    Lassie fills missing data with zeros. The step from zero to a broadband
    sensor's offset looks like an onset to PhaseNet, so it never gets to see it.
    """
    tmin, tmax = -np.inf, np.inf
    for tr in traces:
        filled = np.flatnonzero(tr.ydata)
        if filled.size == 0:
            return []
        if filled[0] > MAX_EDGE_ZEROS:
            tmin = max(tmin, tr.tmin + filled[0] * tr.deltat)
        if tr.ydata.size - 1 - filled[-1] > MAX_EDGE_ZEROS:
            tmax = min(tmax, tr.tmin + filled[-1] * tr.deltat)
    if tmin == -np.inf and tmax == np.inf:
        return list(traces)

    cut = []
    for tr in traces:
        try:
            cut.append(tr.chop(max(tmin, tr.tmin), min(tmax, tr.tmax), inplace=False, include_last=True))
        except pyrocko_trace.NoData:
            return []
    return cut


def _bandpass(tr, band: tuple[float, float]):
    """Qseek's pre-processing: demean, then a zero-phase 4th-order Butterworth band-pass."""
    sos = signal.butter(4, band, btype="bandpass", fs=1.0 / tr.deltat, output="sos")
    data = tr.ydata.astype(float)
    out = tr.copy(data=False)
    out.set_ydata(signal.sosfiltfilt(sos, data - data.mean()))
    return out
