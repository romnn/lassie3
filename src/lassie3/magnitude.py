"""Magnitudes of a finished run, for `lassie3 magnitudes`.

A follow-up step: it reads the detections of a Lassie or Qseek run and does not
change the run. For every event and station

1. PhaseNet picks P and S near the arrivals predicted from the event's location.
   Only stations with a pick of sufficient probability are used, and the picks
   place the windows. PhaseNet itself says nothing about amplitudes.
2. The recordings are restituted to ground motion with the responses from the
   StationXML files, and turned into what the magnitude scale asks for: ground
   velocity, displacement, or the trace of a Wood-Anderson seismograph.
3. The largest amplitude from P to shortly after S is taken, and compared with
   the noise before P.

The event magnitude is the median over the stations. A scale is a small YAML
file; those in `lassie3/scales` can be selected by name, others by path.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import logging
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import yaml
from pyrocko import cake
from pyrocko import io as pyrocko_io
from pyrocko import model as pyrocko_model
from pyrocko import orthodrome as od
from pyrocko.io import stationxml
from scipy import fft

from lassie3.compare import Event, read_lassie, read_qseek
from lassie3.settings import RunSettings
from lassie3.ssst import MAD_TO_SIGMA, PHASE_DEFINITIONS, StationTerms, travel_time

logger = logging.getLogger(__name__)

SCALES_DIR = Path(__file__).parent / "scales"

#: Metres (or metres per second) in one unit of a scale.
UNITS = {"m": 1.0, "mm": 1e-3, "um": 1e-6, "nm": 1e-9, "m/s": 1.0, "mm/s": 1e-3, "um/s": 1e-6, "nm/s": 1e-9}
QUANTITIES = ("wood-anderson", "velocity", "displacement")
COMPONENTS = ("horizontal", "horizontal-max", "vertical", "total")


@dataclass(frozen=True)
class Scale:
    """ML = log10(A) + log_distance log10(R) + per_km R + constant + factor exp(-decay R) + station."""

    name: str
    quantity: str
    unit: str
    #: "horizontal" takes both horizontals and averages their magnitudes, "horizontal-max" the larger one,
    #: "vertical" the vertical, "total" the length of the ground motion vector.
    component: str
    log_distance: float
    constant: float
    per_km: float = 0.0
    near_field: dict = field(default_factory=lambda: {"factor": 0.0, "decay_per_km": 0.0})
    distance: str = "hypocentral"
    range_km: tuple[float, float] = (0.0, 1000.0)
    wood_anderson: dict = field(default_factory=lambda: {"period": 0.8, "damping": 0.7, "gain": 2080})
    #: "NET.STA" -> value added to the magnitude of that station.
    station_corrections: dict[str, float] = field(default_factory=dict)
    reference: str = ""
    source: str = ""

    def __post_init__(self):
        for key, allowed in (("quantity", QUANTITIES), ("component", COMPONENTS), ("unit", tuple(UNITS)),
                             ("distance", ("hypocentral", "epicentral"))):
            if getattr(self, key) not in allowed:
                raise SystemExit(f"scale {self.name}: {key} is {getattr(self, key)!r}, allowed: {', '.join(allowed)}")
        if self.unit.endswith("/s") != (self.quantity == "velocity"):
            raise SystemExit(f"scale {self.name}: unit {self.unit} does not fit the quantity {self.quantity}")
        for key, wanted in (("wood_anderson", {"period", "damping", "gain"}), ("near_field", {"factor", "decay_per_km"})):
            if set(getattr(self, key)) != wanted:
                raise SystemExit(f"scale {self.name}: {key} needs the entries {', '.join(sorted(wanted))}")
        numbers = [self.log_distance, self.constant, self.per_km, *self.range_km, *self.wood_anderson.values(),
                   *self.near_field.values(), *self.station_corrections.values()]
        if len(self.range_km) != 2 or not all(isinstance(value, (int, float)) for value in numbers):
            raise SystemExit(f"scale {self.name}: a number is missing or written as text")

    def magnitude(self, amplitude: float, epicentral_km: float, depth_km: float, station: str = "") -> float | None:
        """Station magnitude from an amplitude in metres (per second); None outside the distance range."""
        distance = float(np.hypot(epicentral_km, depth_km)) if self.distance == "hypocentral" else epicentral_km
        if not self.range_km[0] <= distance <= self.range_km[1] or amplitude <= 0 or distance <= 0:
            return None
        return float(
            np.log10(amplitude / UNITS[self.unit]) + self.log_distance * np.log10(distance) + self.per_km * distance
            + self.constant + self.near_field["factor"] * np.exp(-self.near_field["decay_per_km"] * distance)
            + self.station_corrections.get(station, 0.0)
        )


def scale_names() -> list[str]:
    return sorted(path.stem for path in SCALES_DIR.glob("*.yaml"))


def load_scales(chosen: list[str]) -> list[Scale]:
    """Scales by name or from YAML files; a file may hold one scale or a list of them."""
    known = {f.name for f in fields(Scale)}
    scales = []
    for item in chosen:
        path = SCALES_DIR / f"{item}.yaml" if item in scale_names() else Path(item)
        if not path.is_file():
            raise SystemExit(f"no scale {item!r}: neither a file nor one of {', '.join(scale_names())}")
        content = yaml.safe_load(path.read_text())
        for entry in content if isinstance(content, list) else [content]:
            if not isinstance(entry, dict):
                raise SystemExit(f"{path}: not a magnitude scale")
            missing = [f for f in ("name", "quantity", "unit", "component", "log_distance", "constant") if f not in entry]
            if missing or set(entry) - known:
                raise SystemExit(f"{path}: " + "; ".join(filter(None, (
                    f"missing: {', '.join(missing)}" if missing else "",
                    f"unknown: {', '.join(sorted(set(entry) - known))}" if set(entry) - known else ""))))
            if "range_km" in entry:
                entry["range_km"] = tuple(entry["range_km"])
            scales.append(Scale(**entry))
    names = [scale.name for scale in scales]
    if len(set(names)) < len(names):
        raise SystemExit(f"two scales have the same name: {', '.join(names)}")
    return scales


@dataclass(frozen=True)
class MagnitudeSettings:
    #: A station needs a P or an S pick of at least this PhaseNet probability.
    min_probability: float = 0.3
    #: Peak amplitude over the peak of the noise before P.
    min_snr: float = 2.0
    #: Fewer stations give no event magnitude.
    min_stations: int = 3
    #: Corner in Hz. Without it, low-frequency noise hides small events on Wood-Anderson traces.
    #: 2 Hz lowers magnitudes up to 1.6 by about 0.03; events above about 3 need a lower corner.
    highpass: float = 2.0
    #: Seconds of the signal window after S, and of the noise window before P.
    after_s: float = 3.0
    noise: float = 5.0
    #: Half-widths in seconds around the predicted P and S in which a pick is searched.
    search_window: tuple[float, float] = (1.0, 1.5)
    bandpass: tuple[float, float] = (2.0, 30.0)


#: Seconds before P and in total that are cut out per event; the edges are tapered.
LEAD, LENGTH, TAPER = 20.0, 60.0, 5.0
#: Seconds kept clear before an arrival when a window ends or begins there.
GUARD = 0.3
#: Seconds without any change that are taken for a gap.
MAX_CONSTANT = 0.5


@dataclass
class Reading:
    """One event at one station."""

    event: int
    station: str
    epicentral_km: float
    depth_km: float
    #: Arrival times: picked where the probability suffices, otherwise predicted.
    p: float
    s: float
    p_probability: float
    s_probability: float
    status: str = "ok"
    #: scale name -> (amplitude in m or m/s, signal-to-noise ratio, station magnitude)
    values: dict = field(default_factory=dict)


def read_events(settings: RunSettings, detector: str, min_strength: float | None = None) -> list[Event]:
    events = read_lassie(settings) if detector == "lassie" else [
        event for event in read_qseek(settings) if event.is_well_constrained()
    ]
    if min_strength is not None:
        events = [event for event in events if event.strength >= min_strength]
    if not events:
        raise SystemExit(f"no {detector} detections for {settings.run_name} in {settings.results_dir}; "
                         "--day, --tag and --results-dir have to be those of the run")
    _check_terms(settings, detector)
    return events


def _check_terms(settings: RunSettings, detector: str) -> None:
    """Warn when the arrivals would be predicted without the station terms the run was located with."""
    name = f"{settings.run_name}.turd" if detector == "lassie" else settings.run_name
    manifest = settings.run_dir(detector) / name / "inputs.json"
    if settings.station_terms is None and manifest.exists():
        used = json.loads(manifest.read_text()).get("station_terms")
        if used:
            logger.warning("this run was made with station terms; add --station-terms %s", used)


def predict(settings: RunSettings, events: list[Event], stations) -> list[Reading]:
    """Arrival times from the run's own velocity model and station terms."""
    earthmodel = cake.load_model(str(settings.velocity_model_file), format="nd")
    terms = StationTerms.load(settings.station_terms) if settings.station_terms else None
    lat, lon, depth = (np.array([getattr(event, key) for event in events]) for key in ("lat", "lon", "depth"))
    readings = []
    for station in stations:
        key = f"{station.network}.{station.station}"
        delays = {phase: terms.evaluate(lat, lon, depth, key, phase) if terms else np.zeros(len(events))
                  for phase in PHASE_DEFINITIONS}
        distances = od.distance_accurate50m_numpy(lat, lon, np.full(len(events), station.lat), np.full(len(events), station.lon))
        times: dict = {}
        for i, event in enumerate(events):
            # Many events share a location to within metres; travel times are kept per 50 m.
            node = (round(distances[i] / 50), round(event.depth / 50))
            if node not in times:
                times[node] = [travel_time(earthmodel, phase, distances[i], event.depth, station.depth - station.elevation)
                               for phase in ("P", "S")]
            if None in times[node]:
                continue
            p, s = (event.time.timestamp() + t + float(delays[phase][i]) for t, phase in zip(times[node], "PS"))
            readings.append(Reading(i, key, distances[i] / 1e3, (event.depth + station.elevation - station.depth) / 1e3, p, s, 0.0, 0.0))
    return readings


def pick(readings: list[Reading], traces: list, knobs: MagnitudeSettings) -> None:
    """Move the arrivals of one station's readings onto PhaseNet's picks, where there are any."""
    import obspy
    from pyrocko.obspy_compat.base import to_obspy_trace

    from lassie3.lassie_phasenet import _bandpass, _model

    # PhaseNet sees 30 s at a time and is blind at the ends, so the pieces reach well beyond the arrivals.
    spans: list[list[float]] = []
    for reading in sorted(readings, key=lambda r: r.p):
        start, stop = reading.p - 20.0, reading.s + 20.0
        if spans and start <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], stop)
        else:
            spans.append([start, stop])
    stream = obspy.Stream()
    for trace in traces:
        filtered = _bandpass(trace, knobs.bandpass)
        for start, stop in spans:
            try:
                piece = filtered.chop(start, stop, inplace=False)
            except Exception:
                continue
            if piece.tmax - piece.tmin > 31.0:
                stream += to_obspy_trace(piece)
    if not stream:
        return
    curves = {"P": [], "S": []}
    for out in _model("original").annotate(stream, overlap=1500, batch_size=128):
        if out.stats.channel[-1] in curves:
            curves[out.stats.channel[-1]].append((out.stats.starttime.timestamp, out.stats.delta, np.nan_to_num(out.data)))
    for reading in readings:
        for phase, half in zip("PS", knobs.search_window):
            centre = getattr(reading, phase.lower())
            for start, deltat, values in curves[phase]:
                first = max(0, int(np.ceil((centre - half - start) / deltat)))
                last = int(np.floor((centre + half - start) / deltat)) + 1
                if last <= first or first >= values.size:
                    continue
                index = first + int(np.argmax(values[first:last]))
                if values[index] > getattr(reading, f"{phase.lower()}_probability"):
                    setattr(reading, f"{phase.lower()}_probability", float(values[index]))
                    if values[index] >= knobs.min_probability:
                        setattr(reading, phase.lower(), start + index * deltat)


def ground_motion(quantity: str, wood_anderson: dict, highpass: float, response, deltat: float, count: int) -> np.ndarray:
    """Factor per frequency that turns counts into the quantity, in metres or metres per second."""
    frequencies = fft.rfftfreq(count, deltat)
    omega = 2j * np.pi * frequencies
    # Below a quarter of the corner nothing is left to restitute; at the upper end the anti-alias filter is not undone.
    nyquist = 0.5 / deltat
    keep = np.clip((frequencies - highpass / 4) / (highpass / 4), 0, 1) * np.clip((0.95 * nyquist - frequencies) / (0.15 * nyquist), 0, 1)
    keep = 0.5 - 0.5 * np.cos(np.pi * keep)
    use = keep > 0
    factor = np.zeros(frequencies.size, dtype=complex)
    s = omega[use]
    corner = 2 * np.pi * highpass
    # 4th-order Butterworth high-pass
    filtered = (s / corner) ** 4 / (((s / corner) ** 2 + 0.7653669 * s / corner + 1) * ((s / corner) ** 2 + 1.8477591 * s / corner + 1))
    factor[use] = keep[use] * filtered / response.evaluate(frequencies[use])  # velocity
    if quantity != "velocity":
        factor[use] /= s
    if quantity == "wood-anderson":
        own = 2 * np.pi / wood_anderson["period"]
        factor[use] *= wood_anderson["gain"] * s**2 / (s**2 + 2 * wood_anderson["damping"] * own * s + own**2)
    return factor


def _longest_constant(data: np.ndarray) -> int:
    """Samples of the longest stretch without any change; gaps come as zeros or as repeated values."""
    changes = np.flatnonzero(np.concatenate(([True], np.diff(data) != 0, [True])))
    return int(np.diff(changes).max())


def measure(readings: list[Reading], traces: list, response_of, scales: list[Scale], knobs: MagnitudeSettings,
            channels: tuple[str, ...]) -> None:
    """Amplitudes and station magnitudes of one station's readings."""
    motions = {(s.quantity, tuple(sorted(s.wood_anderson.items())) if s.quantity == "wood-anderson" else ()) for s in scales}
    by_channel = {channel: [t for t in traces if t.channel == channel] for channel in channels}
    for reading in readings:
        start = reading.p - LEAD
        segments = {}
        for channel, candidates in by_channel.items():
            for trace in candidates:
                if trace.tmin <= start and trace.tmax >= start + LENGTH:
                    first = int(round((start - trace.tmin) / trace.deltat))
                    data = trace.ydata[first:first + int(LENGTH / trace.deltat)].astype(float)
                    if _longest_constant(data) * trace.deltat <= MAX_CONSTANT:
                        segments[channel] = (trace.tmin + first * trace.deltat, trace.deltat, data, trace.nslc_id)
                    break
        if len(segments) < len(channels):
            reading.status = "no data"
            continue
        for motion, constants in motions:
            restituted = {}
            for channel, (tmin, deltat, data, nslc) in segments.items():
                factor = response_of(motion, constants, nslc, deltat, data.size)
                if factor is None:
                    break
                edge = int(TAPER / deltat)
                window = np.ones(data.size)
                window[:edge] = 0.5 - 0.5 * np.cos(np.pi * np.arange(edge) / edge)
                window[-edge:] = window[:edge][::-1]
                restituted[channel[-1]] = fft.irfft(fft.rfft((data - data.mean()) * window) * factor, data.size)
            if len(restituted) < len(channels):
                reading.status = "no response"
                break
            count = min(v.size for v in restituted.values())
            times = tmin + np.arange(count) * deltat
            signal = (times >= reading.p - GUARD) & (times <= reading.s + knobs.after_s)
            noise = (times >= reading.p - 2 * GUARD - knobs.noise) & (times < reading.p - 2 * GUARD)
            for scale in scales:
                if scale.quantity != motion or (motion == "wood-anderson" and tuple(sorted(scale.wood_anderson.items())) != constants):
                    continue
                horizontals = [v[:count] for k, v in restituted.items() if k != "Z"]
                rows = {
                    "vertical": [restituted["Z"][:count]],
                    "total": [np.sqrt(sum(v[:count] ** 2 for v in restituted.values()))],
                }.get(scale.component, horizontals)
                peaks = [(float(np.abs(row[signal]).max()), float(np.abs(row[noise]).max())) for row in rows]
                if scale.component == "horizontal-max":
                    peaks = [max(peaks)]
                # The mean of the magnitudes of both horizontals is the magnitude of their geometric mean.
                amplitude, background = (float(np.exp(np.mean(np.log(np.maximum(v, 1e-30))))) for v in zip(*peaks))
                reading.values[scale.name] = (
                    amplitude, amplitude / background,
                    scale.magnitude(amplitude, reading.epicentral_km, reading.depth_km, reading.station),
                )


def mark_overlaps(readings: list[Reading], events: list[Event], knobs: MagnitudeSettings) -> None:
    """A window reached by the P or S wave of a stronger event could give that event's amplitude.

    Waves that arrived earlier are in the noise window as well, so the signal-to-noise ratio deals with them.
    """
    by_station: dict[str, list[Reading]] = {}
    for reading in readings:
        by_station.setdefault(reading.station, []).append(reading)
    for group in by_station.values():
        for reading in group:
            for other in group:
                if (other is not reading and events[other.event].strength > events[reading.event].strength
                        and other.p <= reading.s + knobs.after_s and other.s >= reading.p - GUARD):
                    reading.status = "overlap"
                    break


@contextmanager
def _collected(source: logging.Logger):
    """Collect a logger's warnings instead of printing one for every channel."""
    messages: list[str] = []
    handler = logging.Handler(logging.WARNING)
    handler.emit = lambda record: messages.append(record.getMessage())
    propagate, source.propagate = source.propagate, False
    source.addHandler(handler)
    try:
        yield messages
    finally:
        source.removeHandler(handler)
        source.propagate = propagate


def response_reader(settings: RunSettings, highpass: float):
    """Restitution factors, computed once per channel, quantity and length."""
    inventories = {path.stem: path for path in settings.data_dir.glob("stationxml/*.xml")}
    loaded: dict = {}
    factors: dict = {}
    doubtful: set[str] = set()

    def factor(motion: str, constants: tuple, nslc: tuple, deltat: float, count: int):
        key = (motion, constants, nslc, round(deltat, 6), count)
        if key not in factors:
            station = ".".join(nslc[:2])
            factors[key] = None
            try:
                if station not in loaded:
                    loaded[station] = stationxml.load_xml(filename=str(inventories[station]))
                with _collected(stationxml.logger) as messages:
                    response = loaded[station].get_pyrocko_response(
                        nslc, timespan=(settings.tmin.timestamp(), settings.tmax.timestamp()), fake_input_units="M/S")
                if messages and station not in doubtful:
                    doubtful.add(station)
                    logger.warning("the response of %s contradicts itself, check its magnitudes: %s", station,
                                   " ".join(messages[-1].split()))
                factors[key] = ground_motion(motion, dict(constants), highpass, response, deltat, count)
            except (KeyError, stationxml.NoResponseInformation, stationxml.MultipleResponseInformation) as error:
                logger.warning("no usable response for %s: %s", ".".join(nslc), type(error).__name__)
        return factors[key]

    return factor


def network_magnitude(values: list[float], min_stations: int) -> tuple[float | None, float | None]:
    """Median over the stations and its standard error from the median absolute deviation."""
    if len(values) < min_stations:
        return None, None
    median = float(np.median(values))
    return median, float(MAD_TO_SIGMA * np.median(np.abs(np.array(values) - median)) / np.sqrt(len(values)))


@dataclass
class Result:
    events: list[Event]
    readings: list[Reading]
    scales: list[Scale]
    knobs: MagnitudeSettings
    #: scale name -> per event (magnitude, error, number of stations)
    magnitudes: dict[str, list[tuple[float | None, float | None, int]]]

    def used(self, reading: Reading, scale: str) -> bool:
        return (reading.status == "ok" and max(reading.p_probability, reading.s_probability) >= self.knobs.min_probability
                and scale in reading.values and reading.values[scale][1] >= self.knobs.min_snr
                and reading.values[scale][2] is not None)

    def residuals(self, scale: str) -> dict[str, np.ndarray]:
        """Station minus event magnitude, for events with a magnitude."""
        out: dict[str, list] = {}
        for reading in self.readings:
            event = self.magnitudes[scale][reading.event][0]
            if event is not None and self.used(reading, scale):
                out.setdefault(reading.station, []).append(reading.values[scale][2] - event)
        return {station: np.array(values) for station, values in sorted(out.items())}


def calculate(settings: RunSettings, events: list[Event], scales: list[Scale],
              knobs: MagnitudeSettings = MagnitudeSettings()) -> Result:
    for path in (settings.stations_file, settings.velocity_model_file, settings.stage_dir):
        if not path.exists():
            raise SystemExit(f"{path} is missing; run `prepare` for this day first")
    stations = pyrocko_model.load_stations(str(settings.stations_file))
    readings = predict(settings, events, stations)
    factor = response_reader(settings, knobs.highpass)
    for station in stations:
        key = f"{station.network}.{station.station}"
        own = [reading for reading in readings if reading.station == key]
        path = settings.stage_dir / f"{key}.{settings.day_str}.mseed"
        if not path.exists():
            for reading in own:
                reading.status = "no data"
            continue
        traces = [trace for trace in pyrocko_io.load(str(path)) if trace.channel in settings.channels]
        pick(own, traces, knobs)
        measure(own, traces, factor, scales, knobs, settings.channels)
        logger.info("%s: %d of %d events with a pick", key,
                    sum(max(r.p_probability, r.s_probability) >= knobs.min_probability for r in own), len(own))
    mark_overlaps(readings, events, knobs)

    result = Result(events, readings, scales, knobs, {})
    for scale in scales:
        values: list[list[float]] = [[] for _ in events]
        for reading in readings:
            if result.used(reading, scale.name):
                values[reading.event].append(reading.values[scale.name][2])
        result.magnitudes[scale.name] = [(*network_magnitude(v, knobs.min_stations), len(v)) for v in values]
    return result


def output_dir(settings: RunSettings, detector: str) -> Path:
    return settings.results_dir / "magnitudes" / f"{settings.run_name}-{detector}"


def write(result: Result, directory: Path) -> Path:
    """`events.csv`, `stations.csv` and the scales and settings used."""
    directory.mkdir(parents=True, exist_ok=True)
    number = lambda value, digits: "" if value is None else f"{value:.{digits}f}"  # noqa: E731
    with (directory / "events.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["event", "time", "latitude", "longitude", "depth_km", "strength"]
                        + [f"{kind}_{s.name}" for s in result.scales for kind in ("ML", "error", "stations")])
        for i, event in enumerate(result.events):
            row = [i, event.time.isoformat(), f"{event.lat:.5f}", f"{event.lon:.5f}", f"{event.depth / 1e3:.3f}", f"{event.strength:.3f}"]
            for scale in result.scales:
                magnitude, error, count = result.magnitudes[scale.name][i]
                row += [number(magnitude, 2), number(error, 2), count]
            writer.writerow(row)
    iso = lambda time: dt.datetime.fromtimestamp(time, dt.timezone.utc).isoformat(timespec="milliseconds")  # noqa: E731
    with (directory / "stations.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["event", "station", "epicentral_km", "p_time", "p_probability", "s_time", "s_probability", "status"]
                        + [f"{kind}_{s.name}" for s in result.scales for kind in ("amplitude", "snr", "ML", "used")])
        for r in sorted(result.readings, key=lambda r: (r.event, r.epicentral_km)):
            row = [r.event, r.station, f"{r.epicentral_km:.2f}", iso(r.p), f"{r.p_probability:.2f}", iso(r.s), f"{r.s_probability:.2f}", r.status]
            for scale in result.scales:
                amplitude, snr, magnitude = r.values.get(scale.name, (None, None, None))
                row += ["" if amplitude is None else f"{amplitude / UNITS[scale.unit]:.4g}", number(snr, 1), number(magnitude, 2),
                        int(result.used(r, scale.name))]
            writer.writerow(row)
    (directory / "scales.yaml").write_text(yaml.safe_dump(
        {"settings": {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(result.knobs).items()},
         "scales": [{k: list(v) if isinstance(v, tuple) else v for k, v in asdict(s).items()} for s in result.scales]},
        sort_keys=False, allow_unicode=True))
    return directory


def match(events: list[Event], reference: list[dict], tolerance: float = 2.0) -> list[tuple[int, int]]:
    """Pairs of event and reference index within `tolerance` seconds; the largest reference events choose first."""
    times = np.array([event.time.timestamp() for event in events])
    free = np.ones(len(events), dtype=bool)
    pairs = []
    known = [i for i, entry in enumerate(reference) if entry["magnitude"] is not None]
    for i in sorted(known, key=lambda i: -reference[i]["magnitude"]):
        offsets = np.where(free, np.abs(times - reference[i]["time"].timestamp()), np.inf)
        nearest = int(np.argmin(offsets))
        if offsets[nearest] <= tolerance:
            free[nearest] = False
            pairs.append((nearest, i))
    return pairs


def compare(result: Result, reference: list[dict], scale: str) -> np.ndarray:
    """Rows of (catalog magnitude, own magnitude) for matched events that have both."""
    own = result.magnitudes[scale]
    return np.array([(reference[j]["magnitude"], own[i][0]) for i, j in match(result.events, reference)
                     if own[i][0] is not None]).reshape(-1, 2)


def render(result: Result, catalogs: dict[str, list[dict]]) -> str:
    """Tables for the terminal."""
    total = len(result.events)
    lines = [f"{total} events", "", "| scale | events with magnitude | smallest | median | largest | scatter between stations |",
             "|---|---:|---:|---:|---:|---:|"]
    for scale in result.scales:
        rows = [row for row in result.magnitudes[scale.name] if row[0] is not None]
        if not rows:
            lines.append(f"| {scale.name} | 0 | | | | |")
            continue
        values = np.array([row[0] for row in rows])
        residuals = np.concatenate(list(result.residuals(scale.name).values()))
        lines.append(f"| {scale.name} | {len(rows)} | {values.min():.1f} | {np.median(values):.1f} | {values.max():.1f} "
                     f"| {MAD_TO_SIGMA * np.median(np.abs(residuals)):.2f} |")
    compared = []
    for name, reference in catalogs.items():
        for scale in result.scales:
            pairs = compare(result, reference, scale.name)
            if len(pairs) >= 5:
                difference = pairs[:, 1] - pairs[:, 0]
                spread = MAD_TO_SIGMA * np.median(np.abs(difference - np.median(difference)))
                compared.append(f"| {name} | {scale.name} | {len(pairs)} | {np.median(difference):+.2f} | {spread:.2f} |")
    if compared:
        lines += ["", "| catalog | scale | common events | own minus catalog (median) | scatter |", "|---|---|---:|---:|---:|", *compared]
    lines += ["", "Station minus event magnitude (median; number of readings):", "",
              "| station | " + " | ".join(scale.name for scale in result.scales) + " |", "|---" * (len(result.scales) + 1) + "|"]
    residuals = {scale.name: result.residuals(scale.name) for scale in result.scales}
    for station in sorted({reading.station for reading in result.readings}):
        cells = [f"{np.median(r[station]):+.2f} ({len(r[station])})" if station in r else "" for r in residuals.values()]
        lines.append(f"| {station} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run(settings: RunSettings, detector: str, scales: list[Scale], knobs: MagnitudeSettings,
        catalogs: dict[str, list[dict]], min_strength: float | None = None) -> tuple[Path, str]:
    result = calculate(settings, read_events(settings, detector, min_strength), scales, knobs)
    directory = write(result, output_dir(settings, detector))
    text = render(result, catalogs)
    (directory / "summary.md").write_text(text + "\n")
    from lassie3.magnitude_plot import plot

    plot(result, catalogs, f"{detector.capitalize()} run {settings.run_name}", directory / "magnitudes.png")
    return directory, text
