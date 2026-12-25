"""Build the inputs both detectors consume: waveforms, stations, velocity model."""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from pathlib import Path

from pyrocko import io as pyrocko_io
from pyrocko import model as pyrocko_model
from pyrocko.io import stationxml

from lassie3.settings import WEST_BOHEMIA_ND, RunSettings

logger = logging.getLogger(__name__)


@contextmanager
def replacing(settings: RunSettings, path: Path) -> Iterator[Path]:
    """Gives a new file to write, which then takes the place of `path` in one step.

    A detector may be reading the staged files while another task stages the day
    again, and must see each of them whole.
    """
    # The new file is out of the directories that the detectors index.
    with tempfile.TemporaryDirectory(dir=settings.stations_file.parent) as directory:
        new = Path(directory) / path.name
        yield new
        new.replace(path)


def stage_waveforms(settings: RunSettings, blacklist: Collection[str] = ()) -> list[Path]:
    """Extract the selected day and channels into a flat per-day directory.

    This rewrites the data rather than symlinking it because both detectors
    derive global properties from every stream they can see, not just the ones
    they end up stacking. Lassie sets its image-function sample rate from the
    coarsest channel in the pile, so a 1 Hz LH? stream would drop detection
    timing to 1 s even though a trace selector excludes it from the stack.

    Staging also keeps each run off the full 2.2 GB, 14-day archive, which both
    tools would otherwise index in full.

    A station named in `blacklist` ("NET.STA") is not staged, which keeps it out
    of the station list and with that out of both runs.
    """
    stage = settings.stage_dir
    stage.mkdir(parents=True, exist_ok=True)
    settings.squirrel_dir.mkdir(parents=True, exist_ok=True)

    sources = sorted(settings.data_dir.glob(f"mseed/*/*/*.{settings.day_str}.mseed"))
    if not sources:
        raise FileNotFoundError(
            f"no miniSEED for {settings.day_str} under {settings.data_dir / 'mseed'}"
        )

    staged = []
    for src in sources:
        if src.name.removesuffix(f".{settings.day_str}.mseed") in blacklist:
            continue
        traces = [
            trace
            for trace in pyrocko_io.load(str(src))
            if trace.channel in settings.channels
        ]
        if not traces:
            logger.warning("%s has none of %s, skipping", src.name, settings.channels)
            continue
        out = stage / src.name
        with replacing(settings, out) as new:
            pyrocko_io.save(traces, str(new))
        staged.append(out)

    # A station or channel of an earlier selection must not mix with this one.
    for path in set(stage.glob("*.mseed")) - set(staged):
        path.unlink()

    logger.info("staged %d waveform files for %s", len(staged), settings.day_str)
    return staged


def staged_station_codes(settings: RunSettings) -> set[tuple[str, str]]:
    """Return (network, station) pairs that actually have data for the day.

    Derived from the staged filenames rather than from the StationXML: metadata
    is present for all 21 stations, but only the nine open ones (SX, CZ.NKC,
    GQ.LNDWU) have waveforms, and feeding the detectors phantom stations skews
    the stack normalisation and the azimuthal-coverage statistics.
    """
    codes = set()
    for path in sorted(settings.stage_dir.glob("*.mseed")):
        net, sta, _ = path.name.split(".", 2)
        codes.add((net, sta))
    return codes


def write_stations(settings: RunSettings) -> Path:
    """Convert the StationXML inventory to a Pyrocko stations file.

    Both detectors read this file, so the two runs see an identical network.
    """
    available = staged_station_codes(settings)

    # `get_pyrocko_stations` yields one entry per channel-epoch group, so a
    # station recording BH?, HH? and LH? appears three times. Keep only the
    # entry that still has channels after filtering, keyed by NET.STA.
    by_code: dict[tuple[str, str], pyrocko_model.Station] = {}
    for xml_file in sorted(settings.data_dir.glob("stationxml/*.xml")):
        inventory = stationxml.load_xml(filename=str(xml_file))
        for station in inventory.get_pyrocko_stations(timespan=(
            settings.tmin.timestamp(),
            settings.tmax.timestamp(),
        )):
            key = (station.network, station.station)
            if key not in available:
                continue
            channels = [
                channel
                for channel in station.get_channels()
                if channel.name in settings.channels
            ]
            if not channels or key in by_code:
                continue
            station.set_channels(channels)
            by_code[key] = station

    stations = [by_code[key] for key in sorted(by_code)]

    if not stations:
        raise RuntimeError("no stations left after filtering to staged waveform data")

    out = settings.stations_file
    out.parent.mkdir(parents=True, exist_ok=True)
    with replacing(settings, out) as new:
        pyrocko_model.dump_stations(stations, str(new))
    logger.info("wrote %d stations to %s", len(stations), out)
    return out


def write_velocity_model(settings: RunSettings) -> Path:
    """Materialise the shared 1D model unless the caller supplied their own."""
    out = settings.velocity_model_file
    if settings.velocity_model is not None:
        if not out.exists():
            raise FileNotFoundError(f"velocity model not found: {out}")
        return out

    out.parent.mkdir(parents=True, exist_ok=True)
    with replacing(settings, out) as new:
        new.write_text(WEST_BOHEMIA_ND)
    logger.info("wrote velocity model to %s", out)
    return out


def input_manifest(settings: RunSettings) -> dict:
    """Hashes and settings of everything a run reads, captured at run time.

    Written into each run directory by the runners, so that two runs can be
    shown to have consumed identical inputs from records made when they ran,
    not from hashing whatever is on disk later.
    """
    import datetime as dt
    import hashlib

    files = sorted(settings.stage_dir.glob("*.mseed")) + [settings.stations_file, settings.velocity_model_file]
    if settings.station_terms:
        files.append(settings.terms_file)

    def key(path: Path) -> str:
        try:
            return str(path.relative_to(settings.results_dir.parent))
        except ValueError:
            return str(path)

    return {
        "captured": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "day": settings.day_str,
        "window_hours": settings.hours,
        "channels": list(settings.channels),
        "bandpass_hz": list(settings.bandpass),
        "grid": {
            "lat": settings.grid.lat, "lon": settings.grid.lon,
            "east_bounds": list(settings.grid.east_bounds),
            "north_bounds": list(settings.grid.north_bounds),
            "depth_bounds": list(settings.grid.depth_bounds),
        },
        "station_terms": key(settings.terms_file) if settings.station_terms else None,
        "sha1": {key(path): hashlib.sha1(path.read_bytes()).hexdigest() for path in files},
    }


def input_differences(manifests: Collection[dict]) -> list[str]:
    """The settings and files in which runs differ, apart from their station terms."""
    inputs = [
        {name: value for name, value in {**manifest, **manifest["sha1"]}.items()
         if name not in ("captured", "sha1", "station_terms", manifest.get("station_terms"))}
        for manifest in manifests
    ]
    names = sorted(set().union(*inputs))
    return [name for name in names if any(run.get(name) != inputs[0].get(name) for run in inputs)]


def prepare(settings: RunSettings, blacklist: Collection[str] = ()) -> None:
    """Run every preparation step in dependency order."""
    stage_waveforms(settings, blacklist)
    write_stations(settings)
    write_velocity_model(settings)
