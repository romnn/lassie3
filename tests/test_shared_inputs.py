"""Both detectors read the same stations, and only comparable runs are compared."""

import datetime as dt
import json
from dataclasses import replace

import numpy as np
import pytest
from lassie import config as lassie_config
from pyrocko import io, trace
from pyrocko.io import stationxml
from pyrocko.model import Channel, Station

from lassie3 import run_lassie, run_qseek, ssst_compare
from lassie3.compare import run_stations
from lassie3.prepare import input_manifest, prepare
from lassie3.settings import RunSettings
from lassie3.ssst import derive

DAY = dt.date(2024, 3, 20)
NEXT_DAY = dt.date(2024, 3, 21)


@pytest.fixture
def settings(tmp_path):
    """An archive of two days, the second without station DDD."""
    settings = RunSettings(day=DAY, data_dir=tmp_path / "data", results_dir=tmp_path / "results")
    (settings.data_dir / "stationxml").mkdir(parents=True)
    channels = [Channel(name, azimuth=0.0, dip=0.0) for name in settings.channels]
    for index, code in enumerate(["AAA", "BBB", "DDD"]):
        station = Station("XX", code, "", lat=50.3 + index / 10, lon=12.3, elevation=500.0, channels=channels)
        inventory = stationxml.FDSNStationXML.from_pyrocko_stations([station], add_flat_responses_from="M/S")
        inventory.dump_xml(filename=str(settings.data_dir / "stationxml" / f"XX.{code}.xml"))
        for day in (DAY, NEXT_DAY):
            if (code, day) == ("DDD", NEXT_DAY):
                continue
            tmin = dt.datetime.combine(day, dt.time(), tzinfo=dt.timezone.utc).timestamp()
            path = settings.data_dir / "mseed" / "XX" / code / f"XX.{code}.{day}.mseed"
            path.parent.mkdir(parents=True, exist_ok=True)
            traces = [
                trace.Trace("XX", code, "", name, tmin=tmin, deltat=0.01, ydata=np.arange(500, dtype=np.int32))
                for name in settings.channels
            ]
            io.save(traces, str(path))
    return settings


def lassie_stations(settings):
    return sorted(receiver.codes[1] for receiver in run_lassie._receivers(settings))


def qseek_stations(settings):
    search = run_qseek.build_search(settings)
    search.stations.prepare(search.octree.location)
    return sorted(station.station for station in search.stations)


def test_preparing_another_day_keeps_the_stations_of_the_first(settings):
    prepare(settings)
    prepare(replace(settings, day=NEXT_DAY))

    assert lassie_stations(settings) == qseek_stations(settings) == ["AAA", "BBB", "DDD"]


def test_a_blacklisted_station_is_out_of_both_runs(settings):
    prepare(settings, blacklist=["XX.DDD"])

    assert lassie_stations(settings) == qseek_stations(settings) == ["AAA", "BBB"]


def test_staging_again_replaces_whole_files(settings, monkeypatch):
    prepare(settings)
    before = {path: path.read_bytes() for path in settings.stage_dir.iterdir()}

    # A detector that starts while the day is staged again finds every file of the day.
    seen = []
    save = io.save
    monkeypatch.setattr(io, "save", lambda *args: (seen.append(set(settings.stage_dir.iterdir())), save(*args)))
    prepare(settings)

    assert len(seen) == 3
    assert all(files == set(before) for files in seen)
    assert {path: path.read_bytes() for path in settings.stage_dir.iterdir()} == before


def test_a_qseek_run_is_kept_when_the_day_is_not_staged(settings):
    detections = settings.run_dir("qseek") / settings.run_name / "csv" / "detections.csv"
    detections.parent.mkdir(parents=True)
    detections.write_text("previous run")

    with pytest.raises(ValueError, match="stations-2024-03-20.yaml|does not point to a file"):
        run_qseek.run(settings, force=True)

    assert detections.exists()


def test_a_figure_shows_the_stations_of_its_run(settings):
    prepare(settings, blacklist=["XX.DDD"])
    rundir = settings.run_dir("lassie") / f"{settings.run_name}.turd"
    rundir.mkdir(parents=True)
    config = run_lassie.build_config(settings, threshold=1.0)
    config.set_basepath(str(settings.run_dir("lassie")))
    lassie_config.write_config(config, str(rundir / "config.yaml"))

    # Staging the day again changes what the next run reads, not what this one read.
    prepare(settings)

    assert [station.station for station in run_stations(settings)] == ["AAA", "BBB"]


def test_station_terms_are_measured_again(settings):
    prepare(settings)
    settings.terms_file.parent.mkdir(parents=True)
    settings.terms_file.write_text("{}")

    # Without training days the measurement fails, so it cannot have been skipped.
    with pytest.raises(RuntimeError, match="no reference events"):
        derive(settings, days=[DAY])


def write_manifests(settings, *, station_terms):
    for rundir in (f"lassie/{settings.run_name}.turd", f"qseek/{settings.run_name}"):
        path = settings.results_dir / rundir / "inputs.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(input_manifest(replace(settings, station_terms=station_terms))))


def test_only_runs_that_differ_in_their_terms_are_compared(settings):
    corrected = replace(settings, tag="ssst")
    settings.terms_file.parent.mkdir(parents=True)
    settings.terms_file.write_text("first")
    prepare(settings)
    write_manifests(settings, station_terms=False)

    # The day is staged again between the two pairs, as `task ssst` does.
    prepare(settings)
    write_manifests(corrected, station_terms=True)
    ssst_compare.check_inputs(settings)

    prepare(settings, blacklist=["XX.DDD"])
    write_manifests(corrected, station_terms=True)
    with pytest.raises(ValueError, match="XX.DDD.2024-03-20.mseed, .*stations-2024-03-20.yaml$"):
        ssst_compare.check_inputs(settings)


def test_corrected_runs_with_different_terms_are_not_compared(settings):
    corrected = replace(settings, tag="ssst")
    settings.terms_file.parent.mkdir(parents=True)
    settings.terms_file.write_text("first")
    prepare(settings)
    write_manifests(settings, station_terms=False)
    write_manifests(corrected, station_terms=True)

    settings.terms_file.write_text("second")
    lassie_manifest = settings.run_dir("lassie") / f"{corrected.run_name}.turd" / "inputs.json"
    lassie_manifest.write_text(json.dumps(input_manifest(replace(corrected, station_terms=True))))

    with pytest.raises(ValueError, match="the corrected runs the same ones"):
        ssst_compare.check_inputs(settings)
