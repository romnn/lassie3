"""`run-lassie` and the run directory it writes to."""

from dataclasses import replace

import pytest
from lassie.common import LassieError

from lassie3 import run_lassie
from lassie3.prepare import write_velocity_model
from lassie3.settings import RunSettings


@pytest.fixture
def settings(tmp_path):
    """Settings for a day whose waveforms are not staged, so a search ends at once."""
    settings = RunSettings(data_dir=tmp_path / "data", results_dir=tmp_path / "results")
    write_velocity_model(settings)
    settings.stations_file.write_text("")
    return settings


@pytest.fixture
def detections(settings):
    """The detections of an earlier run of the same day."""
    path = settings.run_dir("lassie") / f"{settings.run_name}.turd" / "detections.list"
    path.parent.mkdir(parents=True)
    path.write_text("previous run\n")
    return path


@pytest.mark.parametrize("threshold", ["auto", 100.0])
def test_existing_run_is_kept_without_force(settings, detections, threshold):
    settings = replace(settings, lassie_detector_threshold=threshold)

    with pytest.raises(LassieError, match="run directory already exists"):
        run_lassie.run(settings)

    assert detections.read_text() == "previous run\n"


def test_force_replaces_an_existing_run(settings, detections):
    with pytest.raises(LassieError, match="waveform data path does not exist"):
        run_lassie.run(settings, force=True)

    assert not detections.exists()
