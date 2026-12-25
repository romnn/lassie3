"""Scoring detections against the reference catalog."""

import dataclasses
import datetime as dt
import io

import matplotlib.pyplot as plt
import pytest

from lassie3 import plot, reference, review
from lassie3.compare import Event
from lassie3.reference import accuracy, catalog_path, load, match, recall
from lassie3.settings import RunSettings

# Event number, hour, latitude and depth in kilometres.
CATALOG_ROW = "{}|2024-03-20T0{}:00:00.000|{}|12.48|{}|WBNET|WBNET|WBNET|1|Ml|0.5|WBNET|Germany|earthquake\n"

START = dt.datetime(2024, 3, 20, tzinfo=dt.timezone.utc)


def reference_event(seconds, lat=50.37, lon=12.48, depth=9_800.0):
    return {"time": START + dt.timedelta(seconds=seconds), "author": "WBNET",
            "lat": lat, "lon": lon, "depth": depth, "magnitude": 0.5}


def detection(seconds):
    return Event(time=START + dt.timedelta(seconds=seconds), lat=50.37, lon=12.48, depth=9_800.0,
                 strength=1.0, n_picks=12, azimuthal_coverage=90.0)


def test_a_detection_recovers_one_event():
    pairs = match([detection(101)], [reference_event(100), reference_event(104)])

    assert recall(pairs)["recovered"] == 1
    assert accuracy(pairs)["matched"] == 1


def test_the_closest_pair_is_matched_first():
    first, second = detection(103), detection(107)
    events = [reference_event(100), reference_event(103.5)]

    # The detection at 103 s is nearest to both events and goes to the closer one, which leaves the
    # other event without a partner, because the detection at 107 s is too far from it.
    assert [found for _, found in match([first, second], events)] == [None, first]


@pytest.fixture
def settings(tmp_path):
    settings = RunSettings(results_dir=tmp_path)
    catalog_path(settings).parent.mkdir(parents=True)
    settings.velocity_model_file.write_text("")
    return settings


def test_an_event_outside_the_search_volume_is_not_scored(settings):
    rows = [(1, 1, 50.37, 9.8), (2, 2, 50.05, 9.8), (3, 3, 50.37, 25)]
    inside, south, deep = (CATALOG_ROW.format(*row) for row in rows)
    catalog_path(settings).write_text(inside + south + deep)

    assert [event["time"].hour for event in load(settings)] == [1]


def test_a_review_without_reference_events_says_so(settings):
    catalog_path(settings).write_text("")

    assert "none in this window" in review.render(review.review(settings))


def test_a_review_of_detections_that_recovered_nothing(settings, monkeypatch):
    catalog_path(settings).write_text(CATALOG_ROW.format(1, 1, 50.37, 9.8))
    monkeypatch.setattr(review, "read_lassie", lambda _: [detection(50_000)])

    assert "-- missed --" in review.render(review.review(settings))


@pytest.mark.parametrize("answer", [
    "please try again",
    "",
    "#EventID|Time|Latitude|Longitude|Depth/km|Author\n",
    # The cut-off row lies outside the run's window, but another run of that day would read it.
    CATALOG_ROW.format(1, 1, 50.37, 9.8) + "2|2024-03-20T06:24:55|50.37",
])
def test_an_answer_that_is_no_whole_catalog_is_not_kept(settings, monkeypatch, answer):
    class Answer(io.BytesIO):
        status = 200

    monkeypatch.setattr(reference.urllib.request, "urlopen", lambda *_, **__: Answer(answer.encode()))

    with pytest.raises((IndexError, ValueError)):
        reference.fetch(dataclasses.replace(settings, hours=1.0))

    assert not catalog_path(settings).exists()


def test_a_day_without_events_is_an_empty_catalog(settings, monkeypatch):
    class Answer(io.BytesIO):
        status = 204

    monkeypatch.setattr(reference.urllib.request, "urlopen", lambda *_, **__: Answer(b""))

    assert reference.fetch(settings).read_text() == ""


def test_a_catalog_that_recovered_nothing_has_no_error_bars():
    figure, axis = plt.subplots()
    catalogs = {"lassie": [detection(50_000)], "qseek": [detection(100.5)]}
    plot._plot_accuracy(axis, catalogs, [reference_event(100)])
    texts = [text.get_text() for text in axis.texts]
    labels = [text.get_text() for text in axis.get_legend().get_texts()]
    plt.close(figure)

    # Lassie found no reference event, so it has no error; Qseek's is half a second.
    assert texts == ["N/A", "N/A", "N/A", "0.5", "0", "0"]
    assert any("Lassie" in label and "recovered 0/1" in label for label in labels)


def test_the_accuracy_panel_shows_every_metric_when_nothing_was_recovered():
    figure, axis = plt.subplots()
    plot._plot_accuracy(axis, {"lassie": [detection(50_000)], "qseek": [detection(60_000)]}, [reference_event(100)])
    left, right = axis.get_xlim()
    places = [text.get_position()[0] for text in axis.texts]
    plt.close(figure)

    assert len(places) == 6
    assert left < min(places) and max(places) < right
