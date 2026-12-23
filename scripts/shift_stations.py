"""Build a day without coherent events, to count false alarms.

Every station's staged waveforms are rolled round the day by their own offset.
Noise and the events' single-station signals stay, but no longer line up
between stations, so what a detector still reports is false.

    uv run python scripts/shift_stations.py
    uv run lassie3 --results-dir results/shifted --tag classic run-lassie --lassie-threshold 60
"""

import shutil

import numpy as np
from pyrocko import io

from lassie3.settings import RESULTS_DIR, RunSettings

#: Seconds, irregular and more than an hour apart, one per station.
OFFSETS = (0, 5437, 12791, 19813, 27103, 35311, 46549, 58417, 71023)


def main() -> None:
    real = RunSettings()
    shifted = RunSettings(results_dir=RESULTS_DIR / "shifted")
    shifted.stage_dir.mkdir(parents=True, exist_ok=True)
    shifted.squirrel_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(real.stage_dir.glob("*.mseed"))
    if not 0 < len(paths) <= len(OFFSETS):
        raise SystemExit(f"{len(paths)} staged stations in {real.stage_dir}; run `task prepare` first")
    for path, offset in zip(paths, OFFSETS):
        traces = io.load(str(path))
        for tr in traces:
            tr.set_ydata(np.roll(tr.ydata, int(round(offset / tr.deltat))))
        io.save(traces, str(shifted.stage_dir / path.name))
        print(f"{path.name}: {offset} s")
    for source, target in (
        (real.stations_file, shifted.stations_file),
        (real.velocity_model_file, shifted.velocity_model_file),
    ):
        shutil.copy(source, target)


if __name__ == "__main__":
    main()
