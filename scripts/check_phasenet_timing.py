"""Do the PhaseNet traces Lassie stacks peak where independent picks are?

Compares `PhaseNetIFC` with the picks `lassie3 ssst-terms` made on the held-out
day through separate code. Each event is put at a random place in a window of
the size Lassie uses, so an error in padding or sampling would show as an offset.

    uv run python scripts/check_phasenet_timing.py
"""

import csv
import datetime as dt
from collections import defaultdict
from dataclasses import replace

import numpy as np
from pyrocko import io

from lassie3.run_lassie import build_config
from lassie3.settings import RunSettings
from lassie3.ssst import terms_dir

HALF_WINDOW, PADDING, SEARCH, TRAVEL_TIMES, DELTAT = 151.5, 51.6, 16.8, 14.8, 0.02


def main() -> None:
    settings = replace(RunSettings(), lassie_cf="phasenet")
    ifcs = {ifc.phase: ifc for ifc in build_config(settings, 1.0).image_function_contributions}
    waveforms = [tr for path in sorted(settings.stage_dir.glob("*.mseed")) for tr in io.load(str(path))]

    events = defaultdict(list)
    with (terms_dir(settings) / "held-out-picks.csv").open() as handle:
        for pick in csv.DictReader(handle):
            if pick["kept"] == "1":
                events[pick["event"]].append(pick)

    random = np.random.default_rng(0)
    offsets = defaultdict(list)
    for picks in events.values():
        centre = dt.datetime.fromisoformat(picks[0]["picked"]).timestamp() + random.uniform(-100, 100)
        wmin, wmax = centre - HALF_WINDOW, centre + HALF_WINDOW
        window = [tr.chop(wmin - PADDING, wmax + PADDING, inplace=False) for tr in waveforms]
        stacked = {
            phase: {nsl[1]: tr for nsl, tr in
                    ifc.preprocess(window, wmin - SEARCH, wmax + SEARCH, TRAVEL_TIMES, DELTAT)}
            for phase, ifc in ifcs.items()
        }
        for pick in picks:
            tr = stacked[pick["phase"]][pick["station"].split(".")[1]]
            picked = dt.datetime.fromisoformat(pick["picked"]).timestamp()
            near = np.abs(tr.get_xdata() - picked) < 0.5
            offsets[pick["phase"]].append(tr.get_xdata()[near][np.argmax(tr.ydata[near])] - picked)

    for phase, values in sorted(offsets.items()):
        values = np.array(values)
        print(f"{phase}: {values.size} picks, median offset {np.median(values):+.4f} s, "
              f"95 % within {np.percentile(np.abs(values), 95):.3f} s, largest {np.abs(values).max():.3f} s")


if __name__ == "__main__":
    main()
