"""Compare Lassie's characteristic functions, their combination and Qseek.

Accuracy is measured against the ISC events of the day, reliability by what
each method still reports on the time-shifted day of `shift_stations.py`.
Expects the runs listed in the README section "PhaseNet inside Lassie"; a method
without runs is left out.

    uv run python scripts/compare_methods.py
    uv run python scripts/compare_methods.py 2024-03-21     # another day
    uv run python scripts/compare_methods.py strongest      # octree runs searched with --lassie-peaks strongest

Without `strongest` or `lassie`, an octree run is searched by the rule it was
made with.
"""

import datetime as dt
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from lassie3.compare import read_qseek
from lassie3.redetect import SavedRun
from lassie3.reference import accuracy, load, nearest, recall
from lassie3.settings import DEFAULT_DAY, RESULTS_DIR, RunSettings

#: The day may be given on the command line, before or after other words.
DAY = next((dt.date.fromisoformat(word) for word in sys.argv[1:] if word[:2] == "20"), DEFAULT_DAY)
#: Rule for choosing the detections of the octree runs; None keeps the runs' own.
PEAKS = next((word for word in sys.argv[1:] if word in ("lassie", "strongest")), None)
BASE = RunSettings(day=DAY)
SHIFTED = replace(BASE, results_dir=RESULTS_DIR / "shifted")
REFERENCE = load(BASE)

#: Tag of the run on the real day, tag of its twin on the shifted day. The
#: saved image function of a run serves every threshold, whatever its own was.
METHODS = {
    "classic": ("", "classic"),
    "phasenet": ("phasenet", "phasenet"),
    "combined": ("combined", "combined"),
    "classic, SSST": ("ssst", "classic-ssst"),
    "phasenet, SSST": ("phasenet-ssst", "phasenet-ssst"),
    "combined, SSST": ("combined-ssst", "combined-ssst"),
    "classic, octree": ("classic-octree", "classic-octree"),
    "phasenet, octree": ("phasenet-octree", "phasenet-octree"),
    "combined, octree": ("combined-octree", "combined-octree"),
    "classic, SSST, octree": ("classic-ssst-octree", "classic-ssst-octree"),
    "phasenet, SSST, octree": ("phasenet-ssst-octree", "phasenet-ssst-octree"),
    "combined, SSST, octree": ("combined-ssst-octree", "combined-ssst-octree"),
}
QSEEK = {"qseek": "", "qseek, SSST": "ssst"}
ONE_KILOMETRE = ("phasenet-1km", "combined-1km", "phasenet-1km-ssst", "combined-1km-ssst")
MULTIPLES = (20, 30, 40, 60)
FALSE_ALARMS = (0, 1, 5, 20)

#: Both detectors must report an event within this many seconds to confirm it.
CONFIRMATION = 3.0


def saved(settings: RunSettings, tag: str) -> SavedRun | None:
    settings = replace(settings, tag=tag)
    if not (settings.run_dir("lassie") / f"{settings.run_name}.turd" / "inputs.json").exists():
        return None
    if tag.endswith("octree"):
        settings = replace(settings, lassie_peaks=PEAKS)
    return SavedRun(settings)


HEAD = """| | detections | supported | false | ±0.5 / 1 / 5 s | median t / epi / z | mean t / epi / z \
| bias N / E | places |
|---|---:|---:|---:|---|---|---|---|---:|"""


def row(name: str, events: list, false: list | None) -> str:
    fit = accuracy(events, REFERENCE)
    found = " / ".join(str(recall(events, REFERENCE, t)["recovered"]) for t in (0.5, 1.0, 5.0))

    def three(kind: str) -> str:
        if not fit["matched"]:
            return "–"
        return (f"{fit[f'origin_time_{kind}_s']:.3f} s / {fit[f'epicentre_{kind}_km']:.2f} km"
                f" / {fit[f'depth_{kind}_km']:.2f} km")

    places = {(m.lat, m.lon, m.depth) for e in REFERENCE if (m := nearest(events, e))}
    return (f"| {name} | {len(events)} | {sum(e.is_well_constrained() for e in events)} "
            f"| {'–' if false is None else len(false)} | {found} | {three('median')} | {three('mean')} "
            f"| {fit.get('bias_north_km', 0):+.2f} / {fit.get('bias_east_km', 0):+.2f} km | {len(places)} |")


def contrast(name: str, strengths: list, strongest: float) -> str:
    """How far the reference events stand above everything on the shifted day."""
    ratio = np.array(strengths) / strongest
    return (f"| {name} | {ratio.min():.2f} | {np.median(ratio):.2f} | {ratio.max():.2f} "
            f"| {(ratio > 1).sum()}/{len(REFERENCE)} |")


def confirmed(events: list, others: list) -> list:
    """The events another method also reports; time and place stay their own."""
    times = np.array([other.time.timestamp() for other in others])
    return [e for e in events
            if times.size and np.abs(times - e.time.timestamp()).min() <= CONFIRMATION]


def evaluate_lassie(name: str) -> dict:
    """Every table row of one Lassie method, keyed by table; empty if it was not run."""
    real, shifted = (saved(where, tag) for where, tag in zip((BASE, SHIFTED), METHODS[name]))
    if real is None or shifted is None:
        return {}
    if real.rule != shifted.rule:
        raise SystemExit(f"{name}: the real day was searched by the rule {real.rule!r}, the shifted "
                         f"one by {shifted.rule!r}; add `lassie` or `strongest` to use one for both")
    if real.rule == "strongest":
        name += ", strongest first"
    rows = {}
    for k in MULTIPLES:
        level = real.level(k)
        rows["rule", k] = row(f"{name}, {k} MAD", real.detect(level), shifted.detect(level))
    for allowed in FALSE_ALARMS:
        level = shifted.threshold_for(allowed)
        multiple = (level - real.median) / real.mad
        rows["false", allowed] = row(f"{name}, {multiple:.0f} MAD", real.detect(level), shifted.detect(level))
    events = real.detect(real.level(20))
    strengths = [m.strength - real.median for e in REFERENCE if (m := nearest(events, e))]
    rows["contrast"] = contrast(name, strengths, shifted.maximum - real.median)
    return rows


def evaluate_qseek(name: str) -> dict:
    runs = [replace(where, tag=QSEEK[name]) for where in (BASE, SHIFTED)]
    # `read_qseek` falls back to the untagged run when a tagged one is missing.
    if not all((run.run_dir("qseek") / run.run_name).exists() for run in runs):
        return {}
    real, false = map(read_qseek, runs)
    supported = [[e for e in events if e.is_well_constrained()] for events in (real, false)]
    rows = {("rule", "all"): row(f"{name}, all", real, false),
            ("rule", "supported"): row(f"{name}, supported", *supported)}
    strengths = sorted((e.strength for e in false), reverse=True)
    for allowed in FALSE_ALARMS:
        level = float(np.nextafter(strengths[allowed], np.inf))
        rows["false", allowed] = row(f"{name} ≥ {level:.2f}",
                                     *([e for e in events if e.strength >= level] for events in (real, false)))
    rows["contrast"] = contrast(name, [nearest(real, e).strength for e in REFERENCE], strengths[0])
    return rows


def evaluate_other(name: str) -> dict:
    if name in ONE_KILOMETRE:
        run = saved(BASE, name)
        return {} if run is None else {"grid": row(f"{name}, 40 MAD", run.detect(run.level(40)), None)}
    runs = [[saved(where, tag) for where, tag in zip((BASE, SHIFTED), METHODS[method])]
            for method in ("classic", "phasenet")]
    if any(run is None for pair in runs for run in pair):
        return {}
    rows = {}
    for k in (30, 20, 15):
        classic, phasenet = ([run.detect(pair[0].level(k)) for run in pair] for pair in runs)
        rows["confirmed", k] = row(f"both, {k} MAD", *(confirmed(p, c) for p, c in zip(phasenet, classic)))
    return rows


def main() -> None:
    jobs = [(evaluate_lassie, name) for name in METHODS] + [(evaluate_qseek, name) for name in QSEEK]
    jobs += [(evaluate_other, name) for name in (*ONE_KILOMETRE, "confirmed")]
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_call, jobs))

    print("Methods marked \"strongest first\" were searched with `--lassie-peaks strongest`, "
          "the other Lassie runs by Lassie's own rule.")

    def table(title: str, *keys, head: str = HEAD) -> None:
        print(f"\n### {title}\n\n{head}")
        for rows in results:
            for key in keys:
                if key in rows:
                    print(rows[key])

    table("Same rule: median + k MAD of the real day's scan",
          *(("rule", k) for k in (*MULTIPLES, "all", "supported")))
    for allowed in FALSE_ALARMS:
        table(f"Threshold leaving at most {allowed} detections on the shifted day", ("false", allowed))
    table(f"Reported by both classic and phasenet within {CONFIRMATION:g} s, phasenet location",
          *(("confirmed", k) for k in (30, 20, 15)))
    table("Fixed 1 km grid", "grid")
    table("Strength of the reference events / strongest false alarm", "contrast",
          head="| | weakest | median | strongest | above all false alarms |\n|---|---:|---:|---:|---:|")


def _call(job):
    function, name = job
    return function(name)


if __name__ == "__main__":
    main()
