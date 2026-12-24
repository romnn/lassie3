# lassie3 — Lassie v1 vs. Qseek baseline on ICDP Eger

A reproducible side-by-side run of the two Pyrocko earthquake detectors over one
day of the ICDP-EGER data set, so their catalogs can be compared on identical
inputs — first as shipped, then each with source-specific station terms
derived from the regional catalog (see "Nine stations and station terms").
Lassie can also use PhaseNet and an octree refinement here: "Using the
extended Lassie" explains how.

Both detectors stack shifted characteristic functions over a search volume, but
differ in both halves of that:

| | Lassie v1 | Qseek |
|---|---|---|
| characteristic function | STA/LTA onset (P) + envelope wave packet (S) | PhaseNet P/S probabilities (SeisBench) |
| search volume | fixed regular grid | octree, refined toward the peak |
| threshold | absolute level on the image function | adaptive: 10x the MAD of each window's semblance, as both peak height and prominence |

Shared on purpose: the same day, the same stations at their true
elevations, the same `HH?` channels, the same 1D velocity model, the same
50x50x20 km search volume and reference point, and the same 2-30 Hz band for
the waveform/P side. **Not** shared, because each is a stock capability of one
tool only, and worth knowing before attributing a difference to "the
algorithm":

| | Lassie v1 | Qseek |
|---|---|---|
| location resolution | 2 km fixed nodes (a 1 km variant is run for comparison) | 312 m finest octree node, plus interpolation between nodes |
| boundary handling | none | rejects detections within 2.5 km of the lateral/bottom faces |
| station weighting | none | distance taper (`mean_interstation`), at least 4 closest stations |
| filtering | causal 4th-order high/low-pass per characteristic function | zero-phase 4th-order bandpass before PhaseNet |
| S band | 2-15 Hz wave-packet detector | 2-30 Hz waveform band into PhaseNet |

## Quick start

```sh
task sync        # install from uv.lock, then repair the OpenMP linkage
task all         # prepare -> lassie -> qseek -> figure -> summary
task ssst        # station terms from the other days, both detectors with them, four-way comparison
```

`task smoke` runs the same pipeline over one hour, for checking a config change
without paying for a full day.

Run `task --list` for everything else. Any task takes `DAY` and `HOURS`:

```sh
task all DAY=2024-03-21 HOURS=6
```

## Using the extended Lassie

This project adds four options to Lassie v1. The first three work on their
own, the last one needs `--lassie-refine`. Without them Lassie runs as before.
Lassie's own code is not changed.

| Option | What it does | When to use it |
|---|---|---|
| `--lassie-cf phasenet` | stacks PhaseNet's P and S probabilities instead of Lassie's STA/LTA and wave packets | for more events and fewer false alarms |
| `--lassie-refine 250` | refines the grid around every candidate by an octree, here down to 250 m, with exact travel times | for locations finer than the grid |
| `--station-terms FILE` | adds source-specific station terms (SSST) to the travel times | when events with known locations are available nearby |
| `--lassie-peaks strongest` | chooses the strongest detections first and drops others only within 8.4 s of them | for days with many events that follow each other closely |

Magnitudes are calculated afterwards, by a command of their own, for a choice of
magnitude scales: see "Magnitudes" below.

### Example: one day

Run these commands in the project folder. The environment has to be activated
once per terminal window:

```sh
source .venv/bin/activate

# 1. Prepare waveforms, stations and velocity model of the day
lassie3 --day 2024-03-20 prepare

# 2. Learn the station terms from the catalog events of the other days (optional, once)
lassie3 --day 2024-03-20 ssst-terms

# 3. Detect and locate
lassie3 --day 2024-03-20 --tag my-run \
    --lassie-cf phasenet \
    --lassie-refine 250 \
    --lassie-peaks strongest \
    --station-terms results/ssst/eger-2024-03-20/terms.json \
    run-lassie --lassie-mad-multiple 40 --force

# 4. Compare with the reference catalog
lassie3 --day 2024-03-20 fetch-catalog
lassie3 --day 2024-03-20 --tag my-run summary

# 5. Magnitudes (optional)
lassie3 --day 2024-03-20 --tag my-run \
    --station-terms results/ssst/eger-2024-03-20/terms.json \
    magnitudes --scale webnet
```

Options for the whole run come before `run-lassie`, those for the detection
after it. Step 3 takes about 8 minutes for a day of nine stations on an Apple
M2. The first run takes up to a minute longer, because the exact travel times are
computed once. For a quick try, add `--hours 1` to every command, but see
"Choosing the threshold" before judging the number of detections.

`--tag` names the run. Choose a new name for every setup, because `--force`
overwrites an existing run of the same name.

### Results

Everything is written to `results/lassie/eger-2024-03-20-my-run.turd/`:

| File | Content |
|---|---|
| `events.list` | the detections as Pyrocko events, with latitude, longitude and depth; opens in Pyrocko's Snuffler |
| `detections.list` | one line per detection: number, date, time, strength, latitude and longitude of the *grid centre*, then north offset, east offset and depth in metres |
| `ifm/` | the image function of the scan |
| `refined/` | the image function after the refinement |

To get a table for a spreadsheet or for plotting:

```python
import csv
from lassie3.compare import read_lassie
from lassie3.settings import RunSettings

with open("my-run.csv", "w", newline="") as file:
    table = csv.writer(file)
    table.writerow(["time", "latitude", "longitude", "depth_km", "strength"])
    for event in read_lassie(RunSettings(tag="my-run")):
        table.writerow([event.time.isoformat(), round(event.lat, 5), round(event.lon, 5),
                        event.depth / 1000, round(event.strength, 3)])
```

### Choosing the threshold

`--lassie-mad-multiple` sets how far a detection has to stand above the noise,
in multiples of the noise level (MAD). A higher value gives fewer detections
and fewer false alarms.

With PhaseNet, the threshold also has a **minimum of 3**. One station adds at
most 2 to the image function, 1 for P and 1 for S, so a detection always needs
at least two stations. On quiet days a multiple of the noise alone can lie below
that. `run-lassie --lassie-min-threshold` changes the minimum, and 0 switches it
off. Lassie's own signals have a different scale and no minimum.

With the settings of the example and nine stations, three days gave these
detections; the false alarms were counted on the same day with the stations
shifted in time:

| `--lassie-mad-multiple` | 2024-03-20 | false alarms | 2024-03-21 | false alarms | 2020-12-22 | false alarms |
|---:|---:|---:|---:|---:|---:|---:|
| 30 (default) | 119 | 8 | 486 | 42 | 172 | 5 |
| 40 | 119 | 8 | 422 | 6 | 172 | 5 |
| 50 | 103 | 0 | 373 | 0 | 172 | 5 |
| 60 | 86 | 0 | 313 | 0 | 172 | 5 |

At every one of these levels, all 13 catalog events of the first day, 62 of the
64 of the second and 62 of the 66 of the third are found. With PhaseNet, 40 to 50
is therefore a good start. Without `--lassie-peaks strongest` the values are
slightly lower, 100 and 357 detections at 50 on the first two days. Lassie's own
signals need a lower multiple; there the default of 30 gave 38 detections and 1
false alarm on 2024-03-20.

The third day belongs to another source, the swarm near Oelsnitz/Triebel, and
is the reason for the minimum: it was so quiet that 40 MAD corresponds to 1.4,
less than one station can reach. Without the minimum, the run gives 297
detections there and 668 on the shifted day. In the example, 40 MAD corresponds
to 3.0. The minimum was chosen with these three days in view. On 2020-12-31,
which was not used for that, 40 MAD corresponds to 2.0; the minimum leaves 293
of 370 detections and 14 of 300 false alarms.

The noise level is measured on the run itself, so **use whole days**. A quiet
night hour alone has much less noise, and the threshold drops with it, down to
the minimum. An absolute threshold can be set with `--lassie-threshold` instead;
the minimum does not apply to it.

To try other values, a finished run does not have to be repeated. This works
at or above the value the run was made with. Close to the threshold, a new run
can differ by a detection or two:

```python
from lassie3.redetect import SavedRun
from lassie3.settings import RunSettings

run = SavedRun(RunSettings(tag="my-run"))
for multiple in (40, 50, 60):
    print(multiple, len(run.detect(max(run.level(multiple), 3.0))))  # 3.0: the minimum
```

A finished run is searched by the rule it was made with. `lassie_peaks="lassie"`
or `lassie_peaks="strongest"` in `RunSettings` applies the other one.

### Magnitudes

`magnitudes` is a follow-up step. It reads the detections of a finished run and
does not change them. Give it the same `--day`, `--tag`, `--station-terms` and
other options before the command as the run itself. For every event and station

1. PhaseNet picks P and S near the predicted arrivals. A station counts if one
   of them has a probability of 0.3 or more. The picks place the window;
   PhaseNet gives times and probabilities, but no amplitudes.
2. The recordings are restituted to ground motion with the StationXML files,
   high-pass filtered at 2 Hz and turned into what the scale asks for: velocity,
   displacement, or the trace of a Wood-Anderson seismograph.
3. The largest amplitude between P and 3 s after S is taken. It has to be twice
   the largest noise amplitude in the 5 s before P.

The event magnitude is the median of at least three stations.

**Choosing the scale:** `--scale` takes the name of a scale, several names, or
your own scale file:

```sh
# Which scales are there?
lassie3 magnitudes --list-scales

# One scale
lassie3 --day 2024-03-20 --tag my-run \
    --station-terms results/ssst/eger-2024-03-20/terms.json \
    magnitudes --scale iaspei

# Several scales side by side, the last one from your own file
lassie3 --day 2024-03-20 --tag my-run \
    --station-terms results/ssst/eger-2024-03-20/terms.json \
    magnitudes --scale webnet iaspei my-scale.yaml
```

A new call replaces the magnitudes of the earlier one for the same run, so name
all scales you want to keep in one call. These scales come with the program:

| `--scale` | Made for | Amplitude | Distance [km] |
|---|---|---|---:|
| `iaspei` (default) | international standard, after Hutton and Boore (1987) | horizontal Wood-Anderson | 10 to 1000 |
| `uk-short-distance` | the same with a term for short distances, Luckett et al. (2019) | horizontal Wood-Anderson | 0 to 1000 |
| `new-ollerton` | very small, shallow events recorded nearby, Butcher et al. (2017) | horizontal Wood-Anderson | 0 to 17 |
| `southwest-germany` | southwest Germany, Stange (2006) | vertical Wood-Anderson | 10 to 1000 |
| `webnet` | West Bohemia/Vogtland, Horálek et al. (2000), constant calibrated here | velocity, all components | 0 to 100 |

Take the scale of the catalog you want to compare with: near the Czech border
`webnet` for WBNET, `iaspei` for Collm (tested in the section "Magnitudes" after the test regions).
Elsewhere, `iaspei` is the standard; `uk-short-distance` also covers stations closer
than 10 km. Magnitudes of different scales differ by several tenths, so always name
the scale.

**Your own scale** is a small text file, here `my-scale.yaml` in the project folder:

```yaml
name: my-scale
reference: where it comes from
quantity: wood-anderson      # or velocity, displacement
wood_anderson: {period: 0.8, damping: 0.7, gain: 2080}
unit: mm                     # m, mm, um, nm; for velocity m/s, mm/s, um/s, nm/s
component: horizontal        # mean of both; or horizontal-max, vertical, total
distance: hypocentral        # or epicentral
range_km: [10, 200]
log_distance: 1.11           # ML = log10(A) + log_distance * log10(R)
per_km: 0.00189              #      + per_km * R
constant: 0.592              #      + constant
near_field: {factor: 0, decay_per_km: 0}      # + factor * exp(-decay_per_km * R)
station_corrections: {SX.ROHR: -0.24}         # added to the magnitude of the station
```

The gain has to match the constant: IASPEI uses nanometres of ground motion, gain
1 and -2.09; the same scale in millimetres on a seismograph of gain 2080 has 0.592.
Use the published pair.

The results are in `results/magnitudes/eger-2024-03-20-my-run-lassie/`:
`events.csv` (magnitude, error and number of stations per scale), `stations.csv`
(every amplitude and pick), `scales.yaml` (the scales and settings used),
`summary.md` and `magnitudes.png`. The figure compares with the fetched catalog and
with your own, given by `--catalog PATH` in the formats of `ssst-terms`.

- **More small events:** `--min-snr 1.5` or `--min-stations 2`.
- **Events above about magnitude 3:** use `--highpass 0.5`, because their energy
  reaches below 2 Hz. Clipped recordings are not recognised.
- **Qseek runs:** `--detector qseek`; its events with sufficient picks are used.

### Other days, stations and regions

- **Another day:** change `--day` in every command and the date in the path of
  the station terms. They are learned from all other days, so the day itself
  never contributes. In the Python examples, add the day:
  `RunSettings(tag="my-run", day=datetime.date(2024, 3, 21))`.
- **Leaving out a station:** repeat steps 1 to 3 with `--blacklist SX.TRIB`.
  It takes several names, so another option has to follow it:
  `lassie3 --blacklist SX.TRIB SX.WERD --day 2024-03-20 prepare`.
- **Another velocity model:** `--velocity-model FILE` in steps 1 to 3, in
  Pyrocko's `nd` format.
- **Other data:** put them into a folder of their own as
  `mseed/NET/STA/NET.STA.YYYY-MM-DD.mseed` and `stationxml/NET.STA.xml`, and
  start every command with `lassie3 --data-dir FOLDER --results-dir results/NAME`,
  so that they do not mix with the 2024 data. The scripts in `scripts/` use the
  standard folders only.
- **Another region:** the search volume reaches 25 km from 50.32° N, 12.35° E in
  each direction and 20 km down. `--center LAT LON` moves it, in steps 1 to 3
  and for `ssst-terms`. Give a velocity model of the region with
  `--velocity-model`, and use your own catalog for `ssst-terms`. PhaseNet, the
  refinement and the threshold rule need no change. Only `HH?` channels are read
  (`channels` in `src/lassie3/settings.py`). Example, the Mörsdorf swarm:

  ```sh
  lassie3 --center 50.10 7.355 --velocity-model data_moersdorf/zhang-initial-1d.nd \
      --data-dir data_moersdorf --results-dir results/moersdorf --day 2024-11-02 prepare
  ```

  Check Vp/Vs of the model first: a wrong ratio shifts all locations.
- **Your own catalog for the station terms:** `ssst-terms --catalog PATH` learns
  from it instead of WBNET. PATH is a Nordic file as written by SEISAN, a folder
  of them, or a CSV table with the columns `time` (UTC), `latitude`, `longitude`,
  `depth_km` and, if known, `magnitude`. Of its events, those inside the search
  volume on the other days with recordings are used:

  ```sh
  lassie3 --day 2020-12-31 --data-dir data_oelsnitz_2020 --results-dir results/oelsnitz \
      ssst-terms --catalog catalogs/Colm_Catalog
  ```

  The terms go to a folder that carries the name of the catalog, here
  `results/oelsnitz/ssst/eger-2020-12-31-Colm_Catalog/terms.json`. Give this file
  to `--station-terms`.

### Good to know

- **Station terms belong to one velocity model and one source region.** Learn
  them again when either changes, or when you leave out or add stations, with
  `ssst-terms --force`; without `--force`, an existing file is kept. Farther than 3 km from the events they were
  learned from, only an average correction per station remains.
- **The locations follow the catalog the terms were learned from.** They improve
  on it only as far as its systematic errors allow; two catalogs that differ
  give two sets of locations, see "Another source region".
- **Without station terms, a refinement gains little** over a 1 km grid here,
  because the travel times then limit the location. With Lassie's own signals
  it gains little in any case, because they are too broad in time.
- **Disk space:** a run with refinement temporarily needs about 350 MB per day.
- **macOS 13:** the locked PyTorch 2.14 needs macOS 14. PyTorch 2.11 was used
  for the results in this README. After installing it by hand, start the
  program as shown above and not with `uv run` or `task`, which would try to
  install the locked version again.

How these options were tested, and what they gain, is described in "PhaseNet
inside Lassie", "Octree refinement" and, for the magnitudes, in the section
"Magnitudes" after the test regions.

## Outputs

```
results/
  _stage/              inputs both detectors read (waveforms, stations, velocity model)
  lassie/<run>.turd/   detections.list, events.list, ifm/ stacks, figures/
  qseek/<run>/         csv/detections.csv, search.json, cake/ plots
  comparison-<run>.png        six-panel figure, including source-zone close-ups
  comparison-<run>-strict.png the same runs shown above stricter levels (`task plot:strict`)
  review-<run>.json           adversarial checks (see below)
  ssst/eger-<day>/            station terms (terms.json), the picks behind them, terms.png
  comparison-<run>-ssst.png   the station-term pair in the six-panel layout (`-ssst-strict.png` above stricter levels)
  comparison-ssst-<run>.png   four-way figure: each detector with and without station terms
  compare-ssst-<run>.json     the four-way numbers
  magnitudes/<run>-<detector>/ events.csv, stations.csv, scales.yaml, summary.md, magnitudes.png
  archive-sx7/                seven-station variant runs and their figures (see Data)
```

## Reading the figure

- **Grey crosses** are Lassie's fixed 2 km grid nodes. They sit at odd-kilometre
  offsets from the reference point (`xmin + i * dx`), so the lattice is
  visibly off-centre; Lassie detections can only ever fall on these crosses,
  which is why its epicentres look quantised.
- **Marker size** grows with the detector's own strength (image function for
  Lassie, semblance for Qseek), scaled within each catalog, so the threshold's
  effect can be judged by eye without a re-run.
- **Faded markers** are detections whose own evidence does not support the
  location: Qseek ones with fewer than 6 picks or no azimuthal spread, Lassie
  ones within one node of the search-volume boundary (Qseek rejects those
  itself; Lassie has no such rejection, so it is applied when reading its
  catalog, never inside Lassie). Legends spell out the criterion; it is a
  support flag, not an uncertainty.
- **Lassie positions in the two overview panels are jittered** uniformly
  within their grid cell (±1 km on a 2 km grid; surface nodes downward only),
  with one fixed offset per detection so a detection sits in the same place
  in every view. Lassie cannot resolve position inside a cell, so this loses
  nothing, and it stops a cluster of detections on one node from collapsing
  into a single marker. Qseek's positions are its own interpolated estimates
  and are never moved. The close-ups draw exact positions (with a "×n" where
  Lassie detections share a node) and every statistic uses exact positions;
  `lassie3 plot --no-jitter` draws the raw nodes everywhere.
- **Gold stars** are the ISC reference events, numbered as in the review's
  per-event table; in the two close-ups a line joins each star to the
  detection credited with recovering it. The depth close-up spans the full
  0-20 km; matches outside a close-up's ±4 km window are listed on the panel
  with their distance and depth rather than silently clipped.
- **Agreement bars** are medians with every event drawn as a dot, because a
  median hides Lassie's bimodal depth error; the dashed line is what a
  constant 9.9 km guess would score.

`task plot:strict` renders the same runs showing only detections above
`median + 40 MAD` for Lassie (84.2 here) and semblance 0.5 for Qseek; override
with `LASSIE_MIN_MAD=… QSEEK_MIN_SEMBLANCE=…`. On 2024-03-20 that keeps 25 of
Lassie's 47 (11 of the 13 reference events survive) and 94 of Qseek's 1105
(85 pick-supported, all 13 survive). The run threshold is left at 30 MAD
because the two reference events Lassie loses at 40 MAD sit in the middle of
its catalog by strength: Lassie's score does not separate them from the noise,
so any stricter level trades recall for purity.

`lassie3 summary` prints catalog counts, depth distributions, the overlap
between the two catalogs, and validation against an independent reference.

## Validation

Detection counts alone say nothing — they follow from where each threshold was
placed. `task catalog` fetches an independent catalog from **ISC**, and
`task summary` scores both detectors against it.

ISC is used specifically because it redistributes **WBNET**, the dense local
network over this swarm zone, which reports down to about ML 0.0. This matters:
on 2024-03-20, EMSC/BGR lists **zero** events in the region while ISC lists
**thirteen** (11 WBNET with ML 0.13–0.69, 2 PRU without magnitude). Validating
against a regional catalog with an
ML ~1.5 completeness limit would have wrongly suggested every detection that day
was a false alarm.

The reference is **11 WBNET events with ML 0.13-0.69 and 2 PRU events without
magnitude**; its depths span 9.4-10.2 km and carry no uncertainty, so a
detector's depth error against it measures *agreement with a narrow catalog*,
not depth resolution: guessing 9.9 km for every event already scores a 0.10 km
median error.

Results for 2024-03-20, against those 13 events:

| | recovered ±5 s (±1 s) | origin time med / mean | epicentre med / mean | depth med / mean | detections |
|---|---|---|---|---|---|
| Lassie v1 | **13/13** (7/13) | 0.63 / 1.59 s | 2.05 / 3.35 km | 2.60 / 5.44 km | 47 |
| Qseek | **13/13** (13/13) | **0.04 / 0.18 s** | **0.96 / 1.21 km** | **0.09 / 0.22 km** | 1105 (109 pick-supported) |

Both notice every catalogued earthquake. Qseek's locations agree with WBNET
about an order of magnitude better; Lassie's medians flatter it, because its
errors are bimodal (see the review below), which is why the means are given
too. Both detectors sit systematically **north-east of the reference**
(mean offset against the 11 WBNET events: Lassie N +1.2 / E +2.3 km, Qseek
N +0.8 / E +0.5 km). The common displacement is consistent with shared
modelling or geometry effects — the same waveforms, one-sided array, 1D model
and travel-time engine feed both — but these runs do not isolate its cause.

The counts are not comparable as-is: Lassie was run at a strict operating point
(47/day) and Qseek at its permissive adaptive default (1105/day, of which 109
have at least 6 picks and non-zero azimuthal coverage). All 13 reference
events fall inside that pick-supported subset. Neither flag is an uncertainty
estimate — matched Qseek events still have ~240 degree azimuthal gaps on this
array — so the surplus detections in both catalogs are **unverified
candidates**, not a validated catalog.

Receiver elevations matter and were initially wrong on the Lassie side: its
`stations_path` loader sets receiver depth from the sensor's burial depth
(0-34 m), not its elevation, so every station sat at sea level while Qseek
traced from the true 510-870 m. Explicit receivers (a stock config feature)
fix that; the fix changed Lassie's catalog from 49 to 47 detections, left every
recall figure unchanged, and moved its shallow location mode from the 2 km node
to the surface.

### Adversarial review

`task review` re-examines those numbers for the ways they could mislead, and
writes `results/review-<run>.json`. Findings for 2024-03-20:

- **Recovery is not chance.** With a ±5 s tolerance, Lassie's 47 detections
  cover 0.5 % of the day (0.07 recoveries expected at random); Qseek's full
  1105 cover 12.0 % (1.56 expected), its pick-supported 109 cover 1.0 %
  (0.14). Sliding the whole reference pattern around the day 10,000 times
  never recovers more than 3 (Lassie), 8 (Qseek, all) or 3 (Qseek,
  pick-supported) events; the real pattern recovers 13. Every Qseek match
  carries 12–14 picks and a semblance of 1.10–1.58, near the top of its
  catalog (worst rank 27 of 1105).
- **"13/13" is temporal association.** The matcher takes the nearest
  detection in time within ±5 s, with no spatial condition. With a 5 km
  epicentral gate Lassie recovers 12/13 (the 06:24:55 match is 14.7 km away
  at 18 km depth), Qseek 13/13.
- **Lassie's depth median hides a bimodal failure.** Per event, its depth error
  is either about +2 km (the 12 km node for events at ~9.9 km: six of the
  thirteen, one at 10 km) or about **−10 km** (five placed at the surface,
  each with an origin time ~2.5 s late), plus one at 18 km. Before the
  receiver-elevation fix the shallow mode sat at the 2 km node instead; the
  trade-off itself is the depth/origin-time ambiguity of a one-sided array,
  which a 2 km grid cannot resolve. Qseek's depth errors are all within
  ±0.8 km.
- **Lassie's 13/13 only holds at a wide tolerance.** Recall against the 13
  events at ±0.5 / 1 / 2 / 3 / 5 s is 5 / 7 / 7 / 11 / 13 for Lassie and
  11 / 13 / 13 / 13 / 13 for Qseek. Lassie *notices* every event; it times
  barely half of them to within a second, because the late origin time is
  the other half of its depth error — and the sweep shows that this does not
  change with the threshold.
- **One Lassie recovery is dubious.** The 06:24:55 event is matched by a
  detection 14.7 km away at 18 km depth, 3.8 s early, ranked 27th of 47 by
  strength. Honest reading: 12/13 recovered plus one ambiguous association
  inside the tolerance.
- **Lassie's catalog is mostly boundary.** 34 of 47 detections lie within one
  node of the surface, 3 at the lateral edge, 2 at the bottom; 10 are clean
  interior. Qseek rejects lateral and bottom boundary hits itself and leaves
  only the surface (485 of 1105; 3 of the 109 pick-supported).
- **The true events are not simply the strongest.** 8 of Lassie's and 8 of
  Qseek's top-13 detections are catalogued events (Lassie's worst true event
  ranks 31st of 47, Qseek's 27th of 1105); the rest of Qseek's top ranks sit
  in the same 10 km cluster and may be uncatalogued micro-events, but nothing
  here can confirm that.
- **Possible duplicate reference entry.** ISC lists a PRU solution at 04:04:40
  and a WBNET one at 04:05:11, 31.5 s apart. Both detectors report separate,
  pick-supported detections for each, so they are probably two events; recall
  without the pair is 12/12 either way.
- **The surplus detections cluster in time with the swarm.** 66 % of Lassie's
  detections and 58 % of Qseek's pick-supported ones fall within ±30 min of
  a catalogued event, against 28.5 % of the day covered by such windows
  (enrichment x2.3 and x2.0). Swarm activity clusters in time and random noise
  does not, so this is *consistent with* much of the clutter near the source
  zone being sub-catalog micro-seismicity — but it is not proof: coda,
  aftershock-triggered noise and shared time-of-day noise conditions cluster
  too, and nothing here inspects waveforms. Qseek's full 1105 show no such
  enrichment (x1.15): outside the pick-supported subset the catalog is
  dominated by one-or-two-pick detections with no temporal association,
  including a persistent blob at 12.24°E / 50.27°N, 0–3 km deep, south-west of
  ROHR and WERN.
- **Lassie mostly avoids its 10 km node.** The grid has a node ~0.6 km from
  the reference cluster at exactly 10 km depth; only one recovered event
  landed on it, the rest went to 12 km or to the surface. A 2 km grid cannot
  by itself explain choosing 0 km over an available 10 km node. The nominal
  30:1 P:S weighting is a suspect, but nominal weights are not effective
  contributions (P's smoothing and normalisation rescale it), so the cause
  stays open until the P and S characteristic functions of the failed events
  are inspected directly.
- **Qseek's epicentres are biased, not scattered.** Its matches form a tight
  cluster displaced ~1 km north-east of the WBNET locations — the 0.96 km
  median error is systematic, most likely velocity-model and geometry bias.
- **The passband is not perfectly shared.** Qseek band-passes waveforms at
  2–30 Hz before PhaseNet; Lassie's P onset uses 2–30 Hz but its S wave-packet
  detector 2–15 Hz. The velocity model, stations, channels, day and search
  volume are verified identical from the persisted run configs.

## Data

`download.sh` fetches StationXML and miniSEED for 2024-03-16..30.

**Nine stations are open data:** the seven SX stations plus two found later,
**CZ.NKC** (the Nový Kostel site, whose broadband STS-2 is published openly in
the Czech Regional Seismic Network on GEOFON while the same site's WB.NKC
stream stays restricted) and **GQ.LNDWU** (BGR's Landwüst borehole site).
LNDWU also records a 200 Hz rotational sensor (`HJ1-3`); only its `HH?`
channels are used, which the `HH?` channel selection in `RunSettings.channels`
enforces for every station. The WB (7), 6A (4) and 1D (1) stations remain
restricted at GEOFON and need an EIDA token, without which the download
silently yields metadata but no waveforms:

```sh
EIDA_TOKEN=~/.eidatoken task data:download
```

Geometry matters for the result, not just the station count. The reference
events of 2024-03-20 lie at 50.37°N 12.49°E, ~10 km deep, near Klingenthal on
the German–Czech border, about 15 km north of Nový Kostel. The SX stations see
that source from the north-west quadrant only, at 5–25 km (TANN 5 km N, MULD
7 km NW, GUNZ 11 km W, WERN 12 km SW; WERD, ROHR and TRIB further out), so the
seven-station array has no southern or eastern coverage and depth is poorly
constrained. NKC (16 km S) and LNDWU (17 km SW) add the southern azimuths; the
east stays empty, and no open station sits above the source.

`task data:inventory` reports which stations actually have data for a given day.

2024-03-20 is the default because all nine open stations have uninterrupted
100 Hz `HH?` coverage that day.

**The results in this README were computed with the seven SX stations**, before
CZ.NKC and GQ.LNDWU were downloaded. Those runs are kept under the tag `sx7`
(`results/lassie/eger-2024-03-20-sx7.turd`, `results/qseek/eger-2024-03-20-sx7`,
`results/comparison-eger-2024-03-20-sx7.png`; the tagged variants and sweeps
under `results/archive-sx7/`), and `lassie3 --tag sx7 summary|review|plot`
reads them. Every untagged run from now on includes all nine stations.

## Velocity model

`RunSettings.WEST_BOHEMIA_ND` is an approximate layered model for the West
Bohemia / Vogtland region, not a verbatim published one. Both detectors read the
same file, so substituting your own keeps the comparison fair:

```sh
uv run lassie3 --velocity-model my_model.nd run-qseek
```

## Thresholds

The two detectors do not share a threshold scale, so they are calibrated
separately against their own noise floor:

- Qseek uses its built-in `MAD` semblance threshold.
- Lassie has only an absolute level, whose scale depends on station count and
  weights. `--lassie-threshold auto` (the default) therefore stacks twice: once
  with detection disabled to measure the image function, then again at
  `median + 30 x MAD`. Tune with `--lassie-mad-multiple`, or pass an absolute
  number to skip calibration.

Detection counts are consequently **not** a like-for-like sensitivity
comparison; they depend on where each threshold was placed, and they are very
sensitive to it. The Lassie sweep below comes from **actual runs** at each
level (tagged `mad20`, `mad40`, `mad60` next to the baseline), not from
counting peaks in the saved image function, which over-counts across
overlapping windows. The Qseek rows are post-filters of the one saved run, and
a post-filter is not a fresh run: a different threshold would also change
Qseek's peak selection and octree refinement.

Sweep on 2024-03-20 (`task sweep`; "supported" = interior of the search
volume for Lassie, ≥6 picks with azimuthal coverage for Qseek):

| detector | level | detections | of which supported | recovered ±5 s | recovered ±1 s |
|---|---|---:|---:|---:|---:|
| lassie (baseline) | 30 MAD = 71.4 | 47 | 10 | 13/13 | 7/13 |
| lassie (mad20) | 20 MAD = 58.6 | 140 | 24 | 13/13 | 7/13 |
| lassie (mad40) | 40 MAD = 84.2 | 25 | 8 | 11/13 | 7/13 |
| lassie (mad60) | 60 MAD = 109.8 | 5 | 5 | 5/13 | 5/13 |
| qseek (post-filter) | semblance ≥ 0 | 1105 | 109 | 13/13 | 13/13 |
| qseek (post-filter) | semblance ≥ 0.2 | 317 | 109 | 13/13 | 13/13 |
| qseek (post-filter) | semblance ≥ 0.3 | 165 | 106 | 13/13 | 13/13 |
| qseek (post-filter) | semblance ≥ 0.5 | 94 | 85 | 13/13 | 13/13 |
| qseek (post-filter) | semblance ≥ 0.7 | 56 | 56 | 13/13 | 13/13 |
| qseek (post-filter) | semblance ≥ 1 | 34 | 34 | 13/13 | 13/13 |
| qseek (post-filter) | semblance ≥ 1.1 | 27 | 27 | 13/13 | 13/13 |

Below roughly 20 MAD, Lassie's catalog is visibly noise: detections spread
evenly across the whole search grid instead of clustering near the array. Qseek
degrades more gracefully because its per-event pick count and azimuthal coverage
let weak locations be filtered afterwards; `lassie3 summary` reports both the
raw and the pick-supported counts for that reason.

## Variants

Tagged runs live next to the baseline (`results/lassie/eger-<day>-<tag>.turd`)
and are compared against the baseline Qseek run. The runs below were made
with the seven SX stations and are archived under `results/archive-sx7/`.

**1 km Lassie grid** (`task lassie:grid1km`, ~35 min): the obvious objection to
Lassie's location errors is its 2 km node spacing — nearest-node assignment
alone would cost ~0.9 km horizontally and ~0.2 km in depth. Halving the
spacing (54,621 nodes, chunked stacking) changes essentially nothing:

| | 2 km baseline | 1 km variant |
|---|---|---|
| detections at 30 MAD of its own image function | 47 (threshold 71.4) | 42 (threshold 72.4) |
| recovered at ±0.5 / 1 / 3 / 5 s | 5 / 7 / 11 / 13 | 4 / 7 / 11 / 13 |
| median origin time / epicentre / depth error | 0.63 s / 2.05 km / 2.60 km | 0.63 s / 2.05 km / 2.60 km |
| mean origin time / epicentre / depth error | 1.59 s / 3.35 km / 5.44 km | 1.60 s / 3.38 km / 5.21 km |
| matched depth nodes | 0 km ×5, 10 ×1, 12 ×6, 18 ×1 | 1 km ×5, 11 ×1, 12 ×6, 19 ×1 |
| within one node of the surface | 34 of 47 | 29 of 42 |

The same five events still go shallow with a ~2.5 s late origin time and the
same seven go to 11–12 km, on a grid that now has nodes at 9 and 10 km. The
epicentre error does not move either. Lassie's errors on this array are a
property of its characteristic functions and the one-sided geometry, not of
its grid. (The finer grid also halves Lassie's travel-time interpolation
tolerance, which is tied to the node spacing, so this run is not *only* a
resolution change; it is nonetheless the closest stock Lassie gets to Qseek's
312 m octree.)

## Nine stations and station terms

Everything above was measured with the seven SX stations. This section uses
all nine open stations and adds the source-specific station terms (SSST)
that neither detector has on its own.

### Nine-station baseline

`task all` with CZ.NKC and GQ.LNDWU staged, same operating points as before
(Lassie at 30 MAD of its own image function, Qseek at its `MAD` default):

| | Lassie, 7 SX (`sx7`) | Lassie, 9 stations | Qseek, 7 SX (`sx7`) | Qseek, 9 stations |
|---|---|---|---|---|
| detections (of which supported) | 47 (10) | 38 (16) | 1105 (109) | 1071 (130) |
| Lassie threshold (30 MAD) | 71.4 | 90.9 | | |
| recovered at ±0.5 / 1 / 2 / 3 / 5 s | 5 / 7 / 7 / 11 / 13 | 9 / 10 / 10 / 12 / 13 | 11 / 13 / 13 / 13 / 13 | 11 / 13 / 13 / 13 / 13 |
| median origin time / epicentre / depth error | 0.63 s / 2.05 km / 2.60 km | 0.40 s / 2.11 km / 2.2 km | 0.043 s / 0.96 km / 0.09 km | 0.063 s / 0.81 km / 0.10 km |
| mean origin time / epicentre / depth error | 1.59 s / 3.35 km / 5.44 km | 0.90 s / 2.38 km / 3.47 km | 0.18 s / 1.21 km / 0.22 km | 0.18 s / 0.94 km / 0.15 km |
| mean offset north / east vs WBNET events | +1.22 / +2.30 km | +1.22 / +1.75 km | +0.75 / +0.48 km | +0.32 / +0.56 km |

Two stations south of the source did what the geometry argument predicted.
Lassie's origin-time error tightened and its depth mode moved from the surface
to the 12 km node: 10 of its 13 matches now sit 1.8–2.6 km too deep and the
other three at the 2 km node, 8 km too shallow. Twelve of its thirteen
matches fall on one node 2.1 km north-east of the cluster, the thirteenth on
the next node east. Qseek's epicentre error fell from 0.96 to 0.81 km; against
the WBNET events its mean offset went from +0.75 km north / +0.48 km east to
+0.32 / +0.56 km — the north component shrank, the east did not, the vector
from 0.89 to 0.64 km. Adding two well-placed stations changed more than any
threshold or grid variant above.

### Source-specific station terms

Both detectors shift by Cake travel times through one 1D model, so whatever
that model gets wrong along a particular path goes straight into the stack.
Station terms are the standard remedy (static terms per station, or
source-specific ones that vary with the source position; see
[SCOTER](https://github.com/nimanzik/scoter), Nooshiri et al. 2019). Qseek
ships a static per-station variant (`SimpleCorrections`, fed from its own
earlier runs); neither tool derives terms from an external catalog or makes
them source-specific, so this project does both in a first pass and feeds the
result into a second:

1. **Measure** (`task ssst:terms`, `src/lassie3/ssst.py`). For every WBNET
   event on the *other* days of the data set (185 events, all on 2024-03-21
   to -29; the evaluation day is held out, so no reference event informs
   the terms it is scored against), PhaseNet picks P and S at every station
   within ±2 s / ±3 s of the Cake arrival from the WBNET hypocentre, using the
   same weights and the same zero-phase 2–30 Hz band as the Qseek run. The
   residual is pick minus modelled arrival. Per event, the mean over all its
   picks is removed — that is what re-solving the origin time would absorb —
   and residuals beyond 6 robust standard deviations per phase are rejected,
   as in SCOTER's dynamic outlier rejection. 2945 of 3020 picks survive
   (median PhaseNet probability 0.96); 184 of the 185 events contribute.
2. **Apply** (`task ssst:lassie`, `task ssst:qseek`, tag `ssst`). At every
   search node each detector adds, per station and phase, the bicube
   distance-weighted mean residual of the reference events within 3 km of the
   node (SCOTER's weight, `(1 − (d/r)³)³`), with the static term — the plain
   mean residual per station and phase — entering as five pseudo-events, so
   nodes far from any reference event get exactly the static term and nodes
   inside the cluster get the cluster's own. SCOTER shrinks the radius over
   relocation iterations; the reference hypocentres here are fixed, so one
   pass is the whole computation. `results/ssst/eger-<day>/terms.png` shows
   the events used, the static terms, the residual distributions and the
   term field of one station.

This is SCOTER-inspired, not a reproduction of SCOTER. SCOTER relocates the
events and iterates with a shrinking radius, adds a zero pseudo-residual and
the previous term at every step, includes the target event's own residual,
and scales its outlier cutoff with a factor fitted to the data; here the
hypocentres are fixed external ones, the static term is a plain mean, the
cutoff uses the normal-distribution factor 1.4826 × MAD, and search nodes
rather than events receive the terms. The 3 km radius and the five-event
prior are choices this experiment did not optimise.

Neither tool is patched for this. Lassie takes any `Shifter` subclass in an
image-function contribution, and Qseek any `TravelTimeCorrections` subclass as
`station_corrections`; `src/lassie3/lassie_ssst.py` and
`src/lassie3/qseek_ssst.py` implement one each, and the detectors' stacking,
refinement and detection code runs exactly as in the baseline on a table with
the terms added. Both persisted run configs show the plugin
(`!lassie3.CorrectedCakePhaseShifter`, `"corrections": "SSSTCorrections"`).

Static terms learned for 2024-03-20 (seconds, observed minus modelled after
per-event demeaning; σ is the scatter of the residuals, n their count):

| station | P term (s) | n | σ (s) | S term (s) | n | σ (s) |
|---|---:|---:|---:|---:|---:|---:|
| CZ.NKC | +0.026 | 172 | 0.046 | -0.038 | 172 | 0.054 |
| GQ.LNDWU | +0.020 | 181 | 0.021 | -0.051 | 183 | 0.034 |
| SX.GUNZ | +0.095 | 170 | 0.021 | +0.097 | 183 | 0.044 |
| SX.MULD | -0.025 | 150 | 0.054 | +0.007 | 176 | 0.049 |
| SX.ROHR | -0.030 | 102 | 0.048 | -0.148 | 111 | 0.038 |
| SX.TANN | -0.077 | 180 | 0.036 | -0.109 | 181 | 0.050 |
| SX.TRIB | -0.022 | 173 | 0.025 | -0.056 | 176 | 0.067 |
| SX.WERD | -0.009 | 126 | 0.069 | -0.048 | 159 | 0.040 |
| SX.WERN | +0.126 | 168 | 0.029 | +0.169 | 182 | 0.031 |

The terms are small — ±0.17 s at most, the raw residuals average +0.035 s
(P) and −0.037 s (S), and the per-event origin-time offsets they remove
scatter by 0.19 s — which says the approximate 1D model is not far off for
this cluster. They are nonetheless well determined (standard errors of a few
milliseconds) and consistent in sign across the array: WERN and GUNZ, west and
south-west of the source, are late; TANN and ROHR early. Because 176 of the
185 training events lie in the same cluster as the evaluation day's events,
the source-specific term at the cluster is essentially the cluster's own mean
residual (the source-specific term differs from the static one by at most
0.01 s there), and the "source-specific" part only shows up at the nine
southern events, where it reaches ±0.09 s (CZ.NKC S +0.089 s and SX.MULD S
−0.092 s at the two sub-clusters; the station drawn in `terms.png`, GQ.LNDWU,
moves by ±0.03 s). With reference events spread over several zones the same
code would give genuinely position-dependent corrections.

The terms do generalise to the held-out day. Measuring the evaluation day's
own 11 WBNET events the same way (`results/ssst/eger-2024-03-20/held-out.json`,
with the picks in `held-out-picks.csv`; 177 picks) and subtracting the term at
each hypocentre reduces the RMS of the
demeaned residuals from 0.087 s to 0.051 s for P and from 0.098 s to 0.035 s
for S; the residuals correlate with the terms at 0.82 (P) and 0.93 (S). The
static terms alone achieve the same (0.051 s and 0.037 s), which is the
one-cluster situation described above. So the corrections are real; whether
a detector profits from a 0.05–0.1 s tightening of its travel times is what
the next section measures.

### Four-way comparison

Both detectors re-run with the terms (`task ssst`, tag `ssst`) at the same
operating points as without them — Lassie re-calibrated to 30 MAD of its own
image function (91.0 with terms, 90.9 without), Qseek at `MAD` — and scored
against the same 13 reference events (`lassie3 compare-ssst`,
`results/compare-ssst-eger-2024-03-20.json`; errors are medians and means over
the matched events, bias is the mean signed offset detection − reference):

| | lassie | lassie+ssst | qseek | qseek+ssst |
|---|---:|---:|---:|---:|
| detections | 38 | 38 | 1071 | 1114 |
| of which supported | 16 | 15 | 130 | 140 |
| recovered ±0.5 s | 9 | 10 | 11 | 11 |
| recovered ±1 s | 10 | 10 | 13 | 13 |
| recovered ±2 s | 10 | 10 | 13 | 13 |
| recovered ±3 s | 12 | 12 | 13 | 13 |
| recovered ±5 s | 13 | 13 | 13 | 13 |
| recovered ±5 s and within 5 km | 13 | 13 | 13 | 13 |
| median origin-time error (s) | 0.395 | 0.395 | 0.063 | 0.009 |
| median epicentre error (km) | 2.11 | 1.98 | 0.81 | 0.24 |
| median depth error (km) | 2.20 | 2.20 | 0.10 | 0.10 |
| mean origin-time error (s) | 0.902 | 0.937 | 0.183 | 0.160 |
| mean epicentre error (km) | 2.38 | 2.12 | 0.94 | 0.49 |
| mean depth error (km) | 3.47 | 3.47 | 0.15 | 0.13 |
| bias north (km) | +1.51 | +1.51 | +0.62 | +0.27 |
| bias east (km) | +1.75 | +1.14 | +0.62 | +0.16 |
| bias depth (km) | -0.19 | -0.19 | +0.03 | -0.03 |
| bias origin time (s) | +0.354 | +0.408 | +0.088 | +0.142 |

![Each detector with and without station terms](results/comparison-ssst-eger-2024-03-20.png)

**Qseek gains a lot.** Its median epicentre error drops from 0.81 km to
0.24 km and the mean from 0.94 km to 0.49 km, and the gain is not a few
events pulling a median: all 13 matched events move closer to their
reference location. Against the eleven WBNET events
its mean offset shrinks from +0.32 km north / +0.56 km east to −0.02 / +0.13 km
(`review --tag ssst`): the north-east displacement that every run so far
showed is systematic relative to the WBNET locations, and the terms absorb it.
What they absorb — 1D-model error along these paths, a systematic PhaseNet
timing offset against Cake, or a location convention of the WBNET catalog
itself — this experiment cannot separate: it shows that empirical corrections
remove the misfit against WBNET, not what caused it. Origin times
tighten (median 0.063 s → 0.009 s) and the semblance of the matched events
rises from 1.02–1.51 to 1.24–1.89, i.e. the stacks focus better. Depth is
unchanged (median 0.10 km before and after, at the 0.10 km constant-depth
null), so depth agreement stays uninformative on this geometry. Every WBNET
event is matched within 0.08 s; the two PRU entries sit at +0.86 s and
+0.99 s, and the latter (#3, listed 31.5 s before WBNET #4 — the same
earthquake or not, the reference does not say) fell at +1.0006 s in an
earlier run of the identical configuration: Qseek's PhaseNet inference is not
bit-reproducible, and that event lives on the ±1 s boundary. The catalog grows
(1071 → 1114 detections, 130 → 140 pick-supported), which is what sharper
stacks do to a MAD threshold and is not a validated gain.

**Lassie gains little.** Its median epicentre error moves from 2.11 km to
1.98 km and the east offset from +1.75 km to +1.14 km — four matches (events
3, 5, 7 and 8) move to another node, the other nine stay where they were —
while its
origin-time and depth errors do not change and the same three events still go
to the 2 km node. A 0.1 s correction shifts an arrival by roughly 0.6 km at
crustal velocities, below a 2 km node spacing. These corrections do not touch
Lassie's depth error at all, which fits its being a characteristic-function
and geometry problem rather than a travel-time one — the reading the 1 km
grid variant also supports — though a differently derived correction could
still behave differently.

Caveats that bound the claim: the terms were learned from one cluster and
evaluated on events in that cluster, so this shows that station terms fix
Qseek's location bias *where the reference events are*; PhaseNet is both
Qseek's characteristic function and the picker behind the terms, so any
systematic PhaseNet pick bias is corrected for Qseek and only partly for
Lassie's STA/LTA onset; the static terms alone reproduce the held-out gain,
so this shows the value of station terms on this cluster, not of
source-specific over static ones; Lassie's threshold is re-calibrated by the
same rule in both of its runs, which keeps the rule equal, not the false-alarm
rate; and the evaluation day, although held out of the terms, is one day with
thirteen events.

## PhaseNet inside Lassie

The comparisons above change two things at once: Qseek has another
characteristic function (PhaseNet instead of STA/LTA and wave packets) *and*
another search (a refining octree with interpolation instead of a fixed grid).
`--lassie-cf phasenet` separates them by stacking PhaseNet's P and S
probabilities in Lassie's own grid search; `--lassie-cf combined` stacks them
together with Lassie's original functions. `src/lassie3/lassie_phasenet.py` is
an `IFC` subclass, one of Lassie's extension points, so Lassie itself stays
unmodified. PhaseNet runs as in the Qseek setup (weights `original`, zero-phase
2–30 Hz band-pass, 1500 samples overlap) with equal weights for P and S.
Everything else is the nine-station baseline.

`scripts/check_phasenet_timing.py` compares the stacked traces with the 177
held-out picks that `ssst-terms` made through separate code: median offset
0.000 s, 95 % within 0.02 s for both phases.

### How it is judged

- **Accuracy** against the 13 ISC events, as everywhere else in this README.
- **False alarms** on a time-shifted day. `scripts/shift_stations.py` rolls
  each station's waveforms round the day by its own offset (up to 20 h), which
  keeps the noise and the single-station signals but destroys the coherence
  between stations. What a method still reports there is false. This matters
  because the catalog cannot say whether a detection outside its 13 events is
  real.
- **Thresholds.** Each Lassie setup is run once at a low threshold;
  `lassie3.redetect` then repeats Lassie's peak search on the saved image
  function at every level needed. Filtering the low-threshold catalog by
  strength is *not* equivalent: it gave 45 detections instead of 38 for the
  baseline. The repeated search returned exactly the detections of the
  four independent runs at higher thresholds it was checked against.
- **Weight of the combination.** PhaseNet is scaled by 22.9, the ratio of the
  two image functions' MADs, so that both have the same noise level. It was
  not tuned against the reference events.

### Detection

Thresholds that leave no detection on the shifted day:

| | detections | recovered ±1 / 5 s | weakest reference event / strongest false alarm |
|---|---:|---:|---:|
| Lassie, original | 19 | 9 / 10 | 0.95 |
| both original and PhaseNet, within 3 s, 30 MAD each | 37 | 13 / 13 | |
| Lassie, combined | 84 | 13 / 13 | 1.91 |
| Lassie, PhaseNet | 96 | 13 / 13 | 2.00 |
| Qseek | 99 | 13 / 13 | 2.23 |

At fixed settings, detections on the real day / on the shifted day:

| | 20 MAD | 30 MAD | 40 MAD | 60 MAD |
|---|---:|---:|---:|---:|
| Lassie, original | 80 / 19 | 38 / 1 | 21 / 1 | 5 / 0 |
| Lassie, PhaseNet | 307 / 583 | 146 / 45 | 108 / 5 | 74 / 0 |
| Lassie, combined | 236 / 275 | 110 / 15 | 77 / 0 | 46 / 0 |

Qseek at its default reports 1071 / 998, but its pick-supported detections
130 / 1. Most of its catalog is therefore noise, and the supported subset is
not.

PhaseNet gives Lassie about five times as many detections at no false alarm,
and all 13 reference events instead of 10. It needs a stricter threshold than
the 30 MAD used for the original functions: 40 MAD is the comparable operating
point.

### Location

Median errors against the ISC events at 40 MAD (Qseek: pick-supported):

| | recovered ±1 / 5 s | origin time | epicentre | depth | mean depth error | matched depths |
|---|---:|---:|---:|---:|---:|---|
| Lassie, original, 2 km | 10 / 11 | 0.373 s | 2.05 km | 2.20 km | 2.65 km | 2 km ×1, 12 km ×10 |
| Lassie, PhaseNet, 2 km | 13 / 13 | 0.193 s | 1.75 km | 0.20 km | 0.61 km | 8 km ×4, 10 km ×9 |
| Lassie, combined, 2 km | 13 / 13 | 0.193 s | 2.04 km | 0.20 km | 0.16 km | 10 km ×13 |
| Lassie, PhaseNet, 2 km, station terms | 11 / 13 | 0.265 s | 0.97 km | 1.80 km | 1.58 km | 8 km ×11, 10 km ×2 |
| Lassie, combined, 2 km, station terms | 11 / 13 | 0.267 s | 0.95 km | 1.80 km | 1.73 km | 8 km ×12, 10 km ×1 |
| Lassie, PhaseNet, 1 km | 13 / 13 | 0.084 s | 0.72 km | 0.20 km | 0.16 km | 10 km ×13 |
| Lassie, combined, 1 km | 13 / 13 | 0.080 s | 0.72 km | 0.20 km | 0.16 km | 10 km ×13 |
| Lassie, PhaseNet, 1 km, station terms | 13 / 13 | 0.086 s | 0.72 km | 0.20 km | 0.16 km | 10 km ×13 |
| Lassie, combined, 1 km, station terms | 13 / 13 | 0.086 s | 0.72 km | 0.20 km | 0.16 km | 10 km ×13 |
| Qseek | 13 / 13 | 0.063 s | 0.81 km | 0.10 km | 0.15 km | |
| Qseek, station terms | 13 / 13 | 0.009 s | 0.24 km | 0.10 km | 0.13 km | |

- **The depth failure came from the characteristic function.** On the same
  2 km grid, with the same stations and travel times, PhaseNet moves the
  matches from 2 and 12 km to 8 and 10 km. This answers the question the 1 km
  variant above left open.
- **With PhaseNet, the grid becomes the limit.** On the 1 km grid all 13
  events fall on one node, with and without station terms. The 0.72 km is thus
  mostly the distance from that node to the cluster and depends on where the
  grid happens to lie; it does not show that Lassie locates as well as Qseek.
- **Station terms need a finer search than Lassie's.** On the 1 km grid they
  raise the summed strength of the matched PhaseNet detections by 20 % but
  move none of them; on the 2 km grid they improve the epicentres and push
  most depths to the 8 km node. Qseek turns them into better locations, and so
  does Lassie with the refinement of the next section.
- **The combination has no advantage over PhaseNet alone.** Many reference
  events stand out more clearly (up to 4.6 times the strongest false alarm
  instead of 3.2), but the weakest does not, fewer events are detected at the
  same false alarm count, and on the 1 km grid the locations are the same.

These results rest on one day, 13 events of one cluster, one set of time
shifts and one weighting. Differences such as 96 against 99 detections mean
nothing; those between the original and the PhaseNet functions are far larger.
The false alarm runs used the 2 km grid and no station terms.

### Reproducing it

Needs `task all` and `task ssst` first. The script runs whatever is missing of
the runs above and of the next section, on the real and on the time-shifted
day, which takes roughly four hours in total on an Apple M2:

```sh
source .venv/bin/activate
bash scripts/run_methods.sh --dry-run          # only lists the commands
bash scripts/run_methods.sh
python scripts/compare_methods.py              # all tables
python scripts/plot_methods.py                 # figures; also with 1km or octree
```

An octree run is evaluated by the rule for choosing detections it was made
with, which is Lassie's own for all runs of `run_methods.sh`. To evaluate them
by the other rule (see "Events close together"), add `strongest`; the runs
themselves stay as they are. `lassie` does the opposite. The tables and the
octree figure name the rule:

```sh
python scripts/compare_methods.py strongest
python scripts/plot_methods.py octree strongest
```

For another day, prepare it with `lassie3 --day`, then give the same day to
`shift_stations.py` for the false alarm test, and to the other two scripts once
the runs are made. `run_methods.sh` covers the test day only. The tables list
the methods whose runs exist, on the real day and on the shifted one:

```sh
lassie3 --day 2024-03-21 prepare
python scripts/shift_stations.py 2024-03-21
# ... the runs of the day, with and without --results-dir results/shifted ...
python scripts/compare_methods.py 2024-03-21
python scripts/plot_methods.py octree 2024-03-21
```

Run the shifted day with the threshold of the real one (`run-lassie
--lassie-threshold`, the value is in the real run's log). On a day with many
earthquakes the shifts spread them over many more moments, which raises the
noise level. A threshold derived from it is too high, so that the octree
refines too little and false alarms are undercounted.

The shifts also separate the stations of every earthquake. Below a threshold of
2 each of them can become a false alarm of its own: of the 685 on 2020-12-22 at
a threshold of 1.4 (without station terms), at least 555 were the recording of a
clear earthquake at one station.

## Octree refinement

`--lassie-refine 250` gives Lassie the second half of Qseek's design, the
refining search, as an option (`src/lassie3/refine.py`). It is not a port of
Qseek's octree:

1. Lassie scans the volume on its fixed grid, unmodified. The characteristic
   functions it stacks are kept.
2. Wherever the scan rises above a third of the way from its median to the
   threshold, the stack is repeated for stretches of at most 2 s, first on the
   scan's nodes and then around the best ones (up to 64, those within 80 % of
   the strongest) at 1 km, 500 m and 250 m.
3. The maxima found replace the scan's. Lassie's own peak search then runs on
   the refined image function, with a threshold that still counts from the
   noise of the scan, so numbers with and without refinement are comparable.

The refinement uses exact Cake travel times. Lassie interpolates its own from
a table whose tolerance grows with the node spacing: on the 2 km grid it is
off by 0.04 s in the median and by up to 0.15 s, the same size as the station
terms (0.01 to 0.17 s).

### Checks

- Against a complete 250 m search of the whole volume (3.3 million nodes), for
  each of the three signals' 13 reference events and 40 random candidates: the
  octree reached at least 99.5 % of the true maximum in all 79 cases, and the
  exact maximum in 76, including all reference events.
- Travel times plus station terms agree with direct Cake calls to 0.7 ms.
- The scan of a run with refinement is identical to that of a run without.

### Results

Locations are median errors over the 13 ISC events at 30 MAD. False alarms are
counted on the time-shifted day (see "How it is judged" above); "contrast" is
the weakest reference event relative to the strongest false alarm.

| signal | station terms | search | detections at no false alarm | contrast | origin time | epicentre | depth |
|---|---|---|---:|---:|---:|---:|---:|
| original | – | 2 km | 19 | 0.95 | 0.395 s | 2.11 km | 2.20 km |
| original | – | octree | 20 | 0.95 | 0.315 s | 1.91 km | 2.00 km |
| original | yes | 2 km | 19 | 0.89 | 0.395 s | 1.98 km | 2.20 km |
| original | yes | octree | 19 | 0.91 | 0.233 s | 1.21 km | 1.70 km |
| PhaseNet | – | 2 km | 96 | 2.00 | 0.193 s | 1.75 km | 0.20 km |
| PhaseNet | – | 1 km | | | 0.084 s | 0.72 km | 0.20 km |
| PhaseNet | – | octree | 107 | 2.62 | 0.093 s | 0.72 km | 0.25 km |
| PhaseNet | yes | 2 km | 107 | 2.60 | 0.265 s | 0.97 km | 1.80 km |
| PhaseNet | yes | 1 km | | | 0.086 s | 0.72 km | 0.20 km |
| **PhaseNet** | **yes** | **octree** | **105** | **3.18** | **0.030 s** | **0.21 km** | **0.15 km** |
| combined | – | 2 km | 84 | 1.91 | 0.193 s | 2.04 km | 0.20 km |
| combined | – | octree | 90 | 2.16 | 0.084 s | 0.73 km | 0.25 km |
| combined | yes | 2 km | 81 | 2.09 | 0.267 s | 0.95 km | 1.80 km |
| combined | yes | octree | 91 | 2.54 | 0.029 s | 0.21 km | 0.15 km |
| Qseek | – | octree | 99 | 2.23 | 0.063 s | 0.81 km | 0.10 km |
| Qseek | yes | octree | 101 | 2.72 | 0.009 s | 0.24 km | 0.10 km |

- **With PhaseNet and station terms, Lassie locates as well as Qseek.** The two
  put each of the 13 events within 0.03 to 0.22 km of each other, although
  their searches are separate implementations.
- **Octree and station terms need each other.** Alone, the octree is no better
  than a 1 km grid, and the station terms move no event on the 1 km grid.
- **Events stand out more, but not more of them are found.** On the 2 km grid
  an event reaches about 78 % of its full PhaseNet strength, noise nearly all
  of it, so refining widens the gap between them. The number of detections at
  the same false alarm count hardly changes.
- **The original signals gain little.** They are so broad in time that the grid
  is not what limits them; three of the 13 events stay near the surface
  instead of 10 km depth.
- **The combination has no advantage over PhaseNet here either.** Its locations
  are the same and it finds fewer events.

With station terms, one event is 1.02 s from its catalog time and thus drops
out of the ±1 s count (Qseek: 0.99 s). It is one of the two from PRU instead
of WBNET, with an origin time rounded to the second.

A full day with PhaseNet, station terms and refinement took 7:45 minutes on an
Apple M2, 29 s of it for the refinement. Projected from one hour of data, a
fixed 1 km grid takes about 19 minutes and a fixed 250 m grid would take about
14 hours.

The limits stated above apply here too: one day, 13 events of one cluster and
one set of time shifts. In addition, the station terms were learned from WBNET
locations of the same cluster on other days, so part of the agreement with
WBNET is built in; that Lassie and Qseek agree with each other is not.

### A second day

2024-03-21 is a harder test, with 64 catalog events (63 from WBNET) down to
magnitude 0.0. Lassie (PhaseNet, octree, its own rule for choosing detections)
and Qseek ran with the settings of 2024-03-20 and with station terms learned
from the other days. The levels of 40
and 50 MAD were fixed before the runs. Errors are medians against the WBNET
events, and an event counts as found if it has a detection of its own within 2 s.

| | Lassie, 03-20 | Lassie, 03-21 | Qseek, 03-20 | Qseek, 03-21 |
|---|---:|---:|---:|---:|
| catalog events found | 13 / 13 | 61 / 64 | 13 / 13 | 62 / 64 |
| origin time | 0.029 s | 0.025 s | 0.005 s | 0.027 s |
| epicentre | 0.21 km | 0.23 km | 0.18 km | 0.22 km |
| depth | 0.15 km | 0.15 km | 0.06 km | 0.11 km |

The locations hold up. The events in the cluster that both report are 0.15 km
apart in the median.

Qseek reports more detections on both days, but many of them are echoes: weaker
detections within 5 s of a stronger one. Of its 549 pick-supported detections
on 2024-03-21, 100 are of this kind. Only two of these lie within 3 km of the
cluster, the others mostly 10 to 15 km away, at about half the strength. The
time-shifted day cannot reveal them, because it has no coherent events that
could cause any. So the table also counts the events in the cluster (within
3 km of 50.373° N, 12.486° E, 10.1 km depth) without echoes:

| false alarms allowed | | Lassie, 03-20 | Qseek, 03-20 | Lassie, 03-21 | Qseek, 03-21 |
|---:|---|---:|---:|---:|---:|
| 0 | all detections | 105 | 101 | 383 | 397 |
| | cluster, no echoes | 94 | 85 | 372 | 380 |
| 5 | all detections | 115 | 131 | 403 | 507 |
| | cluster, no echoes | 97 | 89 | 385 | 422 |
| 20 | all detections | 131 | 149 | 455 | 545 |
| | cluster, no echoes | 105 | 93 | 428 | 436 |

- **Neither detector is ahead on both days.** Lassie has 9 to 13 % more cluster
  events on 2024-03-20, Qseek 2 to 10 % more on 2024-03-21.
- **Lassie misses events that follow each other closely.** From the moment the
  image function rises above the threshold, its peak search takes only the
  strongest peak of the next 16.8 s. Of the 48 cluster events that only Qseek
  has on 2024-03-21 at five false alarms, 29 lie that close to a Lassie
  detection; the others are too weak for Lassie's threshold.
- **The missed catalog events:** Lassie misses one of magnitude 0.29, 9 s before
  a stronger one. Both miss one 3.4 s after another of similar size, and both
  are 2.3 s off the only PRU entry, which is probably imprecise.
- **The false alarm test is harder on a busy day.** The time shifts spread every
  earthquake over nine moments, so the shifted day is almost three times as
  noisy as the real one. It was run with the real day's threshold.

Both days show the same cluster, so another region is still untested.

### Events close together

Shortening Lassie's search time does not solve the problem of close events. At
8 s, echoes appear on 2024-03-20, and below that the search ends before the
actual maximum: at 4 s the median epicentre error of that day grows to 3.5 km.

`--lassie-peaks strongest` uses another rule. It takes the highest peak of the
day first, drops all others within 8.4 s before and after it, and continues
with the next highest. The total span is Lassie's own 16.8 s. Separate events
in the cluster, counted as above:

| false alarms allowed | | Lassie's rule | strongest first | Qseek |
|---:|---|---:|---:|---:|
| 0 | 2024-03-20 | 94 | 97 | 85 |
| | 2024-03-21 | 372 | 393 | 380 |
| 5 | 2024-03-20 | 97 | 100 | 89 |
| | 2024-03-21 | 385 | 406 | 422 |
| 20 | 2024-03-20 | 105 | 109 | 93 |
| | 2024-03-21 | 428 | 445 | 436 |

- At 50 MAD there are still no false alarms on either day, with 103 detections
  instead of 100 and 373 instead of 357.
- The median errors in origin time and epicentre stay the same to within
  0.001 s and 0.01 km. On 2024-03-21 it finds 62 of the 64 catalog events instead of 61.
- Most of the added events are real: without false alarms, 377 of the 393 on
  2024-03-21 are among Qseek's pick-supported detections (before: 361 of 375).
- Spans of 14 to 20 s give similar results. At 12 s and less, more detections
  appear outside the cluster on 2024-03-20.
- Two events less than 8.4 s apart still count as one.

Pyrocko's `Trace.peaks2` is meant to follow this rule but returns points on the
flanks of the peaks, so it is not used.

## Another source region: Oelsnitz/Triebel

In December 2020 a swarm was active south of Triebel, southwest of Oelsnitz,
about 25 km west of the sources of March 2024, while a larger one continued near
Luby. The extended Lassie and Qseek were run on two of its days with the settings
of the guide (40 MAD with the minimum of 3, `--lassie-refine 250`,
`--lassie-peaks strongest`) and nine open stations: SX.GUNZ, MULD, ROHR, TANN,
TRIB, WERD and WERN, TH.PLN and CZ.NKC. SX.TRIB is 1.6 km from the swarm.

The reference at Triebel is the manual catalog of S. Wendt, Collm observatory
(Leipzig), which used up to 17 stations, some of them not open. Neither program
used it for this table. An event counts as found when a detection of its own lies within
2 s. The station terms were learned from the WBNET events of eight other days.

| | 2020-12-22 Lassie | 2020-12-22 Qseek | 2020-12-31 Lassie | 2020-12-31 Qseek |
|---|---:|---:|---:|---:|
| Detections (Qseek: pick-supported) | 172 | 293 | 293 | 411 |
| of these within 5 s of a stronger one | 0 | 131 | 0 | 138 |
| False alarms on the time-shifted day | 5 | 2 | 14 | 2 |
| **Triebel:** manual events found | 44 of 76 | 42 of 76 | 70 of 95 | 67 of 95 |
| with ML ≥ 0 | 23 of 26 | 24 of 26 | 16 of 18 | 17 of 18 |
| Separate detections within 5 km | 45 | 42 | 68 | 65 |
| of these in the manual catalog | 43 | 40 | 67 | 65 |
| Median error, epicentre / depth [km] | 0.34 / 0.35 | 0.34 / 0.39 | 0.37 / 0.35 | 0.33 / 0.39 |
| **Luby:** WBNET events found | 40 of 42 | 42 of 42 | 48 of 54 | 50 of 54 |
| Median error, epicentre / depth [km] | 0.10 / 0.10 | 0.12 / 0.13 | 0.13 / 0.10 | 0.08 / 0.06 |

- Nearly all detections at Triebel are confirmed by the manual catalog. The two
  that are missing in it on 2020-12-22 were found by both programs.
- Most of the missed events are smaller than ML -0.4. Those with ML ≥ 0 all lie
  within 7 s of a stronger event at one of the two sources.
- Some weak detections lie between the two sources. Qseek places most of them at
  or near Luby, so they are probably badly located and not a third source.
- With at most 5 false alarms, Lassie and Qseek give 167 and 168 separate events
  at the two sources on the first day. On the second, Qseek is ahead with 272 to
  252.
- Without station terms, the median depth error at Triebel on 2020-12-22 is
  0.90 km for Lassie and 1.07 km for Qseek.

**Terms from another catalog.** For 2020-12-31 the terms were also learned from
the Collm catalog, which has 185 events at Triebel on the other eight days; WBNET
has 48. Of its 261 events in the whole search volume, 186 had enough picks to be
used. The median depth error at Triebel falls to 0.25 km for Lassie and 0.20 km
for Qseek, and the number of events found stays the same to within one. At Luby
the locations then agree with the Collm catalog instead of WBNET. The two
catalogs differ there by about 0.6 km and 1 km in depth, and the terms cannot
tell which is right. These terms are made with `ssst-terms --catalog`, see
"Other days, stations and regions".

The false alarms of 2020-12-31 were counted with the terms from the Collm
catalog.

Catalog: Wendt, S. (2025), *Earthquakes in Saxony (Germany) and surroundings from
2006 up to 2023 -- onsets and locations*, Universität Leipzig,
[doi:10.25532/OPARA-771](https://doi.org/10.25532/OPARA-771), CC BY-NC-ND 4.0. It
is not part of this repository.

## A third region: the Mörsdorf swarm in the Hunsrück

A swarm has been active near Mörsdorf since 2024 (Laumann et al. 2026). The two
days with the most events in its catalog, 14 each, were run with the settings of
the guide, `--center 50.10 7.355` and nine open stations at 12 to 38 km: BQ.BGG
and NAST, LE.PYRM, BEUR, OCHT, ABH, OMED and LAGB, and 2D.DREA. The catalog was made with
Qseek and up to 55 stations and relocated with HypoDD, so it is not independent
of Qseek. The station terms were learned from it, from 67 events on the other
eleven days.

| | 2024-11-02 Lassie | 2024-11-02 Qseek | 2025-09-28 Lassie | 2025-09-28 Qseek |
|---|---:|---:|---:|---:|
| Catalogued events found | 14 of 14 | 14 of 14 | 14 of 14 | 14 of 14 |
| Further events within 5 km of the swarm | 5 | 6 | 3 | 7 |
| False alarms on the time-shifted day | 0 | 2 | 0 | 0 |
| Median error, epicentre / depth [km] | 0.13 / 0.22 | 0.10 / 0.19 | 0.15 / 0.29 | 0.11 / 0.17 |
| the same without station terms [km] | 1.97 / 0.58 | 1.96 / 0.42 | 1.98 / 0.58 | 2.14 / 0.40 |

- **The further events are real.** There are 14 in all. Their waveforms resemble
  those of catalogued events of the day (correlation 0.39 to 0.79, median of six
  stations); noise reaches at most 0.18.
- **Events close together:** Lassie misses one of them, about magnitude 0.6,
  because a stronger event came 5.6 s earlier. In this volume it keeps only the
  strongest event within about 11 s.
- **The errors show consistency, not absolute accuracy,** because the terms come
  from the same catalog. Without them, both programs place the swarm about 2 km
  southeast of it.
- **Ochtendung zone:** on 2024-11-02 Lassie also found 31 of the 32 events of the
  East Eifel catalog (Petersen et al. 2026), most of them 24.5 km north of the
  swarm. Qseek discards detections at the edge of the search volume.
- **Velocity model:** the start model of Zhang et al. (2025), Vp/Vs 1.61. The
  recordings give 1.616 ± 0.007. The Eifel model of the Qseek supplement has 1.53
  and doubles the misfit of the arrival times (0.30 instead of 0.15 s).

Sources: paper [doi:10.1785/0320260021](https://doi.org/10.1785/0320260021), its
catalog [doi:10.5281/zenodo.20037987](https://doi.org/10.5281/zenodo.20037987),
East Eifel catalog
[doi:10.5281/zenodo.21337033](https://doi.org/10.5281/zenodo.21337033), velocity
model [zenodo.org/records/14832044](https://zenodo.org/records/14832044).

## Magnitudes

Tested on six days in three source regions with `lassie3 magnitudes` and its
default settings (see the guide). The table gives own minus catalog magnitude,
median and scatter, for the events both have:

| Day | Detections | with magnitude, `iaspei` / regional scale | Catalog (common events) | `iaspei` | regional scale |
|---|---:|---:|---|---:|---:|
| 2020-12-22 | 172 | 72 / 140 | Collm (31 / 46) | -0.04 ± 0.06 | +0.34 ± 0.11 |
| | | | WBNET (44 / 49) | -0.28 ± 0.08 | -0.02 ± 0.07 |
| 2020-12-31 | 293 | 144 / 246 | Collm (56 / 77) | -0.09 ± 0.05 | +0.32 ± 0.07 |
| | | | WBNET (63 / 63) | -0.33 ± 0.15 | -0.03 ± 0.07 (calibrated) |
| 2024-03-20 | 148 | 56 / 104 | WBNET (11 / 11) | -0.25 ± 0.09 | -0.01 ± 0.09 (calibrated) |
| 2024-03-21 | 514 | 201 / 368 | WBNET (62 / 62) | -0.36 ± 0.08 | -0.05 ± 0.08 |
| 2024-11-02 | 72 | 29 / 50 | Mörsdorf (13 / 13) | -0.20 ± 0.11 | -0.22 ± 0.11 |
| 2025-09-28 | 24 | 14 / 15 | Mörsdorf (12 / 12) | -0.35 ± 0.30 | -0.37 ± 0.29 |

The regional scale is `webnet` for the first four days and `uk-short-distance` for
Mörsdorf.

- **`iaspei` reproduces the Collm magnitudes, `webnet` those of WBNET.** The two
  catalogs themselves differ by about 0.35 for the same events, so always name the
  scale with a magnitude.
- **`webnet` has a calibrated constant.** The sources at hand contradict each other
  about it. It was set to -1.92 from 2020-12-31 and 2024-03-20; the other two days
  are the independent test.
- **Mörsdorf:** the small events come out lower than in the catalog, by up to 0.8,
  the two largest of 2025-09-28 0.2 higher. The recordings support the lower values: the
  event of 2024-11-02 06:15:54 is 0.5 to 0.9 units smaller than that of 04:54:01
  at each of six stations, but the catalog gives 0.53 and 0.55. Unfiltered, such
  events hardly exceed the noise, which has probably raised their catalog values.
- **Check against Qseek's own magnitudes** (`LocalMagnitude`, switched off in the
  runs here), same events above ML 0.3 of 2020-12-31, same formulas and nearly the
  same filters: 198 station magnitudes for `webnet` differ by +0.004 in the median,
  90 % by less than 0.01 from that. 166 for `southwest-germany` differ by +0.065,
  mostly because Qseek takes half of peak-to-peak instead of the largest deflection;
  with its definition 0.006 remain. Single stations differ by up to 0.24.
- **High-pass:** 2 Hz instead of 1 Hz gives a magnitude to more events (97
  instead of 72 on 2020-12-31 with `iaspei` and a signal-to-noise ratio of 3) and
  lowers the magnitudes by 0.02 to 0.04. The largest event tested has ML 2.3.
- **Stations:** GQ.LNDWU gives magnitudes 0.5 to 0.9 too high. Its StationXML file
  contradicts itself by a factor of 1.7 (0.24 units), about which the program warns; the
  rest is unexplained. The median limits the effect, and `station_corrections` can
  remove it.
- **A magnitude does not confirm an event.** The smallest events have none, because
  fewer than three stations stand out from the noise.

Sources: IASPEI (2013),
[Summary of Magnitude Working Group recommendations](http://download.iaspei.org/commissions/CSOI/Summary_WG_recommendations_20130327.pdf);
Luckett et al. [doi:10.1093/gji/ggy484](https://doi.org/10.1093/gji/ggy484);
Butcher et al. [doi:10.1785/0120160225](https://doi.org/10.1785/0120160225);
Stange [doi:10.1007/s10950-006-9010-6](https://doi.org/10.1007/s10950-006-9010-6),
coefficients as in Qseek; Horálek et al.
[doi:10.1023/A:1022198406514](https://doi.org/10.1023/A:1022198406514).

## Second opinion

An independent adversarial review by a different model family (OpenAI
`gpt-6-astra`, via agentmux, read-only, transcript under
`~/Library/Application Support/com.romnn.agentmux/runs/20260916T201259-fb2fbd17/`)
was run on the v1 figure, the raw catalogs and this code. It confirmed the
stock-code claim (476/476 installed files match their wheel records), the
Lassie coordinate conversion, the day/station/channel equivalence, and that
chance cannot produce the recoveries. It found, and this revision fixes or
documents: the receiver-elevation mismatch; two mis-stated numbers in the
earlier review (five, not six, shallow Lassie matches; the boundary match ranks
28th, not 45th); the "everything else shared" over-claim; that 13/13 is
temporal association rather than 13 credible hypocentres; an over-counted
chance estimate; the reference composition; that the depth agreement must be
read against a constant-depth null; that a peak-count sweep contradicted the
actual run; and that "well constrained" and "mostly real" were unsupported
labels. Its verdict on v1 — useful exploratory evidence favouring Qseek, not
yet a controlled baseline — stands until the finer-grid and sweep runs below
are in.

A third round (run `20260916T215702-047ceea7`) reviewed the station-term
phase. It verified the residual sign, the Lassie table order against
`index_to_location` for all 7,436 nodes, the Qseek node coordinates for all
3,200 root nodes, that Qseek adds the delays with a plus sign, that no
detector code is monkeypatched, that the persisted configs carry the plugin
only in the tagged runs, that all four run manifests hash identical inputs,
that both Lassie thresholds recompute from the saved image functions, and
every value of the four-way table from the raw catalogs. It found, and this
revision fixes: the README's causal wording (the terms absorb whatever is
systematic against WBNET; they do not identify the velocity model as the
cause), an explicit `--train-days` list that could have re-admitted the
evaluation day (now dropped in code, and events are also filtered on their
own time), four descriptive numbers (Lassie's matches sit on two nodes, not
one; Qseek's nine-station offset shrank by 28 %, not half; four Lassie
matches move with the terms, not two; the ±0.03 s spatial variation was one
station's), the last outlier pass leaving nine events off-centre by up to
42 ms (a ≤1.7 ms effect on the terms, fixed by a final re-centring, after
which the terms were re-derived and both tagged runs redone), that the
held-out picks were not persisted, and that "neither tool ships them"
overlooked Qseek's static `SimpleCorrections`. Its verdict: the comparison is
defensible as a temporally held-out experiment on this cluster; none of the
defects overturns the Qseek improvement.

## Stock code

Lassie, Qseek and pyrocko run unmodified. Every installed `.py` file was
compared byte-for-byte against a clean checkout of the locked commit (Lassie
14/14, Qseek 115/115, pyrocko 347/347 identical), nothing in `src/lassie3`
monkeypatches them, and the C extensions are compiled from the upstream
sources. The only changes are build flags (below) and, from `doctor`, which
copy of `libomp.dylib` the compiled extensions load — linkage, not code. The
boundary de-emphasis for Lassie and the pick filter for Qseek are applied when
reading the catalogs, after both detectors have finished. The station-term
variants add code, but only through the two tools' own extension points (a
`Shifter` subclass, a `TravelTimeCorrections` subclass); the baseline runs do
not use either.

## Upstream workarounds

Five upstream problems are worked around in this project rather than patched
in the dependencies:

1. **OpenMP conflict (crashes Qseek).** Qseek's C extensions link Homebrew's
   `libomp`; PyTorch loads its own. Two OpenMP runtimes in one process segfault
   as soon as PhaseNet touches a tensor. `lassie3 doctor` repoints Qseek's
   extensions at PyTorch's copy, and `run-qseek` applies it automatically.
   **`uv sync` reverts it**, which is why `task sync` runs `doctor` after.
2. **`Search.init_rundir` calls `Path.move`**, which pathlib does not provide,
   so `--force` cannot use Qseek's own no-backup path. `run_qseek.run` removes
   the run directory itself instead.
3. **pyrocko builds its stacker single-threaded on macOS.** Its `setup.py`
   enables OpenMP only if `cc -fopenmp` compiles, which Apple clang refuses, so
   `parstack` — most of Lassie's runtime — ignored `nparallel` entirely. The
   `pyrocko` entry in `[tool.uv.extra-build-variables]` passes the Apple-clang
   spelling (`-Xpreprocessor -fopenmp`, `-lomp`) instead. Two traps inside that
   fix: a `CFLAGS` variable *replaces* the interpreter's flags on macOS, silently
   dropping `-O3` (8x slower per thread) unless they are repeated; and `uv`
   reuses a previously built wheel after the variables change, so a real
   rebuild needs `uv sync --reinstall-package pyrocko --no-cache`. `doctor`
   then repoints all twelve pyrocko extensions at PyTorch's `libomp`, the same
   way it handles Qseek's.
4. **Lassie stops at a data gap in integer waveforms.** It fills gaps with
   zeros, but joins the pieces of a channel in place as floats, which numpy
   refuses for integer samples. `prepare` therefore stores channels that come
   in several pieces as floats, with the same values. The zeros are also a step
   for a sensor with an offset, which PhaseNet can take for an onset. With
   `--lassie-cf phasenet`, gaps longer than 0.5 s are bridged by a straight
   line, and no onset is accepted within 1 s of them. Lassie's own signals
   still see the zeros. In this data set only CZ.NKC on 2024-03-21 has a gap
   (2 s); no run of 2024-03-20 is affected.
5. **Qseek hangs when a waveform file has changed since its last run.** It
   reads through Squirrel's index without checking it, and an error while
   loading never reaches the search, which waits forever. `run-qseek` refreshes
   the index of the staged files first.

Three further pins live in `pyproject.toml` with comments: `setuptools<81` for
Lassie's build, `matplotlib<3.11` for `pyrocko.gui`, and the Homebrew libomp
include/lib paths Qseek needs at build time (Apple-Silicon-specific).
