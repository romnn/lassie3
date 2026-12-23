"""Octree refinement of Lassie's grid search around every candidate.

Lassie's own search stays as it is and scans the whole volume on its fixed
grid. Wherever the scanned image function comes near the detection threshold,
this module repeats the stack with exact travel times and halves the node
spacing around the best nodes until it reaches the requested spacing. The
maxima it finds replace the scanned ones, giving a refined image function in
Lassie's own format, on which Lassie's own peak search decides what is a
detection.

Two approximations of the scan are removed on the way: the node spacing, and
the tolerance of Lassie's interpolated travel times, which grows with the node
spacing and reaches 0.15 s on the 2 km grid.
"""

from __future__ import annotations

import hashlib
import json
import logging
import multiprocessing
import os
import re
from pathlib import Path

import numpy as np
from lassie import geo
from lassie import grid as lassie_grid
from pyrocko import cake, io
from pyrocko import orthodrome as od
from pyrocko.parstack import parstack

from lassie3.lassie_ssst import CorrectedCakePhaseShifter
from lassie3.ssst import StationTerms

logger = logging.getLogger(__name__)

#: Refine where the scan rises above this share of the way from its median to
#: the threshold. The scan reaches only about three quarters of an event's
#: strength on a 2 km grid, so candidates have to be taken well below it.
CANDIDATE_LEVEL = 1.0 / 3.0

#: Seconds added on both sides of a candidate: its peak moves when its
#: location does.
MARGIN = 1.0

#: Candidates are refined in pieces of at most this many seconds, each with its
#: own choice of nodes, so that a weak event next to a strong one gets its own.
PIECE = 2.0

#: Nodes within this share of the way from the median to the best node are
#: split, but at most `MAX_SPLITS` of them, strongest first.
SPLIT_LEVEL = 0.8
MAX_SPLITS = 64

#: Node spacing in metres of the exact travel-time table, interpolated
#: linearly in between. The error of that is a few milliseconds.
TABLE_STEP = 250.0

NEIGHBOURS = np.array(np.meshgrid(*[(-1, 0, 1)] * 3, indexing="ij")).reshape(3, -1).T


class Recording:
    """The characteristic functions of a scan, kept on disk per time window.

    They are the expensive part of a run with PhaseNet, and the refinement
    needs exactly what the scan stacked.
    """

    def __init__(self, directory: Path):
        self.directory = directory
        self._windows: dict = {}
        self._loaded: tuple | None = None

    def attach(self, contributions) -> None:
        """Save whatever the contributions return to Lassie from now on."""
        self.directory.mkdir(parents=True, exist_ok=True)
        for contribution in contributions:
            contribution.preprocess = self._recorder(contribution.name, contribution.preprocess)

    def _recorder(self, name: str, preprocess):
        def record(trs, wmin, wmax, tpad_new, deltat_cf):
            dataset = preprocess(trs, wmin, wmax, tpad_new, deltat_cf)
            if dataset:
                np.savez(
                    self.directory / f"{name}.{wmin:.3f}.{wmax:.3f}.npz",
                    stations=np.array([".".join(nsl) for nsl, _ in dataset]),
                    tmin=np.array([tr.tmin for _, tr in dataset]),
                    **{f"cf{i}": tr.ydata.astype(np.float32) for i, (_, tr) in enumerate(dataset)},
                )
            return dataset

        return record

    def load(self, tmin: float, tmax: float) -> dict:
        """Contributions of the window that covers `tmin` to `tmax` with the most room."""
        if not self._windows:
            for path in self.directory.glob("*.npz"):
                name, start, end = re.fullmatch(r"(.+?)\.(\d+\.\d+)\.(\d+\.\d+)\.npz", path.name).groups()
                self._windows.setdefault((float(start), float(end)), {})[name] = path
        windows = self._windows
        room = {window: min(tmin - window[0], window[1] - tmax) for window in windows}
        window = max(room, key=room.get, default=None)
        if window is None or room[window] < 0.0:
            raise RuntimeError(f"no recorded characteristic functions for {tmin:.1f} to {tmax:.1f}")
        if self._loaded is None or self._loaded[0] != window:
            contributions = {}
            for name, path in windows[window].items():
                with np.load(path) as saved:
                    contributions[name] = [
                        (str(station), float(start), saved[f"cf{i}"].astype(float))
                        for i, (station, start) in enumerate(zip(saved["stations"], saved["tmin"]))
                    ]
            self._loaded = (window, contributions)
        return self._loaded[1]


class TravelTimes:
    """Exact Cake first arrivals plus station terms, for any node of the fine grid.

    Rows are computed when first asked for: the fine grid has millions of
    nodes, of which a day's candidates touch a part.
    """

    def __init__(self, config, fine: lassie_grid.Carthesian3DGrid):
        self.fine = fine
        self.receivers = config.receivers
        self.stations = [".".join(receiver.codes) for receiver in self.receivers]
        self.north, self.east = geo.points_coords(self.receivers, system=("ne", fine.lat, fine.lon))
        self._tables: dict = {}
        self._phases: dict = {}
        for contribution in config.image_function_contributions:
            shifter = contribution.shifter
            phase_id = re.fullmatch(r"\{stored:(\w+)\}", str(shifter.timing)).group(1)
            terms_path = getattr(shifter, "terms_path", None)
            if terms_path and not isinstance(shifter, CorrectedCakePhaseShifter):
                raise TypeError(f"cannot refine with travel times of {type(shifter).__name__}")
            key = (phase_id, terms_path)
            self._phases[contribution.name] = key
            if key not in self._tables:
                if not hasattr(shifter, "_earthmodels"):  # set up already when Lassie just ran
                    shifter.setup(config)
                definition = next(p for p in config.tabulated_phases if p.id == phase_id)
                self._tables[key] = {
                    "exact": self._exact(shifter, definition),
                    "terms": StationTerms.load(terms_path) if terms_path else None,
                    "phase": phase_id.upper(),
                    "known": np.zeros(fine.size(), dtype=bool),
                    "times": np.zeros((fine.size(), len(self.receivers)), dtype=np.float32),
                }

    def get(self, contribution: str, nodes: np.ndarray) -> np.ndarray:
        """Seconds from every node to every receiver; NaN where nothing arrives."""
        table = self._tables[self._phases[contribution]]
        missing = nodes[~table["known"][nodes]]
        if missing.size:
            table["times"][missing] = self._compute(table, missing)
            table["known"][missing] = True
        return table["times"][nodes]

    def _compute(self, table: dict, nodes: np.ndarray) -> np.ndarray:
        _, _, north, east, depth = self.fine.index_to_location(nodes)
        row = (depth - self.fine.zmin) / TABLE_STEP
        times = np.empty((nodes.size, len(self.receivers)))
        for i, exact in enumerate(table["exact"]):
            column = np.hypot(north - self.north[i], east - self.east[i]) / TABLE_STEP
            times[:, i] = _bilinear(exact, row, column)

        terms = table["terms"]
        if terms is not None:
            lat, lon = od.ne_to_latlon(self.fine.lat, self.fine.lon, north, east)
            near = _within_reach(terms, lat, lon, depth)
            # Beyond the reach of every event a station's term is one constant,
            # so all those nodes share the value of the first.
            asked = np.concatenate((np.flatnonzero(near), np.flatnonzero(~near)[:1]))
            for i, station in enumerate(self.stations):
                code = ".".join(station.split(".")[:2])
                values = terms.evaluate(lat[asked], lon[asked], depth[asked], code, table["phase"])
                times[:, i] += values[-1]
                times[near, i] += values[: near.sum()] - values[-1]
        return times

    def _exact(self, shifter, definition) -> np.ndarray:
        """First arrivals per receiver, depth and distance, cached next to Lassie's own tables."""
        fine = self.fine
        depths = fine.zmin + np.arange(np.ceil((fine.zmax - fine.zmin) / TABLE_STEP) + 1) * TABLE_STEP
        farthest = max(
            np.hypot(x - self.north, y - self.east).max()
            for x in (fine.xmin, fine.xmax) for y in (fine.ymin, fine.ymax)
        )
        distances = np.arange(np.ceil(farthest / TABLE_STEP) + 2) * TABLE_STEP
        earthmodel = shifter.get_earthmodel()

        digest = hashlib.sha1()
        for part in (
            *(earthmodel.profile(name) for name in ("z", "vp", "vs")), depths, distances,
            np.array([receiver.z for receiver in self.receivers], dtype=float),
        ):
            digest.update(np.asarray(part, dtype=float).tobytes())
        digest.update(definition.definition.encode())
        path = Path(shifter.ttt_path(f"exact-{digest.hexdigest()}")).with_suffix(".npy")
        if path.exists():
            return np.load(path)

        logger.info("computing exact %s travel times (once per model and station set)", definition.id)
        jobs = [
            (earthmodel, definition.phases, depth, receiver.z, distances)
            for receiver in self.receivers for depth in depths
        ]
        workers = max(1, min(6, (os.cpu_count() or 2) - 2))
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            table = np.array(pool.starmap(_first_arrivals, jobs, chunksize=9))
        table = table.reshape(len(self.receivers), depths.size, distances.size)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, table)
        return table


def _within_reach(terms: StationTerms, lat, lon, depth) -> np.ndarray:
    """Whether a node lies in the box that holds every event's radius of influence."""
    north, east = od.latlon_to_ne_numpy(terms.reference_lat, terms.reference_lon, lat, lon)
    position = np.stack((north, east, depth), axis=1)
    low = terms.events.min(axis=0) - terms.settings.radius
    high = terms.events.max(axis=0) + terms.settings.radius
    return np.all((position >= low) & (position <= high), axis=1)


def _first_arrivals(earthmodel, phases, source_depth, receiver_depth, distances) -> np.ndarray:
    times = np.full(distances.size, np.nan)
    # Cake has no ray at exactly zero distance; a metre stands in for it.
    degrees = np.maximum(distances, 1.0) * cake.m2d
    for ray in earthmodel.arrivals(degrees, phases=phases, zstart=source_depth, zstop=receiver_depth):
        i = int(np.abs(degrees - ray.x).argmin())
        times[i] = np.nanmin((times[i], ray.t))
    return times


def _bilinear(table: np.ndarray, row: np.ndarray, column: np.ndarray) -> np.ndarray:
    r = np.minimum(row.astype(int), table.shape[0] - 2)
    c = np.minimum(column.astype(int), table.shape[1] - 2)
    fr, fc = row - r, column - c
    return (
        (1 - fr) * ((1 - fc) * table[r, c] + fc * table[r, c + 1])
        + fr * ((1 - fc) * table[r + 1, c] + fc * table[r + 1, c + 1])
    )


class Octree:
    """Coarse-to-fine search of the stack for one stretch of time."""

    def __init__(self, config, recording: Recording, spacing: float, noise: float):
        self.config = config
        self.recording = recording
        self.noise = noise
        self.levels = levels(config.grid, spacing)
        self.fine = fine_grid(config.grid, spacing)
        self.travel_times = TravelTimes(config, self.fine)
        self.scan_nodes = scan_to_fine(config.grid, spacing)
        self.evaluated = 0

    def search(self, tmin: float, samples: int, deltat: float) -> tuple[np.ndarray, np.ndarray]:
        """Maximum over all evaluated nodes at each sample, and the fine-grid node it came from."""
        contributions = self.recording.load(tmin, tmin + samples * deltat)
        best = np.full(samples, -np.inf)
        best_nodes = np.zeros(samples, dtype=np.int64)

        nodes = self.scan_nodes
        for level in range(self.levels + 1):
            stack = self.stack(contributions, nodes, tmin, samples, deltat)
            strongest = stack.argmax(axis=0)
            values = stack[strongest, np.arange(samples)]
            better = values > best
            best[better], best_nodes[better] = values[better], nodes[strongest[better]]
            if level < self.levels:
                nodes = self._split(nodes, stack.max(axis=1), 2 ** (self.levels - level - 1))
        return best, best_nodes

    def _split(self, nodes: np.ndarray, strength: np.ndarray, step: int) -> np.ndarray:
        """The strongest nodes and their neighbours at half the spacing."""
        chosen = np.argsort(strength)[::-1][:MAX_SPLITS]
        best = strength[chosen[0]]
        # A stretch may lie below the median altogether; its best node still counts.
        limit = min(best, self.noise + SPLIT_LEVEL * (best - self.noise))
        chosen = chosen[strength[chosen] >= limit]
        nx, ny, nz = self.fine._shape()
        position = np.stack(np.unravel_index(nodes[chosen], (nz, ny, nx)), axis=1)
        position = (position[:, None, :] + step * NEIGHBOURS[None]).reshape(-1, 3)
        inside = np.all((position >= 0) & (position < (nz, ny, nx)), axis=1)
        return np.unique(np.ravel_multi_index(position[inside].T, (nz, ny, nx)))

    def stack(self, contributions: dict, nodes: np.ndarray, tmin: float, samples: int,
              deltat: float) -> np.ndarray:
        """Lassie's stack, as in `lassie.core.search`, for chosen nodes only."""
        self.evaluated += nodes.size
        result = np.zeros((nodes.size, samples))
        for ifc in self.config.image_function_contributions:
            dataset = contributions.get(ifc.name)
            if not dataset:
                continue
            stations = [station for station, _, _ in dataset]
            columns = [self.travel_times.stations.index(station) for station in stations]
            times = self.travel_times.get(ifc.name, nodes)[:, columns]
            ok = np.isfinite(times)
            shifts = -np.round(np.where(ok, times, 0.0) / deltat).astype(np.int32)
            weights = ok * ifc.get_weights([tuple(s.split(".")) for s in stations]) * ifc.weight
            result, _ = parstack(
                [values for _, _, values in dataset],
                np.array([round((start - tmin) / deltat) for _, start, _ in dataset], dtype=np.int32),
                shifts, weights, 0,
                offsetout=0, lengthout=samples, result=result,
                nparallel=os.cpu_count() or 1, impl="openmp",
            )
        return result


def levels(grid, spacing: float) -> int:
    """How often the scan spacing has to be halved to reach `spacing`."""
    return max(0, int(np.ceil(np.log2(grid.max_delta() / spacing) - 1e-9)))


def fine_grid(grid, spacing: float) -> lassie_grid.Carthesian3DGrid:
    """The regular grid whose nodes the octree can reach; it contains the scan's."""
    split = 2 ** levels(grid, spacing)
    nx, ny, nz = grid._shape()
    return lassie_grid.Carthesian3DGrid(
        lat=grid.lat, lon=grid.lon,
        xmin=grid.xmin, xmax=grid.xmax, ymin=grid.ymin, ymax=grid.ymax, zmin=grid.zmin, zmax=grid.zmax,
        dx=(grid.xmax - grid.xmin) / ((nx - 1) * split),
        dy=(grid.ymax - grid.ymin) / ((ny - 1) * split),
        dz=(grid.zmax - grid.zmin) / ((nz - 1) * split),
    )


def scan_to_fine(grid, spacing: float) -> np.ndarray:
    """Fine-grid index of every scan node, in the scan's order."""
    split = 2 ** levels(grid, spacing)
    nx, ny, nz = grid._shape()
    fx, fy, fz = fine_grid(grid, spacing)._shape()
    position = np.unravel_index(np.arange(nx * ny * nz), (nz, ny, nx))
    return np.ravel_multi_index([p * split for p in position], (fz, fy, fx))


def candidate_pieces(values: np.ndarray, level: float, deltat: float) -> list[tuple[int, int]]:
    """Stretches of samples around everything above `level`, cut into pieces."""
    margin, piece = round(MARGIN / deltat), round(PIECE / deltat)
    above = np.flatnonzero(values >= level)
    if above.size == 0:
        return []
    pieces = []
    for group in np.split(above, np.flatnonzero(np.diff(above) > 2 * margin) + 1):
        start, stop = max(0, group[0] - margin), min(values.size, group[-1] + margin + 1)
        edges = np.linspace(start, stop, int(np.ceil((stop - start) / piece)) + 1).round().astype(int)
        pieces.extend(zip(edges[:-1], edges[1:]))
    return pieces


def refine(config, rundir: Path, recording: Recording, spacing: float,
           median: float, threshold: float) -> Path:
    """Write the refined image function of the scan in `rundir` to `rundir/refined`."""
    out = rundir / "refined"
    out.mkdir(exist_ok=True)
    octree = Octree(config, recording, spacing, noise=median)
    level = median + CANDIDATE_LEVEL * (threshold - median)
    logger.info("refining to %.0f m wherever the scan exceeds %.2f", octree.fine.max_delta(), level)

    pieces = 0
    for path in sorted(rundir.glob("ifm/*.mseed")):
        traces = {tr.location: tr for tr in io.load(str(path))}
        values, nodes = traces[""], traces["i"]
        refined = values.ydata.astype(float)
        refined_nodes = octree.scan_nodes[nodes.ydata]
        for start, stop in candidate_pieces(values.ydata, level, values.deltat):
            refined[start:stop], refined_nodes[start:stop] = octree.search(
                values.tmin + start * values.deltat, stop - start, values.deltat
            )
            pieces += 1
        values.set_ydata(refined)
        nodes.set_ydata(refined_nodes.astype(np.int32))
        io.save([values, nodes], str(out / path.name))

    (out / "refinement.json").write_text(json.dumps({
        "spacing_m": spacing,
        "candidate_level": level,
        "pieces": pieces,
        "nodes_evaluated": int(octree.evaluated),
    }, indent=2))
    logger.info("refined %d stretches, %d nodes in total", pieces, octree.evaluated)
    return out
