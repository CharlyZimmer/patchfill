"""Multi-modal patch sampling for data cubes on different (nested) grids and time steps.

Each modality keeps its native grid and time step. Samples are spatial tiles (in degrees)
x time windows (in days). Per modality, a sample holds the frames whose time interval
overlaps the window. Each frame is described by its midpoint and its full length (days,
relative to the window start, not clipped to the window: a frame that starts before the
window has a midpoint closer to or below 0).

Nothing here is specific to one dataset: inputs are already opened and cleaned
``xr.Dataset``s with dims ``(time, lat, lon)``, regular cell-centred grids, lat
descending and lon ascending. Requirements:

- every grid resolution divides ``tile_deg`` and ``tile_stride_deg``
- the grids share their outer edges (e.g. 90 deg N / 180 deg W), so tiles nest exactly

Output: one HDF5 file with a group per split, and per split a group per modality::

    {split}/{modality}/data          (N, F, C, H, W) float32, NaN = gap
    {split}/{modality}/t_mid         (N, F) float32, frame midpoint in days since window start
                                     (start + t_len / 2, not clipped; may be < 0 or > window)
    {split}/{modality}/t_len         (N, F) float32, full frame length in days (not clipped)
    {split}/{modality}/frame_valid   (N, F) bool, False = padding
    {split}/{modality}/gap_mask      (N, F, H, W) bool, synthetic gaps (val/test, targets only)
    {split}/{modality}/<classes>     (N, F, H, W) uint8, per-pixel classes of the modality (optional,
                                     e.g. ``gap_type``; padding frames are 0)
    {split}/static/land_mask_{grid}  (N, H, W) bool
    {split}/meta/...                 per-sample position, date, valid fractions, target flags

Root attrs: ``config`` (JSON) and ``stats`` (JSON, per-variable min/max/mean/std of
the train split, computed over valid land pixels).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import h5py
import numpy as np
import tqdm
import xarray as xr

from patchfill.dataset_building import block_uniform
from patchfill.preprocessing import land_mask

SPLITS = ("train", "val", "test")


# ----------------------------------------------------------------------------- specs

@dataclass
class ModalitySpec:
    """One input modality (one or more variables sharing a grid, time axis and gap mask).

    Args:
        name: group name in the output file.
        ds: dataset with dims (time, lat, lon) containing ``vars``.
        vars: variable names, stacked as channels in the given order.
        role: ``"target"`` (gap fraction filter, synthetic val/test gaps) or ``"context"``.
        t_len: days covered by each time stamp (len == ds.sizes['time']). Default: the
            distance to the next stamp, and the median distance for the last stamp.
        classes: optional uint8 array (time, lat, lon) on the same axes as ``ds`` with a class
            per pixel and time step (e.g. gap types). Stored next to the data, not used for
            filtering.
        classes_name: name of the class dataset in the output file.
    """
    name: str
    ds: xr.Dataset
    vars: List[str]
    role: str = "target"
    t_len: Optional[np.ndarray] = None
    classes: Optional[xr.DataArray] = None
    classes_name: str = "gap_type"

    # derived in __post_init__
    res: float = field(init=False)
    lat_edge: float = field(init=False)
    lon_edge: float = field(init=False)
    day: np.ndarray = field(init=False)

    def __post_init__(self):
        if self.role not in ("target", "context"):
            raise ValueError(f"role must be 'target' or 'context', got {self.role!r}")
        lat = self.ds["lat"].values
        lon = self.ds["lon"].values
        if not (lat[0] > lat[-1] and lon[0] < lon[-1]):
            raise ValueError(f"{self.name}: expected descending lat and ascending lon")
        self.res = float(round(abs(lat[1] - lat[0]), 6))
        if not math.isclose(abs(lon[1] - lon[0]), self.res, rel_tol=1e-4):
            raise ValueError(f"{self.name}: lat and lon resolution differ")
        self.lat_edge = float(round(lat[0] + self.res / 2, 6))
        self.lon_edge = float(round(lon[0] - self.res / 2, 6))
        self.day = self.ds["time"].values.astype("datetime64[D]")
        if self.t_len is None:
            d = np.diff(self.day).astype(int)
            last = int(np.median(d)) if len(d) else 1
            self.t_len = np.append(d, last)
        self.t_len = np.asarray(self.t_len, dtype=int)
        if len(self.t_len) != len(self.day):
            raise ValueError(f"{self.name}: t_len has wrong length")
        if self.classes is not None:
            c = self.classes
            if c.dims != ("time", "lat", "lon") or c.dtype != np.uint8:
                raise ValueError(f"{self.name}: classes must be uint8 with dims (time, lat, lon)")
            same = (c.sizes["time"] == len(self.day)
                    and np.array_equal(c["time"].values.astype("datetime64[D]"), self.day)
                    and c.sizes["lat"] == len(lat) and np.allclose(c["lat"].values, lat)
                    and c.sizes["lon"] == len(lon) and np.allclose(c["lon"].values, lon))
            if not same:
                raise ValueError(f"{self.name}: classes are not on the axes of ds")

    @property
    def grid(self) -> str:
        return f"{self.res:g}deg"

    @property
    def is_target(self) -> bool:
        return self.role == "target"

    def pixels(self, deg: float) -> int:
        n = deg / self.res
        if not math.isclose(n, round(n), abs_tol=1e-6):
            raise ValueError(f"{self.name}: {deg} deg is not a multiple of {self.res} deg")
        return int(round(n))

    def lat_index(self, lat_top: float) -> int:
        return int(round((self.lat_edge - lat_top) / self.res))

    def lon_index(self, lon_left: float) -> int:
        return int(round((lon_left - self.lon_edge) / self.res))


@dataclass
class BuildConfig:
    tile_deg: float = 8.0
    tile_stride_deg: float = 4.0
    window_days: int = 30
    window_stride_days: int = 15
    max_gap_portion: float = 0.8
    min_land_frac: float = 0.1
    split_block_deg: float = 16.0
    split_fractions: Sequence[float] = (0.7, 0.15, 0.15)
    donor_min_gap: float = 0.05
    donor_max_gap: float = 0.85
    start: Optional[str] = None   # first day (inclusive), default: latest modality start
    end: Optional[str] = None     # last day (inclusive), default: earliest modality end
    lat_range: Optional[Sequence[float]] = None  # (south, north) edges of the tiled area
    time_block_days: int = 400
    seed: int = 0
    batch_size: int = 64
    compression: Optional[str] = "gzip"


# ----------------------------------------------------------------------------- time

def window_frames(spec: ModalitySpec, w0: np.datetime64, window_days: int):
    """Frames of ``spec`` overlapping [w0, w0 + window_days).

    Returns (indices, t_mid, t_len): frame midpoint relative to w0 and full frame length
    (in days, not clipped to the window). Day d covers [d, d + 1), so a one-day frame on
    the window's first day has t_mid = 0.5.
    """
    start = (spec.day - w0).astype(int)
    end = start + spec.t_len
    idx = np.nonzero((start < window_days) & (end > 0))[0]
    t_len = spec.t_len[idx].astype(np.float32)
    t_mid = start[idx].astype(np.float32) + t_len / 2
    return idx, t_mid, t_len


def max_frames(spec: ModalitySpec, window_days: int) -> int:
    """Largest number of frames any window of ``window_days`` can overlap."""
    start = (spec.day - spec.day[0]).astype(int)
    end = start + spec.t_len
    best = 0
    for w0 in range(int(start[0]) - window_days, int(end[-1]) + 1):
        n = int(np.count_nonzero((start < w0 + window_days) & (end > w0)))
        best = max(best, n)
    return best


def window_starts(t0: np.datetime64, t1: np.datetime64, cfg: BuildConfig,
                  rng: np.random.Generator) -> List[np.datetime64]:
    """Window starts every ``window_stride_days`` with a random offset in [0, stride).

    Every window lies inside [t0, t1] (t1 inclusive).
    """
    last = t1 - np.timedelta64(cfg.window_days - 1, "D")
    out = []
    k = t0
    while k <= last:
        jitter = int(rng.integers(0, cfg.window_stride_days))
        w0 = min(k + np.timedelta64(jitter, "D"), last)
        out.append(w0)
        k = k + np.timedelta64(cfg.window_stride_days, "D")
    return out


def default_period(specs: Sequence[ModalitySpec]):
    """Intersection of the modalities' time coverage (first and last covered day)."""
    t0 = max(s.day[0] for s in specs)
    t1 = min(s.day[-1] + np.timedelta64(int(s.t_len[-1]) - 1, "D") for s in specs)
    return t0, t1


# ----------------------------------------------------------------------------- split

def tile_split(lat_top: float, lon_left: float, cfg: BuildConfig) -> Optional[str]:
    """Split of a tile from the spatial blocks it touches; None if they disagree.

    Blocks are ``split_block_deg`` wide, starting at 90 N / 180 W. A tile crossing a
    block border is only kept if all touched blocks share the split, so no pixel is in
    two splits.
    """
    b = cfg.split_block_deg
    eps = 1e-6
    rows = range(int((90 - lat_top) // b), int((90 - (lat_top - cfg.tile_deg) - eps) // b) + 1)
    cols = range(int((lon_left + 180) // b), int((lon_left + cfg.tile_deg + 180 - eps) // b) + 1)
    splits = {block_split((r, c), cfg) for r in rows for c in cols}
    return splits.pop() if len(splits) == 1 else None


def block_split(block_id, cfg: BuildConfig) -> str:
    u = block_uniform(block_id, cfg.seed)
    edges = np.cumsum(cfg.split_fractions) / np.sum(cfg.split_fractions)
    return SPLITS[int(np.searchsorted(edges, u, side="right"))]


# ----------------------------------------------------------------------------- gaps

def gap_fraction(data: np.ndarray, land: np.ndarray) -> float:
    """NaN fraction over land pixels and all frames; data (F, C, H, W), land (H, W)."""
    if data.shape[0] == 0 or not land.any():
        return 1.0
    nan = np.isnan(data).any(axis=1)          # (F, H, W)
    return float(nan[:, land].mean())


def donor_gap_mask(band: np.ndarray, offset: int, spec: ModalitySpec,
                   w0: np.datetime64, idx: np.ndarray, sl: slice, land: np.ndarray,
                   cfg: BuildConfig, rng: np.random.Generator,
                   t_lo: np.datetime64, t_hi: np.datetime64):
    """Synthetic gap mask for one target modality of one sample.

    The donor is the gap pattern of the same tile in a window that doesn't overlap the
    sample window, with a gap fraction in [donor_min_gap, donor_max_gap]. Frames are
    matched by index. Only observed land pixels are hidden. Fallback when no donor
    exists: hide 1-2 whole frames that have observations.

    Returns (mask (F, H, W) bool, used_fallback).
    """
    sample = band_frames(band, offset, spec, idx)[..., sl]     # (F, C, H, W)
    observed = ~np.isnan(sample).any(axis=1) & land               # (F, H, W)
    n_f = sample.shape[0]
    W = cfg.window_days

    candidates = []
    d = t_lo
    last = t_hi - np.timedelta64(W - 1, "D")
    while d <= last:
        if d + np.timedelta64(W, "D") <= w0 or d >= w0 + np.timedelta64(W, "D"):
            candidates.append(d)
        d = d + np.timedelta64(1, "D")
    rng.shuffle(candidates)
    for d in candidates:
        didx, _, _ = window_frames(spec, d, W)
        if len(didx) == 0:
            continue
        donor = band_frames(band, offset, spec, didx)[..., sl]
        frac = gap_fraction(donor, land)
        if not (cfg.donor_min_gap <= frac <= cfg.donor_max_gap):
            continue
        dnan = np.isnan(donor).any(axis=1)
        mask = np.zeros_like(observed)
        k = min(n_f, dnan.shape[0])
        mask[:k] = dnan[:k] & observed[:k]
        if mask.any():
            return mask, False

    mask = np.zeros_like(observed)
    frames = np.nonzero(observed.any(axis=(1, 2)))[0]
    if len(frames) > 1:  # keep at least one observed frame
        n_hide = int(rng.integers(1, min(2, len(frames) - 1) + 1))
        for f in rng.choice(frames, size=n_hide, replace=False):
            mask[f] = observed[f]
    return mask, True


# ----------------------------------------------------------------------------- data access

def load_band(spec: ModalitySpec, lat_top: float, tile_deg: float,
              t_lo: np.datetime64, t_hi: np.datetime64):
    """Load all frames overlapping [t_lo, t_hi] for one latitude band of a modality.

    Returns (band (T, C, H, W_full) float32, frame indices of the band, land mask (H, W_full),
    class band (T, H, W_full) uint8 or None). Pixels off land are set to NaN.
    """
    start = spec.day
    end = spec.day + spec.t_len.astype("timedelta64[D]")
    tsel = np.nonzero((start <= t_hi) & (end > t_lo))[0]
    i0 = spec.lat_index(lat_top)
    h = spec.pixels(tile_deg)
    sub = spec.ds[spec.vars].isel(time=tsel, lat=slice(i0, i0 + h))
    band = np.stack([sub[v].values.astype(np.float32) for v in spec.vars], axis=1)
    land = land_mask(sub["lat"].values, sub["lon"].values)
    band[:, :, ~land] = np.nan
    cls = None
    if spec.classes is not None:
        cls = spec.classes.isel(time=tsel, lat=slice(i0, i0 + h)).values
    return band, tsel, land, cls


def band_frames(band, offset: int, spec: ModalitySpec, idx: np.ndarray) -> np.ndarray:
    """Select global frame indices ``idx`` from a band whose first frame has index ``offset``."""
    return band[idx - offset]


# ----------------------------------------------------------------------------- writer

class SplitWriter:
    """Appends samples to one split group, inserting batches at random positions.

    Same on-the-fly shuffle as patchfill.dataset_building.append_h5, for a dict of
    datasets with arbitrary shapes.
    """

    def __init__(self, group: h5py.Group, shapes: Dict[str, tuple], dtypes: Dict[str, object],
                 rng: np.random.Generator, batch_size: int, compression: Optional[str]):
        self.rng = rng
        self.batch_size = batch_size
        self.n = 0
        self.buffer: Dict[str, list] = {k: [] for k in shapes}
        self.dsets = {}
        for key, shape in shapes.items():
            dt = dtypes[key]
            kw = {}
            if compression and len(shape) >= 2:
                kw = dict(compression=compression, shuffle=True)
            self.dsets[key] = group.create_dataset(
                key, shape=(0,) + shape, maxshape=(None,) + shape, dtype=dt,
                chunks=(1,) + shape if len(shape) >= 2 else True, **kw)

    def append(self, sample: Dict[str, np.ndarray]):
        for k in self.buffer:
            self.buffer[k].append(sample[k])
        if len(next(iter(self.buffer.values()))) >= self.batch_size:
            self.flush()

    def flush(self):
        b = len(next(iter(self.buffer.values())))
        if b == 0:
            return
        new = self.n + b
        pos = self.n if self.n <= b else int(self.rng.integers(0, self.n - b + 1))
        for k, ds in self.dsets.items():
            batch = np.asarray(self.buffer[k], dtype=ds.dtype)
            ds.resize((new,) + ds.shape[1:])
            if pos != self.n:
                ds[self.n:new] = ds[pos:pos + b]
            ds[pos:pos + b] = batch
            self.buffer[k].clear()
        self.n = new


class RunningStats:
    """Streaming min/max/mean/std per variable over valid values."""

    def __init__(self):
        self.s: Dict[str, Dict[str, float]] = {}

    def update(self, name: str, x: np.ndarray):
        x = x[np.isfinite(x)].astype(np.float64)
        if x.size == 0:
            return
        s = self.s.setdefault(name, dict(n=0, sum=0.0, sumsq=0.0, min=np.inf, max=-np.inf))
        s["n"] += x.size
        s["sum"] += float(x.sum())
        s["sumsq"] += float((x * x).sum())
        s["min"] = min(s["min"], float(x.min()))
        s["max"] = max(s["max"], float(x.max()))

    def result(self) -> Dict[str, Dict[str, float]]:
        out = {}
        for k, s in self.s.items():
            mean = s["sum"] / s["n"]
            var = max(s["sumsq"] / s["n"] - mean ** 2, 0.0)
            out[k] = dict(count=int(s["n"]), min=s["min"], max=s["max"], mean=mean, std=var ** 0.5)
        return out


# ----------------------------------------------------------------------------- builder

def build_multimodal_dataset(specs: Sequence[ModalitySpec], out_path: str, cfg: BuildConfig,
                             extra_attrs: Optional[dict] = None) -> Dict[str, object]:
    """Sample tiles x windows from all modalities and write them to ``out_path`` (HDF5).

    Filters per sample:
      - land fraction of the tile (coarsest grid) >= min_land_frac
      - per target modality: gap fraction over land pixels and all frames of the window
        <= max_gap_portion. The sample is kept if at least one target passes. Targets
        that fail stay in the sample as context (``is_target_<name>`` = False).

    Returns a summary dict (sample counts, discarded counts).
    """
    names = [s.name for s in specs]
    if len(set(names)) != len(names):
        raise ValueError("modality names must be unique")
    targets = [s for s in specs if s.is_target]
    if not targets:
        raise ValueError("need at least one target modality")

    t0, t1 = default_period(specs)
    if cfg.start:
        t0 = np.datetime64(cfg.start, "D")
    if cfg.end:
        t1 = np.datetime64(cfg.end, "D")
    W = cfg.window_days

    coarse = max(specs, key=lambda s: s.res)
    south, north = cfg.lat_range if cfg.lat_range else (-90.0, 90.0)
    lat_tops = np.arange(north, south + cfg.tile_deg - 1e-9, -cfg.tile_stride_deg)
    lon_lefts = np.arange(-180.0, 180.0 - cfg.tile_deg + 1e-9, cfg.tile_stride_deg)
    for s in specs:  # validate divisibility once
        s.pixels(cfg.tile_deg), s.pixels(cfg.tile_stride_deg)

    n_frames = {s.name: max_frames(s, W) for s in specs}
    grids = sorted({(s.grid, s.pixels(cfg.tile_deg)) for s in specs})

    shapes, dtypes = {}, {}
    for s in specs:
        h = s.pixels(cfg.tile_deg)
        F, C = n_frames[s.name], len(s.vars)
        shapes[f"{s.name}/data"] = (F, C, h, h); dtypes[f"{s.name}/data"] = np.float32
        for k in ("t_mid", "t_len"):
            shapes[f"{s.name}/{k}"] = (F,); dtypes[f"{s.name}/{k}"] = np.float32
        shapes[f"{s.name}/frame_valid"] = (F,); dtypes[f"{s.name}/frame_valid"] = bool
        if s.classes is not None:
            shapes[f"{s.name}/{s.classes_name}"] = (F, h, h)
            dtypes[f"{s.name}/{s.classes_name}"] = np.uint8
    for g, h in grids:
        shapes[f"static/land_mask_{g}"] = (h, h); dtypes[f"static/land_mask_{g}"] = bool
    meta = {"meta/lat_top": np.float32, "meta/lon_left": np.float32,
            "meta/lat_center": np.float32, "meta/lon_center": np.float32,
            "meta/date0": h5py.string_dtype()}
    for s in specs:
        meta[f"meta/valid_frac_{s.name}"] = np.float32
        meta[f"meta/is_target_{s.name}"] = bool
    for k, dt in meta.items():
        shapes[k] = (); dtypes[k] = dt

    def split_shapes(split):
        sh, dt = dict(shapes), dict(dtypes)
        if split != "train":
            for s in targets:
                h = s.pixels(cfg.tile_deg)
                sh[f"{s.name}/gap_mask"] = (n_frames[s.name], h, h)
                dt[f"{s.name}/gap_mask"] = bool
        return sh, dt

    rng_shuffle = np.random.default_rng(cfg.seed)
    stats = RunningStats()
    summary = {"samples": {sp: 0 for sp in SPLITS}, "tiles_mixed_split": 0,
               "tiles_low_land": 0, "windows_no_target": 0, "donor_fallback": 0,
               "no_synthetic_gap": 0}
    class_counts = {sp: {s.name: np.zeros(256, np.int64) for s in specs if s.classes is not None}
                    for sp in SPLITS}

    with h5py.File(out_path, "w") as f:
        writers = {}
        for sp in SPLITS:
            sh, dt = split_shapes(sp)
            writers[sp] = SplitWriter(f.create_group(sp), sh, dt, rng_shuffle,
                                      cfg.batch_size, cfg.compression)

        # Time blocks bound memory for long cubes; donors are searched within a block.
        blocks = []
        b = t0
        while b <= t1:
            blocks.append(b)
            b = b + np.timedelta64(cfg.time_block_days, "D")

        for i_lat, lat_top in enumerate(tqdm.tqdm(lat_tops, desc="latitude bands")):
            # Tiles of this band: split, land fraction (coarsest grid).
            tiles = []
            land_c = land_mask(
                coarse.ds["lat"].values[coarse.lat_index(lat_top):coarse.lat_index(lat_top) + coarse.pixels(cfg.tile_deg)],
                coarse.ds["lon"].values)
            for i_lon, lon_left in enumerate(lon_lefts):
                j0 = coarse.lon_index(lon_left)
                if land_c[:, j0:j0 + coarse.pixels(cfg.tile_deg)].mean() < cfg.min_land_frac:
                    summary["tiles_low_land"] += 1
                    continue
                split = tile_split(lat_top, lon_left, cfg)
                if split is None:
                    summary["tiles_mixed_split"] += 1
                    continue
                rng = np.random.default_rng([cfg.seed, i_lat, i_lon])
                tiles.append((i_lon, lon_left, split, rng, window_starts(t0, t1, cfg, rng)))
            if not tiles:
                continue

            for bstart in blocks:
                bend = min(bstart + np.timedelta64(cfg.time_block_days, "D"), t1 + np.timedelta64(1, "D"))
                t_lo, t_hi = bstart, min(bend + np.timedelta64(W - 1, "D"), t1)
                bands = {}
                for s in specs:
                    band, tsel, land, cls = load_band(s, lat_top, cfg.tile_deg, t_lo, t_hi)
                    # band index = global frame index - tsel[0] (tsel is contiguous)
                    bands[s.name] = (band, int(tsel[0]) if len(tsel) else 0, land, cls)

                for i_lon, lon_left, split, rng, starts in tiles:
                    for w0 in starts:
                        if not (bstart <= w0 < bend):
                            continue
                        sample = _make_sample(specs, bands, w0, lat_top, lon_left, split,
                                              n_frames, cfg, rng, t_lo, t_hi, summary)
                        if sample is None:
                            summary["windows_no_target"] += 1
                            continue
                        writers[split].append(sample)
                        summary["samples"][split] += 1
                        for name, counts in class_counts[split].items():
                            spec = next(s for s in specs if s.name == name)
                            c = sample[f"{name}/{spec.classes_name}"][sample[f"{name}/frame_valid"]]
                            counts += np.bincount(c.ravel(), minlength=256)
                        if split == "train":
                            for s in specs:
                                d = sample[f"{s.name}/data"]
                                for c, v in enumerate(s.vars):
                                    stats.update(v, d[:, c])

        for w in writers.values():
            w.flush()
        if any(class_counts[sp] for sp in SPLITS):
            # pixel counts per class value over the valid frames of all samples
            summary["class_counts"] = {
                sp: {name: {int(v): int(n) for v, n in enumerate(counts) if n}
                     for name, counts in class_counts[sp].items()} for sp in SPLITS}

        attrs = {"config": cfg.__dict__ | {"split_fractions": list(cfg.split_fractions)},
                 "modalities": {s.name: {"vars": s.vars, "role": s.role, "grid": s.grid,
                                         "res_deg": s.res, "max_frames": n_frames[s.name],
                                         "classes": s.classes_name if s.classes is not None else None}
                                for s in specs},
                 "period": [str(t0), str(t1)]}
        if extra_attrs:
            attrs.update(extra_attrs)
        f.attrs["config"] = json.dumps(attrs, default=str)
        f.attrs["stats"] = json.dumps(stats.result())
        f.attrs["summary"] = json.dumps(summary)
    return summary


def _make_sample(specs, bands, w0, lat_top, lon_left, split, n_frames, cfg, rng,
                 t_lo, t_hi, summary) -> Optional[Dict[str, np.ndarray]]:
    W = cfg.window_days
    out: Dict[str, np.ndarray] = {}
    any_target = False
    pending_masks = []
    for s in specs:
        band, off, land_band, cls_band = bands[s.name]
        h = s.pixels(cfg.tile_deg)
        j0 = s.lon_index(lon_left)
        sl = slice(j0, j0 + h)
        land = land_band[:, sl]
        idx, tm, tl = window_frames(s, w0, W)
        data = band[idx - off][..., sl]
        F = n_frames[s.name]
        pad = F - len(idx)
        frac = 1.0 - gap_fraction(data, land)
        passes = s.is_target and (1.0 - frac) <= cfg.max_gap_portion
        any_target |= passes

        out[f"{s.name}/data"] = np.concatenate(
            [data, np.full((pad,) + data.shape[1:], np.nan, np.float32)], axis=0)
        out[f"{s.name}/t_mid"] = np.concatenate([tm, np.zeros(pad, np.float32)])
        out[f"{s.name}/t_len"] = np.concatenate([tl, np.zeros(pad, np.float32)])
        out[f"{s.name}/frame_valid"] = np.arange(F) < len(idx)
        if cls_band is not None:
            cls = cls_band[idx - off][..., sl]
            out[f"{s.name}/{s.classes_name}"] = np.concatenate(
                [cls, np.zeros((pad,) + cls.shape[1:], np.uint8)], axis=0)
        out[f"static/land_mask_{s.grid}"] = land
        out[f"meta/valid_frac_{s.name}"] = np.float32(frac)
        out[f"meta/is_target_{s.name}"] = passes
        if split != "train" and s.is_target:
            pending_masks.append((s, idx, sl, land, passes, band, off))

    if not any_target:
        return None

    for s, idx, sl, land, passes, band, off in pending_masks:
        F = n_frames[s.name]
        h = s.pixels(cfg.tile_deg)
        mask = np.zeros((F, h, h), bool)
        if passes:
            m, fallback = donor_gap_mask(band, off, s, w0, idx, sl, land, cfg, rng, t_lo, t_hi)
            summary["donor_fallback"] += int(fallback)
            summary["no_synthetic_gap"] += int(not m.any())
            mask[:len(idx)] = m
        out[f"{s.name}/gap_mask"] = mask

    out["meta/lat_top"] = np.float32(lat_top)
    out["meta/lon_left"] = np.float32(lon_left)
    out["meta/lat_center"] = np.float32(lat_top - cfg.tile_deg / 2)
    out["meta/lon_center"] = np.float32(lon_left + cfg.tile_deg / 2)
    out["meta/date0"] = str(w0)
    return out
