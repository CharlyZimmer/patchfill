"""Gap-filling completion for zarr-based Earth System Data Cube datasets.

Public API:
    fill_dataset(predict_fn, path, var, aux_vars, block_size, patch_overlap, norm_range, batch_size)
        one variable on one grid, the model predicts the middle frame of each patch
    fill_multimodal(predict_fn, specs, outputs, cfg)
        several modalities on nested grids and different time steps, all target modalities are
        filled in one pass (see the second half of this file)

fill_dataset:

predict_fn is a callable with signature:
    batch_np: np.ndarray  # (B, T, H, W, C) channels-last float32
    -> np.ndarray          # (B, C_out, H, W) channels-first float32

The function is model-agnostic: no torch or TF imports here.
"""

import itertools
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import tqdm
import xarray as xr
import zarr

from patchfill.multimodal import ModalitySpec, window_frames
from patchfill.preprocessing import (calculate_total_chunks, get_chunk_sizes, land_mask,
                                     reverse_normalization)


def _iter_blocks_with_padding(
    ds: xr.Dataset,
    block_size: Tuple[int, int, int],
    patch_overlap: int,
) -> Iterator[Tuple[Dict[str, np.ndarray], Dict[str, slice]]]:
    """Yield (var_blocks, write_idx) for every zarr chunk in ds.

    var_blocks maps each variable name to an ndarray of shape
        (chunk_T + 2*pad_t, chunk_H + 2*pad_s, chunk_W + 2*pad_s),
    NaN-padded at dataset boundaries so every position in the write region
    has full temporal and spatial context.

    write_idx is {'time': slice, 'lat': slice, 'lon': slice} pointing to
    the unpadded chunk region in the output zarr.
    """
    chunk_sizes = get_chunk_sizes(ds)
    dim_names = [cs[0] for cs in chunk_sizes]
    dim_chunk = {cs[0]: cs[1] for cs in chunk_sizes}
    dim_size = {d: ds.sizes[d] for d in dim_names}

    pad_t = (block_size[0] - 1) // 2
    pad_s = patch_overlap

    dim_ranges = [range(0, dim_size[d], dim_chunk[d]) for d in dim_names]

    for offsets in itertools.product(*dim_ranges):
        t0, h0, w0 = offsets

        # Canonical (unpadded) chunk boundaries
        t1 = min(t0 + dim_chunk['time'], dim_size['time'])
        h1 = min(h0 + dim_chunk['lat'],  dim_size['lat'])
        w1 = min(w0 + dim_chunk['lon'],  dim_size['lon'])

        write_idx = {
            'time': slice(t0, t1),
            'lat':  slice(h0, h1),
            'lon':  slice(w0, w1),
        }

        # Padded read boundaries (clamped to dataset)
        rt0 = max(0, t0 - pad_t);  rt1 = min(dim_size['time'], t1 + pad_t)
        rh0 = max(0, h0 - pad_s);  rh1 = min(dim_size['lat'],  h1 + pad_s)
        rw0 = max(0, w0 - pad_s);  rw1 = min(dim_size['lon'],  w1 + pad_s)

        # NaN rows to prepend/append: deficit between desired and available padding
        pre_t  = pad_t - (t0 - rt0);  post_t = pad_t - (rt1 - t1)
        pre_h  = pad_s - (h0 - rh0);  post_h = pad_s - (rh1 - h1)
        pre_w  = pad_s - (w0 - rw0);  post_w = pad_s - (rw1 - w1)

        var_blocks: Dict[str, np.ndarray] = {}

        for var_name, var in ds.data_vars.items():
            read_idx = {
                'time': slice(rt0, rt1),
                'lat':  slice(rh0, rh1),
                'lon':  slice(rw0, rw1),
            }
            arr = var.isel(
                {d: read_idx[d] for d in read_idx if d in var.sizes}
            ).values.astype(np.float32)

            def _pad(a, axis, pre, post):
                shape = list(a.shape)
                if pre > 0:
                    shape[axis] = pre
                    a = np.concatenate([np.full(shape, np.nan, dtype=np.float32), a], axis=axis)
                if post > 0:
                    shape = list(a.shape)
                    shape[axis] = post
                    a = np.concatenate([a, np.full(shape, np.nan, dtype=np.float32)], axis=axis)
                return a

            arr = _pad(arr, 0, pre_t, post_t)
            arr = _pad(arr, 1, pre_h, post_h)
            arr = _pad(arr, 2, pre_w, post_w)

            var_blocks[var_name] = arr

        yield var_blocks, write_idx


def _create_output_var(
    path: str,
    var: str,
    output_name: str = 'no_gaps.zarr',
    time_slice: Optional[slice] = None,
    preprocessed_name: str = 'preprocessed.zarr',
) -> None:
    """Copy preprocessed_name to output_name, adding an empty <var>_no_gaps variable.

    If time_slice is provided, only the matching time window is written.
    """
    ds = xr.open_zarr(path + preprocessed_name)
    if time_slice is not None:
        ds = ds.sel(time=time_slice)
    ds[var + '_no_gaps'] = ds[var].copy(deep=True)
    for v in ds.variables:
        ds[v].encoding = {}
    ds.to_zarr(path + output_name, consolidated=True, safe_chunks=False, mode='w')


def _write_predictions(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    batch: List[np.ndarray],
    indices: List[Dict[str, int]],
    zarr_chunk: np.ndarray,
    block_size: Tuple[int, int, int],
    patch_overlap: int,
) -> np.ndarray:
    """Run predict_fn on the batch, merge with originals, write to zarr_chunk."""
    batch_np = np.stack(batch, axis=0)  # (B, T, H+2*ov, W+2*ov, C)
    pred = predict_fn(batch_np)          # (B, C_out, H+2*ov, W+2*ov)

    mid = block_size[0] // 2
    s = slice(patch_overlap, -patch_overlap if patch_overlap > 0 else None)

    orig_mid = batch_np[:, mid, s, s, 0]   # (B, H, W) — LST channel of middle frame
    pred_center = pred[:, 0, s, s]         # (B, H, W) — center of prediction

    merged = pred_center.copy()
    valid = ~np.isnan(orig_mid)
    merged[valid] = orig_mid[valid]         # keep original where not NaN

    for pos, pred_2d in zip(indices, merged):
        h = min(block_size[1], zarr_chunk.shape[1] - pos['lat'])
        w = min(block_size[2], zarr_chunk.shape[2] - pos['lon'])
        zarr_chunk[
            pos['time'],
            pos['lat']:pos['lat'] + h,
            pos['lon']:pos['lon'] + w,
        ] = pred_2d[:h, :w]

    return zarr_chunk


def _fill_chunk(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    zarr_store: zarr.Group,
    var: str,
    var_data: np.ndarray,
    land_mask: np.ndarray,
    write_idx: Dict[str, slice],
    block_size: Tuple[int, int, int],
    patch_overlap: int,
    batch_size: int,
) -> None:
    """Fill all patchable positions within a single zarr chunk."""
    out_key = var + '_no_gaps'
    t0 = write_idx['time'].start;  t1 = write_idx['time'].stop
    h0 = write_idx['lat'].start;   h1 = write_idx['lat'].stop
    w0 = write_idx['lon'].start;   w1 = write_idx['lon'].stop

    zarr_chunk = zarr_store[out_key][t0:t1, h0:h1, w0:w1]

    T_padded, H_padded, W_padded, _ = var_data.shape
    mid = block_size[0] // 2
    bH = block_size[1] + 2 * patch_overlap
    bW = block_size[2] + 2 * patch_overlap
    s = slice(patch_overlap, -patch_overlap if patch_overlap > 0 else None)

    batch: List[np.ndarray] = []
    indices: List[Dict[str, int]] = []

    for t in range(0, T_padded - (block_size[0] - 1)):
        for lat in range(0, H_padded - 2 * patch_overlap, block_size[1]):
            for lon in range(0, W_padded - 2 * patch_overlap, block_size[2]):

                block = var_data[t:t + block_size[0], lat:lat + bH, lon:lon + bW]

                if block.shape[0] < block_size[0] or block.shape[1] < bH or block.shape[2] < bW:
                    continue  # undersized edge block (safety guard, rarely triggered)

                # Land mask for the unpadded middle-frame region
                lm = land_mask[t + mid, lat + patch_overlap:lat + patch_overlap + block_size[1],
                               lon + patch_overlap:lon + patch_overlap + block_size[2]]
                if not np.any(lm):
                    continue  # all ocean

                mid_vals = block[mid, s, s, 0]
                if not np.any(np.isnan(mid_vals[lm])):
                    continue  # no gaps on land in middle frame

                if np.all(np.isnan(block)):
                    continue  # entirely NaN — model has no signal

                batch.append(block)
                indices.append({'time': t, 'lat': lat, 'lon': lon})

                if len(batch) >= batch_size:
                    zarr_chunk = _write_predictions(
                        predict_fn, batch, indices, zarr_chunk, block_size, patch_overlap
                    )
                    batch = []
                    indices = []

    if batch:
        zarr_chunk = _write_predictions(
            predict_fn, batch, indices, zarr_chunk, block_size, patch_overlap
        )

    zarr_store[out_key][t0:t1, h0:h1, w0:w1] = zarr_chunk


def _reverse_normalize_inplace(
    zarr_store: zarr.Group,
    var: str,
    norm_range: Tuple[float, float],
    batch_size: int = 10,
) -> None:
    print(f'Denormalizing {var} ...')
    n = zarr_store[var].shape[0]
    for start in tqdm.tqdm(range(0, n, batch_size)):
        end = min(start + batch_size, n)
        zarr_store[var][start:end] = reverse_normalization(zarr_store[var][start:end], norm_range)


def _apply_land_mask_inplace(
    zarr_store: zarr.Group,
    var: str,
    batch_size: int = 10,
) -> None:
    print('Applying land mask ...')
    n = zarr_store[var].shape[0]
    for start in tqdm.tqdm(range(0, n, batch_size)):
        end = min(start + batch_size, n)
        zarr_store[var][start:end] = np.where(
            zarr_store['land_mask'][start:end],
            zarr_store[var][start:end],
            np.nan,
        )


def fill_dataset(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    path: str,
    var: str,
    aux_vars: List[Dict],
    block_size: Tuple[int, int, int],
    patch_overlap: int,
    norm_range: Optional[Tuple[float, float]],
    batch_size: int = 32,
    output_name: str = 'no_gaps.zarr',
    time_slice: Optional[slice] = None,
    preprocessed_name: str = 'preprocessed.zarr',
) -> None:
    """Fill gaps in the preprocessed zarr and write results to output_name.

    Steps:
      1. Create output_name with a <var>_no_gaps variable (copy of <var>).
         If time_slice is provided, only that time window is written.
      2. Iterate chunks; for each, collect gappy patches, call predict_fn,
         merge predictions with original data, write back.
      3. Optionally reverse-normalize both <var> and <var>_no_gaps.
      4. Apply land mask to <var>_no_gaps (NaN over ocean/polar).
    """
    print('Creating output zarr ...')
    _create_output_var(path, var, output_name, time_slice, preprocessed_name)

    ds = xr.open_zarr(path + preprocessed_name)
    if time_slice is not None:
        ds = ds.sel(time=time_slice)
    zarr_store = zarr.open(path + output_name, mode='r+')

    total = calculate_total_chunks(ds)
    with tqdm.tqdm(total=total, desc='Filling chunks') as pbar:
        for var_blocks, write_idx in _iter_blocks_with_padding(ds, block_size, patch_overlap):
            pbar.update(1)

            var_data = np.expand_dims(var_blocks[var], axis=-1)
            for aux in aux_vars:
                aux_data = np.expand_dims(var_blocks[aux['var']], axis=-1)
                var_data = np.concatenate([var_data, aux_data], axis=-1)

            land_mask = var_blocks['land_mask'].astype(bool)

            _fill_chunk(
                predict_fn, zarr_store, var, var_data, land_mask,
                write_idx, block_size, patch_overlap, batch_size,
            )

    if norm_range is not None:
        _reverse_normalize_inplace(zarr_store, var, norm_range)
        _reverse_normalize_inplace(zarr_store, var + '_no_gaps', norm_range)

    _apply_land_mask_inplace(zarr_store, var + '_no_gaps')


# ============================================================================= multi-modal

@dataclass
class FillConfig:
    """Patches for ``fill_multimodal``: tiles (degrees) x time windows (days).

    Tiles never overlap. Windows start every ``keep_days``; only the frames whose midpoint lies in
    the central ``keep_days`` of a window are written, so every pixel is predicted exactly once.
    ``keep_days == window_days``: windows don't overlap either.

    ``fill_classes``: values of ``ModalitySpec.classes`` that may be filled, all other gaps stay NaN.
    ``tile_offset_deg`` shifts the tile grid (south and east), e.g. to study edge effects. The strip
    north/west of the first and south/east of the last tile is then not filled.
    """
    start: str
    end: str                      # inclusive
    fill_classes: Sequence[int]
    tile_deg: float = 8.0
    window_days: int = 30
    keep_days: int = 30
    tile_offset_deg: float = 0.0
    batch_size: int = 32

    def __post_init__(self):
        if not 0 < self.keep_days <= self.window_days:
            raise ValueError("need 0 < keep_days <= window_days")
        if self.t1 < self.t0:
            raise ValueError("end is before start")

    @property
    def t0(self) -> np.datetime64:
        return np.datetime64(self.start, "D")

    @property
    def t1(self) -> np.datetime64:
        return np.datetime64(self.end, "D")

    @property
    def n_windows(self) -> int:
        return math.ceil(((self.t1 - self.t0).astype(int) + 1) / self.keep_days)

    def window_start(self, i: int) -> np.datetime64:
        return self.t0 + np.timedelta64(i * self.keep_days - (self.window_days - self.keep_days) // 2, "D")


def output_frames(spec: ModalitySpec, cfg: FillConfig) -> np.ndarray:
    """Indices of the frames of ``spec`` in the filled cube: time stamps within [start, end]."""
    return np.nonzero((spec.day >= cfg.t0) & (spec.day <= cfg.t1))[0]


def frame_owner(spec: ModalitySpec, cfg: FillConfig) -> np.ndarray:
    """Window that writes each output frame: the one whose kept days contain the frame midpoint.
    (A frame stamped before ``end`` can have its midpoint after it: then the last window.)"""
    idx = output_frames(spec, cfg)
    mid = (spec.day[idx] - cfg.t0).astype(int) + spec.t_len[idx] / 2
    return np.minimum((mid // cfg.keep_days).astype(int), cfg.n_windows - 1)


def fill_tiles(spec: ModalitySpec, cfg: FillConfig) -> List[Tuple[float, float]]:
    """(lat_top, lon_left) of all complete tiles."""
    top, left = spec.lat_edge - cfg.tile_offset_deg, spec.lon_edge + cfg.tile_offset_deg
    bottom = spec.lat_edge - spec.ds.sizes["lat"] * spec.res
    right = spec.lon_edge + spec.ds.sizes["lon"] * spec.res
    lats = np.arange(top, bottom + cfg.tile_deg - 1e-6, -cfg.tile_deg)
    lons = np.arange(left, right - cfg.tile_deg + 1e-6, cfg.tile_deg)
    return [(float(a), float(b)) for a in lats for b in lons]


def _load_window(specs, land, cfg: FillConfig, i: int) -> Dict[str, Dict[str, np.ndarray]]:
    """Global frames of all modalities in window ``i``; pixels off land are NaN."""
    out = {}
    for s in specs:
        idx, t_mid, t_len = window_frames(s, cfg.window_start(i), cfg.window_days)
        sub = s.ds[s.vars].isel(time=idx)
        data = np.stack([sub[v].values.astype(np.float32) for v in s.vars], axis=1)
        data[:, :, ~land[s.name]] = np.nan
        out[s.name] = {"idx": idx, "data": data, "t_mid": t_mid, "t_len": t_len,
                       "classes": None if s.classes is None else s.classes.isel(time=idx).values}
    return out


def _pad_frames(a: np.ndarray, n: int, value) -> np.ndarray:
    if a.shape[0] > n:
        raise ValueError(f"window has {a.shape[0]} frames, the model takes {n}")
    return np.concatenate([a, np.full((n - a.shape[0],) + a.shape[1:], value, a.dtype)])


class _ChunkedAppender:
    """Appends frames to zarr arrays along time, but only writes whole time chunks."""

    def __init__(self, arrays: Dict[str, zarr.Array]):
        self.arrays = arrays
        first = next(iter(arrays.values()))
        self.chunk, self.total = first.chunks[0], first.shape[0]
        self.pos = 0
        self.buffer: Dict[str, np.ndarray] = {}

    def append(self, frames: Dict[str, np.ndarray]):
        for k, a in frames.items():
            self.buffer[k] = np.concatenate([self.buffer[k], a]) if k in self.buffer else a
        n = len(next(iter(self.buffer.values())))
        if self.pos + n < self.total:
            n -= n % self.chunk
        if n == 0:
            return
        for k, a in self.buffer.items():
            self.arrays[k][self.pos:self.pos + n] = a[:n]
            self.buffer[k] = a[n:]
        self.pos += n

    def close(self):
        if self.pos != self.total:
            raise RuntimeError(f"{self.pos} of {self.total} frames written")


def fill_multimodal(
    predict_fn: Callable[[Dict], Dict[str, np.ndarray]],
    specs: Sequence[ModalitySpec],
    outputs: Dict[str, Dict[str, zarr.Array]],
    cfg: FillConfig,
    n_frames: Dict[str, int],
) -> Dict[str, object]:
    """Fill the gaps of all target modalities in one pass.

    Args:
        predict_fn: gets a batch ``{modality: {data (B,F,C,H,W) NaN = gap, t_mid, t_len, frame_valid
            (B,F), classes (B,F,H,W)}, "lat_center", "lon_center", "date0" (B,)}`` in the same layout
            and units as the training data of ``patchfill.multimodal`` and returns
            ``{target: (B,F,C,H,W)}`` in the same units (NaN = no prediction).
        specs: all input modalities. Targets need ``classes``.
        outputs: per target the zarr arrays (frames of ``output_frames``, lat, lon) by variable name,
            plus ``classes_name`` if the classes should be stored too.
        n_frames: frames per patch of each modality, shorter windows are padded.

    As ``fill_dataset``: patches don't overlap, observed values are kept, patches without fillable
    gaps or without any observation (in any modality) are skipped, pixels off land are NaN. Only
    gaps whose class is in ``cfg.fill_classes`` are written, whatever predict_fn returns.

    Returns pixel counts per target (per frame and pixel, variables of a modality share their gaps).
    """
    targets = [s for s in specs if s.is_target]
    if any(s.classes is None for s in targets):
        raise ValueError("target modalities need classes")
    land = {s.name: land_mask(s.ds["lat"].values, s.ds["lon"].values) for s in specs}
    out_idx = {s.name: output_frames(s, cfg) for s in targets}
    owner = {s.name: frame_owner(s, cfg) for s in targets}
    tiles = [(a, b) for a, b in fill_tiles(specs[0], cfg) if any(_tile(land[s.name], s, a, b, cfg).any() for s in specs)]
    writers = {s.name: _ChunkedAppender(outputs[s.name]) for s in targets}
    stats = {"windows": cfg.n_windows, "land_tiles": len(tiles), "patches": 0, "patches_without_observation": 0,
             "targets": {s.name: {"frames": len(out_idx[s.name]), "observed": 0,
                                  "filled": {int(c): 0 for c in cfg.fill_classes},
                                  "filled_without_own_observation": 0, "fillable_not_filled": 0,
                                  "not_fillable_on_land": 0} for s in targets}}

    def write(frames):
        for name, f in frames.items():
            writers[name].append(f)

    with ThreadPoolExecutor(1) as reader, ThreadPoolExecutor(1) as writer:
        nxt = reader.submit(_load_window, specs, land, cfg, 0)
        writing = None
        for i in tqdm.tqdm(range(cfg.n_windows), desc="windows"):
            win = nxt.result()
            if i + 1 < cfg.n_windows:
                nxt = reader.submit(_load_window, specs, land, cfg, i + 1)
            w0 = cfg.window_start(i)

            # fillable gaps in the frames this window writes
            own, fill, result = {}, {}, {}
            for s in targets:
                w = win[s.name]
                own[s.name] = np.isin(w["idx"], out_idx[s.name][owner[s.name] == i])
                fill[s.name] = (np.isnan(w["data"]).any(1) & np.isin(w["classes"], list(cfg.fill_classes))
                                & land[s.name] & own[s.name][:, None, None])
                result[s.name] = w["data"].copy()

            todo = []
            for a, b in tiles:
                if not any(_tile(fill[s.name], s, a, b, cfg).any() for s in targets):
                    continue
                if not any(np.isfinite(_tile(win[s.name]["data"], s, a, b, cfg)).any() for s in specs):
                    stats["patches_without_observation"] += 1
                    continue
                todo.append((a, b))
            stats["patches"] += len(todo)

            for k in range(0, len(todo), cfg.batch_size):
                part = todo[k:k + cfg.batch_size]
                pred = predict_fn(_make_batch(specs, win, part, w0, cfg, n_frames))
                for s in targets:
                    nf = len(win[s.name]["idx"])
                    for p, (a, b) in zip(pred[s.name], part):
                        res = _tile(result[s.name], s, a, b, cfg)                      # view
                        hide = _tile(fill[s.name], s, a, b, cfg)[:, None] & np.isnan(res)
                        res[hide] = p[:nf][hide]
                        if not np.isfinite(_tile(win[s.name]["data"], s, a, b, cfg)).any():
                            stats["targets"][s.name]["filled_without_own_observation"] += int(
                                (hide.any(1) & np.isfinite(res).all(1)).sum())

            frames = {}
            for s in targets:
                o = own[s.name]
                res, cls, fl = result[s.name][o], win[s.name]["classes"][o], fill[s.name][o]
                ok = np.isfinite(res).all(1)
                st = stats["targets"][s.name]
                st["observed"] += int((ok & ~fl).sum())
                for c in cfg.fill_classes:
                    st["filled"][int(c)] += int((ok & fl & (cls == c)).sum())
                st["fillable_not_filled"] += int((~ok & fl).sum())
                st["not_fillable_on_land"] += int((~ok & ~fl)[:, land[s.name]].sum())
                frames[s.name] = {v: res[:, c] for c, v in enumerate(s.vars)}
                if s.classes_name in outputs[s.name]:
                    frames[s.name][s.classes_name] = cls
            if writing is not None:
                writing.result()
            writing = writer.submit(write, frames)
        writing.result()
    for w in writers.values():
        w.close()
    return stats


def _tile(a: np.ndarray, s: ModalitySpec, lat_top: float, lon_left: float, cfg: FillConfig) -> np.ndarray:
    """View of one tile of an array (..., lat, lon)."""
    i, j, h = s.lat_index(lat_top), s.lon_index(lon_left), s.pixels(cfg.tile_deg)
    return a[..., i:i + h, j:j + h]


def _make_batch(specs, win, tiles, w0, cfg: FillConfig, n_frames) -> Dict:
    b = len(tiles)
    batch = {"lat_center": np.array([a - cfg.tile_deg / 2 for a, _ in tiles], np.float32),
             "lon_center": np.array([o + cfg.tile_deg / 2 for _, o in tiles], np.float32),
             "date0": np.full(b, w0)}
    for s in specs:
        w, n = win[s.name], n_frames[s.name]
        d = {"data": np.stack([_pad_frames(_tile(w["data"], s, a, o, cfg), n, np.nan) for a, o in tiles]),
             "t_mid": np.repeat(_pad_frames(w["t_mid"], n, 0)[None], b, 0),
             "t_len": np.repeat(_pad_frames(w["t_len"], n, 0)[None], b, 0),
             "frame_valid": np.repeat((np.arange(n) < len(w["idx"]))[None], b, 0)}
        if w["classes"] is not None:
            d["classes"] = np.stack([_pad_frames(_tile(w["classes"], s, a, o, cfg), n, 0) for a, o in tiles])
        batch[s.name] = d
    return batch
