"""
Data processing module for reflectivity data.

Loads reflectivity from MRMS (pre-computed isotherms), HRRR, and RRFS
GRIB2 files and prepares them for visualization.
"""

import gzip
import shutil
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, List, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import xarray as xr

import config
from modules.utils import (
    PerformanceTimer,
    logger,
)


def load_isotherm_refl(filepath: Path) -> Optional[xr.DataArray]:
    """
    Load a pre-computed MRMS isotherm reflectivity GRIB2 file.

    Returns a 2D DataArray (latitude, longitude) with reflectivity in dBZ.
    Converts longitude from 0-360 to -180..180 format.
    Replaces fill value (-999) with NaN.
    """
    try:
        # Decompress if needed (streaming, not loading entire file into memory)
        load_path = filepath
        if filepath.suffix == '.gz':
            load_path = filepath.with_suffix('')
            if not load_path.exists():
                with gzip.open(filepath, 'rb') as f_in:
                    with open(load_path, 'wb') as f_out:
                        shutil.copyfileobj(f_in, f_out)

        ds = xr.open_dataset(load_path, engine='cfgrib',
                              backend_kwargs={'indexpath': ''})

        # Find the data variable (usually 'unknown')
        var_name = list(ds.data_vars)[0]
        da = ds[var_name]

        # Replace fill values with NaN
        da = da.where(da > -900)

        # Convert longitude from 0-360 to -180..180
        if 'longitude' in da.coords:
            lon = da.coords['longitude'].values
            if lon.max() > 180:
                lon = np.where(lon > 180, lon - 360, lon)
                da = da.assign_coords(longitude=lon)

        # Ensure first row is northernmost (matches PNG / image convention).
        # MRMS cfgrib loads 1D lat coords — check if ascending (south-to-north).
        if 'latitude' in da.coords:
            lat = da.coords['latitude'].values
            if lat.ndim == 1 and len(lat) > 1 and lat[0] < lat[-1]:
                da = da.isel(latitude=slice(None, None, -1))
            elif lat.ndim == 2 and lat[0, 0] < lat[-1, 0]:
                y_dim = da.dims[0]
                da = da.isel(**{y_dim: slice(None, None, -1)})

        return da

    except Exception as e:
        logger.error(f"Failed to load {filepath.name}: {str(e)}")
        return None


def load_model_refl(filepath: Path, temp_level: int = -10) -> Optional[xr.DataArray]:
    """
    Load reflectivity from a HRRR/RRFS GRIB2 file (byte-range extracted).

    For -10C: loads REFD at 263K directly.
    For -15C: loads REFD at 4000m AGL directly.

    HRRR/RRFS use Lambert conformal projection — cfgrib returns 2D latitude
    and longitude coordinate arrays. The existing get_coordinates() and
    refl_to_png() handle this correctly.

    Returns:
        2D DataArray with latitude/longitude coordinates, or None on failure
    """
    try:
        if filepath.suffix == '.nc':
            # Derived reflectivity saved as NetCDF
            ds = xr.open_dataset(filepath)
            var_name = list(ds.data_vars)[0]
            da = ds[var_name]
        else:
            # GRIB2 file — may contain REFD
            ds = xr.open_dataset(filepath, engine='cfgrib',
                                  backend_kwargs={'indexpath': ''})
            var_name = list(ds.data_vars)[0]
            da = ds[var_name]

        # Replace fill values (compare underlying values to avoid
        # datetime coordinate comparison errors with newer numpy)
        da = da.where(da.values > -900)

        # RRFS 4000m AGL calibration: the RRFS 'rare' variable reads ~4 dBZ
        # higher than HRRR 'refd' at 4000m.  Apply offset to align the two.
        if 'rrfs_refd4000m' in filepath.name and config.RRFS_4KM_DBZ_OFFSET:
            da = da - config.RRFS_4KM_DBZ_OFFSET

        # Convert longitude from 0-360 to -180..180 (HRRR/RRFS use 0-360)
        if 'longitude' in da.coords:
            lon = da.coords['longitude'].values
            if lon.max() > 180:
                lon = np.where(lon > 180, lon - 360, lon)
                da = da.assign_coords(longitude=(da.coords['longitude'].dims, lon))

        # Flip y-axis so first row is northernmost (matches image convention).
        # HRRR/RRFS Lambert conformal grids have y increasing northward.
        if 'latitude' in da.coords and da.coords['latitude'].ndim == 2:
            lat = da.coords['latitude'].values
            if lat[0, 0] < lat[-1, 0]:  # south-to-north
                y_dim = da.dims[0]
                da = da.isel(**{y_dim: slice(None, None, -1)})

        return da

    except Exception as e:
        logger.error(f"Failed to load model refl {filepath.name}: {e}")
        return None


def crop_to_bbox(data: xr.DataArray, lat_min: float, lat_max: float,
                 lon_min: float, lon_max: float,
                 padding: float = 0.5) -> xr.DataArray:
    """Crop DataArray to a geographic bounding box with padding."""
    lat = data.coords['latitude'].values
    lon = data.coords['longitude'].values

    lat_mask = (lat >= (lat_min - padding)) & (lat <= (lat_max + padding))
    lon_mask = (lon >= (lon_min - padding)) & (lon <= (lon_max + padding))

    cropped = data.isel(latitude=lat_mask, longitude=lon_mask)
    logger.debug(f"Cropped {data.shape} -> {cropped.shape}")
    return cropped


def filter_reflectivity(data: xr.DataArray, min_dbz: Optional[float] = None,
                       max_dbz: Optional[float] = None) -> xr.DataArray:
    """Apply dBZ threshold filters to reflectivity data."""
    filtered = data
    if min_dbz is not None:
        filtered = filtered.where(filtered >= min_dbz)
    if max_dbz is not None:
        filtered = filtered.where(filtered <= max_dbz)
    return filtered


def load_time_window(
    downloaded_files: Dict[int, List[Tuple[datetime, Path]]],
    preview_mode: bool = False,
    source: str = 'mrms'
) -> Dict[int, List[xr.DataArray]]:
    """
    Load all downloaded reflectivity files into DataArrays.
    Uses parallel loading for speed.

    Args:
        downloaded_files: Dict mapping temp_level -> [(datetime, path), ...]
        preview_mode: If True, downsample by PREVIEW_DOWNSAMPLE_FACTOR
        source: Data source ('mrms', 'hrrr', 'rrfs')

    Returns:
        Dict mapping temp_level -> [DataArray, ...] in chronological order
    """
    # Only downsample MRMS in preview mode.  Model grids (HRRR/RRFS) are
    # already ~3 km (~1059x1799) so downsampling them just loses detail.
    if preview_mode and source == 'mrms':
        factor = config.PREVIEW_DOWNSAMPLE_FACTOR
    else:
        factor = None
    results = {}

    def _load_one(filepath, downsample_factor, temp_level):
        if source == 'mrms':
            da = load_isotherm_refl(filepath)
        else:
            da = load_model_refl(filepath, temp_level)

        if da is not None and downsample_factor:
            # Get the spatial dimension names (may vary by source)
            dims = da.dims
            lat_dim = 'latitude' if 'latitude' in dims else dims[-2]
            lon_dim = 'longitude' if 'longitude' in dims else dims[-1]
            da = da.isel(
                **{lat_dim: slice(None, None, downsample_factor),
                   lon_dim: slice(None, None, downsample_factor)}
            )
        return da

    # Build flat list of all (temp_level, index, filepath) across temp levels
    all_tasks = []
    for temp_level, file_list in downloaded_files.items():
        for i, (dt, filepath) in enumerate(file_list):
            all_tasks.append((temp_level, i, filepath))

    # eccodes/cfgrib is not fully thread-safe; limit concurrent GRIB2 loads
    grib_workers = 2 if source != 'mrms' else config.MAX_PARALLEL_PROCESSING

    # Single executor for all (temp, file) pairs
    indexed = {}  # (temp_level, idx) -> DataArray
    with ThreadPoolExecutor(max_workers=grib_workers) as executor:
        future_to_key = {}
        for temp_level, i, filepath in all_tasks:
            f = executor.submit(_load_one, filepath, factor, temp_level)
            future_to_key[f] = (temp_level, i)

        for future in as_completed(future_to_key):
            temp_level, idx = future_to_key[future]
            try:
                da = future.result()
                if da is not None:
                    indexed[(temp_level, idx)] = da
                else:
                    logger.warning(f"Skipping file index {idx} for {temp_level}C (failed to load)")
            except Exception as e:
                logger.warning(f"Failed to load file index {idx} for {temp_level}C: {e}")

    # Reassemble results per temp level
    for temp_level, file_list in downloaded_files.items():
        arrays = [indexed.get((temp_level, i)) for i in range(len(file_list))]
        results[temp_level] = arrays
        loaded = sum(1 for a in arrays if a is not None)
        logger.info(f"Loaded {loaded}/{len(arrays)} files for {temp_level}C")

    return results
