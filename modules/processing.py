"""
Data processing module for MRMS isotherm reflectivity.

Loads pre-computed Reflectivity_-10C and Reflectivity_-15C products
from GRIB2 files and prepares them for visualization.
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

        ds = xr.open_dataset(load_path, engine='cfgrib')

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

        return da

    except Exception as e:
        logger.error(f"Failed to load {filepath.name}: {str(e)}")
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
    preview_mode: bool = False
) -> Dict[int, List[xr.DataArray]]:
    """
    Load all downloaded isotherm reflectivity files into DataArrays.
    Uses parallel loading for speed.

    Args:
        downloaded_files: Dict from download_isotherm_time_window(),
            mapping temp_level -> [(datetime, path), ...]
        preview_mode: If True, downsample by PREVIEW_DOWNSAMPLE_FACTOR

    Returns:
        Dict mapping temp_level -> [DataArray, ...] in chronological order
    """
    factor = config.PREVIEW_DOWNSAMPLE_FACTOR if preview_mode else None
    results = {}

    def _load_one(filepath, downsample_factor):
        da = load_isotherm_refl(filepath)
        if da is not None and downsample_factor:
            da = da.isel(
                latitude=slice(None, None, downsample_factor),
                longitude=slice(None, None, downsample_factor)
            )
        return da

    for temp_level, file_list in downloaded_files.items():
        with ThreadPoolExecutor(max_workers=config.MAX_PARALLEL_PROCESSING) as executor:
            future_to_idx = {}
            for i, (dt, filepath) in enumerate(file_list):
                f = executor.submit(_load_one, filepath, factor)
                future_to_idx[f] = i

            indexed = {}
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    da = future.result()
                    if da is not None:
                        indexed[idx] = da
                    else:
                        logger.warning(f"Skipping file index {idx} (failed to load)")
                except Exception as e:
                    logger.warning(f"Failed to load file index {idx}: {e}")

            arrays = [indexed[i] for i in sorted(indexed.keys()) if i in indexed]

        results[temp_level] = arrays
        logger.info(f"Loaded {len(arrays)} files for {temp_level}C")

    return results
