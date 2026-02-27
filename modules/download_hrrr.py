"""
HRRR data download module.

Downloads HRRR reflectivity at -10C (REFD at 263K) and -15C (REFD at
4000m AGL) directly via byte-range extraction from .idx files.
"""

from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Dict, List, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import config
from modules.idx_parser import fetch_idx, parse_idx, filter_records, download_byte_ranges
from modules.reflectivity_derive import derive_refd_258k_from_layth
from modules.utils import logger, generate_time_range, check_cache


def find_hrrr_cycle_for_time(target_dt: datetime) -> Tuple[str, int, int]:
    """
    Map a target valid time to the best HRRR cycle and forecast hour.

    HRRR cycles hourly (00-23 UTC) with ~90 min latency before data
    appears on S3. We subtract the latency to find the most recent
    cycle that's actually available, then compute the forecast hour
    to reach the target valid time.

    Returns:
        (date_str 'YYYYMMDD', cycle_hour int, forecast_hour int)
    """
    now_utc = datetime.utcnow()
    latency = timedelta(hours=config.HRRR_CYCLE_LATENCY_HOURS)

    # Most recent cycle available right now
    latest_available = (now_utc - latency).replace(minute=0, second=0, microsecond=0)

    # The ideal cycle is the target hour itself (f00)
    ideal_cycle = target_dt.replace(minute=0, second=0, microsecond=0)

    # Use the ideal cycle if it's old enough to be on S3, otherwise
    # use the latest available cycle
    if ideal_cycle <= latest_available:
        cycle_dt = ideal_cycle
        forecast_hour = 0
    else:
        cycle_dt = latest_available
        forecast_hour = max(0, int((target_dt - cycle_dt).total_seconds() / 3600))

    date_str = cycle_dt.strftime('%Y%m%d')
    cycle_hour = cycle_dt.hour

    return date_str, cycle_hour, forecast_hour


def _hrrr_s3_key(date_str: str, cycle_hour: int, forecast_hour: int,
                  file_type: str = 'wrfsfcf') -> str:
    """Build the S3 key for a HRRR GRIB2 file."""
    return (f"hrrr.{date_str}/conus/"
            f"hrrr.t{cycle_hour:02d}z.{file_type}{forecast_hour:02d}.grib2")


def _download_refd_263k_fhr(date_str: str, cycle_hour: int, fhr: int,
                             output_dir: Optional[Path] = None,
                             use_cache: bool = True) -> Optional[Path]:
    """Download REFD at 263K for a specific HRRR cycle and forecast hour."""
    if output_dir is None:
        output_dir = config.HRRR_DIR

    s3_key = _hrrr_s3_key(date_str, cycle_hour, fhr, 'wrfsfcf')
    idx_key = s3_key + '.idx'

    out_name = f"hrrr_refd263k_{date_str}_{cycle_hour:02d}z_f{fhr:02d}.grib2"
    output_path = output_dir / out_name

    if use_cache and output_path.exists() and check_cache(output_path, config.CACHE_MAX_AGE_HOURS):
        logger.info(f"Using cached: {output_path.name}")
        return output_path

    idx_text = fetch_idx(config.HRRR_S3_BUCKET, idx_key)
    if not idx_text:
        logger.warning(f"No idx file for HRRR {date_str} {cycle_hour:02d}z f{fhr:02d}")
        return None

    records = parse_idx(idx_text)
    matched = filter_records(records, [('REFD', '263 K')])

    if not matched:
        logger.warning(f"REFD:263K not found in HRRR idx for {date_str} {cycle_hour:02d}z")
        return None

    return download_byte_ranges(
        config.HRRR_S3_BUCKET, s3_key, matched[:1], output_path
    )


def _download_refd_4000m_fhr(date_str: str, cycle_hour: int, fhr: int,
                              output_dir: Optional[Path] = None,
                              use_cache: bool = True) -> Optional[Path]:
    """Download REFD at 4000m AGL for a specific HRRR cycle and forecast hour."""
    if output_dir is None:
        output_dir = config.HRRR_DIR

    s3_key = _hrrr_s3_key(date_str, cycle_hour, fhr, 'wrfsfcf')
    idx_key = s3_key + '.idx'

    out_name = f"hrrr_refd4000m_{date_str}_{cycle_hour:02d}z_f{fhr:02d}.grib2"
    output_path = output_dir / out_name

    if use_cache and output_path.exists() and check_cache(output_path, config.CACHE_MAX_AGE_HOURS):
        logger.info(f"Using cached: {output_path.name}")
        return output_path

    idx_text = fetch_idx(config.HRRR_S3_BUCKET, idx_key)
    if not idx_text:
        logger.warning(f"No idx file for HRRR {date_str} {cycle_hour:02d}z f{fhr:02d}")
        return None

    records = parse_idx(idx_text)
    matched = filter_records(records, [('REFD', '4000 m')])

    if not matched:
        logger.warning(f"REFD:4000m not found in HRRR idx for {date_str} {cycle_hour:02d}z")
        return None

    return download_byte_ranges(
        config.HRRR_S3_BUCKET, s3_key, matched[:1], output_path
    )


def _download_layth_fhr(date_str: str, cycle_hour: int, fhr: int,
                         output_dir: Optional[Path] = None,
                         use_cache: bool = True) -> Optional[Path]:
    """Download LAYTH (261K-256K layer thickness) for a specific HRRR cycle and forecast hour."""
    if output_dir is None:
        output_dir = config.HRRR_DIR

    s3_key = _hrrr_s3_key(date_str, cycle_hour, fhr, 'wrfsfcf')
    idx_key = s3_key + '.idx'

    out_name = f"hrrr_layth261_256k_{date_str}_{cycle_hour:02d}z_f{fhr:02d}.grib2"
    output_path = output_dir / out_name

    if use_cache and output_path.exists() and check_cache(output_path, config.CACHE_MAX_AGE_HOURS):
        logger.info(f"Using cached: {output_path.name}")
        return output_path

    idx_text = fetch_idx(config.HRRR_S3_BUCKET, idx_key)
    if not idx_text:
        logger.warning(f"No idx file for HRRR {date_str} {cycle_hour:02d}z f{fhr:02d}")
        return None

    records = parse_idx(idx_text)
    matched = filter_records(records, [('LAYTH', '261 K')])

    if not matched:
        logger.warning(f"LAYTH:261K not found in HRRR idx for {date_str} {cycle_hour:02d}z")
        return None

    return download_byte_ranges(
        config.HRRR_S3_BUCKET, s3_key, matched[:1], output_path
    )


def _download_258k_fields_fhr(date_str: str, cycle_hour: int, fhr: int,
                                output_dir: Optional[Path] = None,
                                use_cache: bool = True) -> Optional[Path]:
    """Download TMP + mixing ratio fields for a specific HRRR cycle and forecast hour."""
    if output_dir is None:
        output_dir = config.HRRR_DIR

    s3_key = _hrrr_s3_key(date_str, cycle_hour, fhr, 'wrfprsf')
    idx_key = s3_key + '.idx'

    out_name = f"hrrr_258k_fields_{date_str}_{cycle_hour:02d}z_f{fhr:02d}.grib2"
    output_path = output_dir / out_name

    if use_cache and output_path.exists() and check_cache(output_path, config.CACHE_MAX_AGE_HOURS):
        logger.info(f"Using cached: {output_path.name}")
        return output_path

    idx_text = fetch_idx(config.HRRR_S3_BUCKET, idx_key)
    if not idx_text:
        logger.warning(f"No idx file for HRRR prs {date_str} {cycle_hour:02d}z f{fhr:02d}")
        return None

    records = parse_idx(idx_text)

    var_level_pairs = []
    for var in ['TMP', 'RWMR', 'SNMR', 'GRLE']:
        for rec in records:
            if rec['var'] == var and ' mb' in rec['level']:
                var_level_pairs.append((var, rec['level']))

    var_level_pairs = list(set(var_level_pairs))
    matched = filter_records(records, var_level_pairs)

    if not matched:
        logger.warning(f"No pressure level fields found in HRRR prs idx")
        return None

    logger.info(f"Extracting {len(matched)} records for -15C derivation")
    return download_byte_ranges(
        config.HRRR_S3_BUCKET, s3_key, matched, output_path
    )


def download_hrrr_refd_263k(dt: datetime,
                             output_dir: Optional[Path] = None,
                             use_cache: bool = True) -> Optional[Path]:
    """Download REFD at 263K (-10C) from HRRR, auto-selecting the best cycle."""
    date_str, cycle_hour, fhr = find_hrrr_cycle_for_time(dt)
    return _download_refd_263k_fhr(date_str, cycle_hour, fhr, output_dir, use_cache)


def download_hrrr_refd_4000m(dt: datetime,
                              output_dir: Optional[Path] = None,
                              use_cache: bool = True) -> Optional[Path]:
    """Download REFD at 4000m AGL (-15C proxy) from HRRR, auto-selecting the best cycle."""
    date_str, cycle_hour, fhr = find_hrrr_cycle_for_time(dt)
    return _download_refd_4000m_fhr(date_str, cycle_hour, fhr, output_dir, use_cache)


def download_hrrr_258k_fields(dt: datetime,
                               output_dir: Optional[Path] = None,
                               use_cache: bool = True) -> Optional[Path]:
    """Download TMP + mixing ratio fields from HRRR, auto-selecting the best cycle."""
    date_str, cycle_hour, fhr = find_hrrr_cycle_for_time(dt)
    return _download_258k_fields_fhr(date_str, cycle_hour, fhr, output_dir, use_cache)


def download_hrrr_cycle(
    cycle_date: str, cycle_hour: int,
    fhr_start: int = 0, fhr_end: int = 18,
    temp_levels: List[int] = None,
    max_workers: int = 4
) -> Tuple[Dict[int, List[Tuple[datetime, Path]]], List[dict]]:
    """
    Download HRRR reflectivity from a single cycle across forecast hours.

    Args:
        cycle_date: Cycle date as 'YYYYMMDD'
        cycle_hour: Cycle init hour (0-23)
        fhr_start: First forecast hour to download
        fhr_end: Last forecast hour to download
        temp_levels: Temperature levels to download
        max_workers: Parallel download threads

    Returns:
        (downloaded_files, frame_meta) where:
        - downloaded_files: Dict[int, List[Tuple[datetime, Path]]]
        - frame_meta: List of dicts with 'init', 'fhr', 'valid' per forecast hour
    """
    if temp_levels is None:
        temp_levels = config.TEMP_LEVELS

    # Cap at model's max forecast hour
    if cycle_hour in config.HRRR_EXTENDED_CYCLE_HOURS:
        max_fhr = config.HRRR_FORECAST_HOURS_EXTENDED
    else:
        max_fhr = config.HRRR_FORECAST_HOURS_STANDARD
    fhr_end = min(fhr_end, max_fhr)

    cycle_dt = datetime.strptime(cycle_date, '%Y%m%d').replace(hour=cycle_hour)
    forecast_hours = list(range(fhr_start, fhr_end + 1))

    results = {t: [] for t in temp_levels}

    # Build valid_dt -> meta mapping (will be filtered to successful downloads)
    meta_by_valid = {}
    for fhr in forecast_hours:
        valid_dt = cycle_dt + timedelta(hours=fhr)
        meta_by_valid[valid_dt] = {
            'init': f"{cycle_hour:02d}Z",
            'init_dt': cycle_dt.isoformat(),
            'fhr': fhr,
            'valid': valid_dt.isoformat(),
        }

    # Build download tasks: (date_str, cycle_hour, fhr, valid_dt, temp_level)
    tasks = []
    for fhr in forecast_hours:
        valid_dt = cycle_dt + timedelta(hours=fhr)
        for temp in temp_levels:
            tasks.append((cycle_date, cycle_hour, fhr, valid_dt, temp))

    logger.info(f"Downloading HRRR {cycle_hour:02d}Z cycle: "
                f"F{fhr_start:02d}-F{fhr_end:02d} "
                f"({len(forecast_hours)} fhrs x {len(temp_levels)} levels)")

    def _download_one(date_str, cyc_hr, fhr, temp):
        if temp == -10:
            return _download_refd_263k_fhr(date_str, cyc_hr, fhr)
        elif temp == -15:
            refd_path = _download_refd_263k_fhr(date_str, cyc_hr, fhr)
            layth_path = _download_layth_fhr(date_str, cyc_hr, fhr)
            if not refd_path or not layth_path:
                return _download_refd_4000m_fhr(date_str, cyc_hr, fhr)
            derived_name = f"hrrr_layth258k_{date_str}_{cyc_hr:02d}z_f{fhr:02d}.nc"
            return derive_refd_258k_from_layth(refd_path, layth_path,
                                                config.HRRR_DIR / derived_name)
        return None

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        for date_str, cyc_hr, fhr, valid_dt, temp in tasks:
            f = executor.submit(_download_one, date_str, cyc_hr, fhr, temp)
            futures[f] = (valid_dt, temp)

        for future in as_completed(futures):
            valid_dt, temp = futures[future]
            try:
                path = future.result()
                if path:
                    results[temp].append((valid_dt, path))
            except Exception as e:
                logger.error(f"HRRR cycle download failed for {temp}C: {e}")

    for temp in temp_levels:
        results[temp].sort(key=lambda x: x[0])

    # Rebuild frame_meta from successful downloads only, matching sort order.
    # Use the first temp level that has results to determine valid times.
    frame_meta = []
    for temp in temp_levels:
        if results[temp]:
            for valid_dt, _ in results[temp]:
                if valid_dt in meta_by_valid:
                    frame_meta.append(meta_by_valid[valid_dt])
            break

    total = sum(len(v) for v in results.values())
    logger.info(f"Downloaded {total} HRRR files from {cycle_hour:02d}Z cycle "
                f"({len(frame_meta)} forecast hours)")
    return results, frame_meta


def download_hrrr_time_window(
    start_dt: datetime, end_dt: datetime,
    temp_levels: List[int] = None,
    interval_minutes: int = 60,
    max_workers: int = 4
) -> Dict[int, List[Tuple[datetime, Path]]]:
    """
    Download HRRR reflectivity data for a time window (legacy interface).

    Kept for backwards compatibility. Prefer download_hrrr_cycle() for
    stepping through forecast hours from a single run.
    """
    if temp_levels is None:
        temp_levels = config.TEMP_LEVELS

    times = generate_time_range(start_dt, end_dt, interval_minutes)
    results = {t: [] for t in temp_levels}

    tasks = []
    for dt in times:
        for temp in temp_levels:
            tasks.append((dt, temp))

    logger.info(f"Downloading {len(tasks)} HRRR files "
                f"({len(times)} times x {len(temp_levels)} levels)")

    def _download_one(dt, temp):
        if temp == -10:
            return download_hrrr_refd_263k(dt)
        elif temp == -15:
            date_str, cyc_hr, fhr = find_hrrr_cycle_for_time(dt)
            refd_path = _download_refd_263k_fhr(date_str, cyc_hr, fhr)
            layth_path = _download_layth_fhr(date_str, cyc_hr, fhr)
            if not refd_path or not layth_path:
                return download_hrrr_refd_4000m(dt)
            derived_name = f"hrrr_layth258k_{date_str}_{cyc_hr:02d}z_f{fhr:02d}.nc"
            return derive_refd_258k_from_layth(refd_path, layth_path,
                                                config.HRRR_DIR / derived_name)
        return None

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        for dt, temp in tasks:
            f = executor.submit(_download_one, dt, temp)
            futures[f] = (dt, temp)

        for future in as_completed(futures):
            dt, temp = futures[future]
            try:
                path = future.result()
                if path:
                    results[temp].append((dt, path))
            except Exception as e:
                logger.error(f"HRRR download failed for {temp}C at {dt}: {e}")

    for temp in temp_levels:
        results[temp].sort(key=lambda x: x[0])

    total = sum(len(v) for v in results.values())
    logger.info(f"Downloaded {total} HRRR files")
    return results


__all__ = [
    'download_hrrr_cycle',
    'download_hrrr_time_window',
    'download_hrrr_refd_263k',
    'download_hrrr_258k_fields',
    'find_hrrr_cycle_for_time',
]
