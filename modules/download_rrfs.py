"""
RRFS data download module.

Downloads RRFS reflectivity at -10C (REFD at 263K) directly, and
derives -15C reflectivity at the actual 258K isotherm from model
soundings (TMP + mixing ratios on pressure levels).

RRFS cycles at 00/06/12/18 UTC with hourly forecast steps.
"""

from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Dict, List, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import config
from modules.idx_parser import fetch_idx, parse_idx, filter_records, download_byte_ranges
from modules.reflectivity_derive import derive_refd_258k_from_layth
from modules.utils import logger, generate_time_range, check_cache


def find_rrfs_cycle_for_time(target_dt: datetime) -> Tuple[str, int, int]:
    """
    Map a target valid time to the best RRFS cycle and forecast hour.

    RRFS cycles at 00/06/12/18 UTC with several hours of latency.
    Finds the most recent cycle that's likely available on S3,
    then computes the forecast hour to reach target_dt.

    Returns:
        (date_str 'YYYYMMDD', cycle_hour int, forecast_hour int)
    """
    cycle_hours = sorted(config.RRFS_CYCLE_HOURS)
    now_utc = datetime.utcnow()
    # RRFS has ~3-4 hours latency; use 4h to be safe
    latency = timedelta(hours=4)
    latest_available_time = now_utc - latency

    # Walk backwards from the target time to find the best cycle
    # that's both before the target AND actually available on S3
    candidate_dt = target_dt.replace(minute=0, second=0, microsecond=0)

    # Try up to 48 hours back
    for _ in range(48):
        if candidate_dt.hour in cycle_hours:
            # Check if this cycle is old enough to be on S3
            if candidate_dt <= latest_available_time:
                fhr = max(0, int((target_dt - candidate_dt).total_seconds() / 3600))
                return candidate_dt.strftime('%Y%m%d'), candidate_dt.hour, fhr
        candidate_dt -= timedelta(hours=1)

    # Fallback: oldest cycle we tried
    return candidate_dt.strftime('%Y%m%d'), candidate_dt.hour, 0


def _rrfs_s3_key(date_str: str, cycle_hour: int, forecast_hour: int) -> str:
    """Build the S3 key for an RRFS GRIB2 file (prslev CONUS)."""
    return (f"rrfs_a/rrfs.{date_str}/{cycle_hour:02d}/"
            f"rrfs.t{cycle_hour:02d}z.prslev.3km.f{forecast_hour:03d}.conus.grib2")


def _download_refd_263k_fhr(date_str: str, cycle_hour: int, fhr: int,
                             output_dir: Optional[Path] = None,
                             use_cache: bool = True) -> Optional[Path]:
    """Download REFD at 263K for a specific RRFS cycle and forecast hour."""
    if output_dir is None:
        output_dir = config.RRFS_DIR

    s3_key = _rrfs_s3_key(date_str, cycle_hour, fhr)
    idx_key = s3_key + '.idx'

    out_name = f"rrfs_refd263k_{date_str}_{cycle_hour:02d}z_f{fhr:03d}.grib2"
    output_path = output_dir / out_name

    if use_cache and output_path.exists() and check_cache(output_path, config.CACHE_MAX_AGE_HOURS):
        logger.info(f"Using cached: {output_path.name}")
        return output_path

    idx_text = fetch_idx(config.RRFS_S3_BUCKET, idx_key)
    if not idx_text:
        logger.warning(f"No idx file for RRFS {date_str} {cycle_hour:02d}z f{fhr:03d}")
        return None

    records = parse_idx(idx_text)
    matched = filter_records(records, [('REFD', '263 K')])

    if not matched:
        logger.warning(f"REFD:263K not found in RRFS idx for {date_str} {cycle_hour:02d}z")
        return None

    return download_byte_ranges(
        config.RRFS_S3_BUCKET, s3_key, matched, output_path
    )


def _download_refd_4000m_fhr(date_str: str, cycle_hour: int, fhr: int,
                              output_dir: Optional[Path] = None,
                              use_cache: bool = True) -> Optional[Path]:
    """Download REFD at 4000m AGL for a specific RRFS cycle and forecast hour."""
    if output_dir is None:
        output_dir = config.RRFS_DIR

    s3_key = _rrfs_s3_key(date_str, cycle_hour, fhr)
    idx_key = s3_key + '.idx'

    out_name = f"rrfs_refd4000m_{date_str}_{cycle_hour:02d}z_f{fhr:03d}.grib2"
    output_path = output_dir / out_name

    if use_cache and output_path.exists() and check_cache(output_path, config.CACHE_MAX_AGE_HOURS):
        logger.info(f"Using cached: {output_path.name}")
        return output_path

    idx_text = fetch_idx(config.RRFS_S3_BUCKET, idx_key)
    if not idx_text:
        logger.warning(f"No idx file for RRFS {date_str} {cycle_hour:02d}z f{fhr:03d}")
        return None

    records = parse_idx(idx_text)
    matched = filter_records(records, [('REFD', '4000 m')])

    if not matched:
        logger.warning(f"REFD:4000m not found in RRFS idx for {date_str} {cycle_hour:02d}z")
        return None

    return download_byte_ranges(
        config.RRFS_S3_BUCKET, s3_key, matched[:1], output_path
    )


def _download_layth_fhr(date_str: str, cycle_hour: int, fhr: int,
                         output_dir: Optional[Path] = None,
                         use_cache: bool = True) -> Optional[Path]:
    """Download LAYTH (261K-256K layer thickness) for a specific RRFS cycle and forecast hour."""
    if output_dir is None:
        output_dir = config.RRFS_DIR

    s3_key = _rrfs_s3_key(date_str, cycle_hour, fhr)
    idx_key = s3_key + '.idx'

    out_name = f"rrfs_layth261_256k_{date_str}_{cycle_hour:02d}z_f{fhr:03d}.grib2"
    output_path = output_dir / out_name

    if use_cache and output_path.exists() and check_cache(output_path, config.CACHE_MAX_AGE_HOURS):
        logger.info(f"Using cached: {output_path.name}")
        return output_path

    idx_text = fetch_idx(config.RRFS_S3_BUCKET, idx_key)
    if not idx_text:
        logger.warning(f"No idx file for RRFS {date_str} {cycle_hour:02d}z f{fhr:03d}")
        return None

    records = parse_idx(idx_text)
    matched = filter_records(records, [('LAYTH', '261 K')])

    if not matched:
        logger.warning(f"LAYTH:261K not found in RRFS idx for {date_str} {cycle_hour:02d}z")
        return None

    return download_byte_ranges(
        config.RRFS_S3_BUCKET, s3_key, matched[:1], output_path
    )


def _download_258k_fields_fhr(date_str: str, cycle_hour: int, fhr: int,
                                output_dir: Optional[Path] = None,
                                use_cache: bool = True) -> Optional[Path]:
    """Download TMP + mixing ratio fields for a specific RRFS cycle and forecast hour."""
    if output_dir is None:
        output_dir = config.RRFS_DIR

    s3_key = _rrfs_s3_key(date_str, cycle_hour, fhr)
    idx_key = s3_key + '.idx'

    out_name = f"rrfs_258k_fields_{date_str}_{cycle_hour:02d}z_f{fhr:03d}.grib2"
    output_path = output_dir / out_name

    if use_cache and output_path.exists() and check_cache(output_path, config.CACHE_MAX_AGE_HOURS):
        logger.info(f"Using cached: {output_path.name}")
        return output_path

    idx_text = fetch_idx(config.RRFS_S3_BUCKET, idx_key)
    if not idx_text:
        logger.warning(f"No idx file for RRFS prs {date_str} {cycle_hour:02d}z f{fhr:03d}")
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
        logger.warning(f"No pressure level fields found in RRFS prs idx")
        return None

    logger.info(f"Extracting {len(matched)} records for -15C derivation")
    return download_byte_ranges(
        config.RRFS_S3_BUCKET, s3_key, matched, output_path
    )


def download_rrfs_refd_263k(dt: datetime,
                             output_dir: Optional[Path] = None,
                             use_cache: bool = True) -> Optional[Path]:
    """Download REFD at 263K (-10C) from RRFS, auto-selecting the best cycle."""
    date_str, cycle_hour, fhr = find_rrfs_cycle_for_time(dt)
    return _download_refd_263k_fhr(date_str, cycle_hour, fhr, output_dir, use_cache)


def download_rrfs_refd_4000m(dt: datetime,
                              output_dir: Optional[Path] = None,
                              use_cache: bool = True) -> Optional[Path]:
    """Download REFD at 4000m AGL (-15C proxy) from RRFS, auto-selecting the best cycle."""
    date_str, cycle_hour, fhr = find_rrfs_cycle_for_time(dt)
    return _download_refd_4000m_fhr(date_str, cycle_hour, fhr, output_dir, use_cache)


def download_rrfs_258k_fields(dt: datetime,
                               output_dir: Optional[Path] = None,
                               use_cache: bool = True) -> Optional[Path]:
    """Download TMP + mixing ratio fields from RRFS, auto-selecting the best cycle."""
    date_str, cycle_hour, fhr = find_rrfs_cycle_for_time(dt)
    return _download_258k_fields_fhr(date_str, cycle_hour, fhr, output_dir, use_cache)


def download_rrfs_cycle(
    cycle_date: str, cycle_hour: int,
    fhr_start: int = 0, fhr_end: int = 18,
    temp_levels: List[int] = None,
    max_workers: int = 4
) -> Tuple[Dict[int, List[Tuple[datetime, Path]]], List[dict]]:
    """
    Download RRFS reflectivity from a single cycle across forecast hours.

    Args:
        cycle_date: Cycle date as 'YYYYMMDD'
        cycle_hour: Cycle init hour (0, 6, 12, or 18)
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

    # Cap at RRFS max forecast hour
    max_fhr = config.RRFS_FORECAST_HOURS_MAJOR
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

    tasks = []
    for fhr in forecast_hours:
        valid_dt = cycle_dt + timedelta(hours=fhr)
        for temp in temp_levels:
            tasks.append((cycle_date, cycle_hour, fhr, valid_dt, temp))

    logger.info(f"Downloading RRFS {cycle_hour:02d}Z cycle: "
                f"F{fhr_start:03d}-F{fhr_end:03d} "
                f"({len(forecast_hours)} fhrs x {len(temp_levels)} levels)")

    def _download_one(date_str, cyc_hr, fhr, temp):
        if temp == -10:
            return _download_refd_263k_fhr(date_str, cyc_hr, fhr)
        elif temp == -15:
            refd_path = _download_refd_263k_fhr(date_str, cyc_hr, fhr)
            layth_path = _download_layth_fhr(date_str, cyc_hr, fhr)
            if not refd_path or not layth_path:
                return _download_refd_4000m_fhr(date_str, cyc_hr, fhr)
            derived_name = f"rrfs_layth258k_{date_str}_{cyc_hr:02d}z_f{fhr:03d}.nc"
            return derive_refd_258k_from_layth(refd_path, layth_path,
                                                config.RRFS_DIR / derived_name)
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
                logger.error(f"RRFS cycle download failed for {temp}C: {e}")

    for temp in temp_levels:
        results[temp].sort(key=lambda x: x[0])

    # Rebuild frame_meta from successful downloads only, matching sort order.
    frame_meta = []
    for temp in temp_levels:
        if results[temp]:
            for valid_dt, _ in results[temp]:
                if valid_dt in meta_by_valid:
                    frame_meta.append(meta_by_valid[valid_dt])
            break

    total = sum(len(v) for v in results.values())
    logger.info(f"Downloaded {total} RRFS files from {cycle_hour:02d}Z cycle "
                f"({len(frame_meta)} forecast hours)")
    return results, frame_meta


def download_rrfs_time_window(
    start_dt: datetime, end_dt: datetime,
    temp_levels: List[int] = None,
    interval_minutes: int = 60,
    max_workers: int = 4
) -> Dict[int, List[Tuple[datetime, Path]]]:
    """
    Download RRFS reflectivity data for a time window (legacy interface).

    Kept for backwards compatibility. Prefer download_rrfs_cycle() for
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

    logger.info(f"Downloading {len(tasks)} RRFS files "
                f"({len(times)} times x {len(temp_levels)} levels)")

    def _download_one(dt, temp):
        if temp == -10:
            return download_rrfs_refd_263k(dt)
        elif temp == -15:
            date_str, cycle_hour, fhr = find_rrfs_cycle_for_time(dt)
            refd_path = _download_refd_263k_fhr(date_str, cycle_hour, fhr)
            layth_path = _download_layth_fhr(date_str, cycle_hour, fhr)
            if not refd_path or not layth_path:
                return _download_refd_4000m_fhr(date_str, cycle_hour, fhr)
            derived_name = f"rrfs_layth258k_{date_str}_{cycle_hour:02d}z_f{fhr:03d}.nc"
            return derive_refd_258k_from_layth(refd_path, layth_path,
                                                config.RRFS_DIR / derived_name)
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
                logger.error(f"RRFS download failed for {temp}C at {dt}: {e}")

    for temp in temp_levels:
        results[temp].sort(key=lambda x: x[0])

    total = sum(len(v) for v in results.values())
    logger.info(f"Downloaded {total} RRFS files")
    return results


__all__ = [
    'download_rrfs_cycle',
    'download_rrfs_time_window',
    'download_rrfs_refd_263k',
    'download_rrfs_258k_fields',
    'find_rrfs_cycle_for_time',
]
