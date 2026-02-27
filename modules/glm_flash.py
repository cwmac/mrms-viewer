"""
GLM flash data fetcher and parser.

Handles S3 listing, NetCDF parsing, CONUS filtering, and East/West
satellite deduplication for GOES-16 and GOES-18 GLM-L2-LCFA data.
"""

import math
import os
import tempfile
from datetime import datetime, timedelta, timezone
from typing import Optional

import boto3
import netCDF4
import numpy as np
from botocore import UNSIGNED
from botocore.config import Config

import config
from modules.utils import logger

# Anonymous S3 client (same pattern as idx_parser.py)
_s3_config = Config(signature_version=UNSIGNED, region_name=config.AWS_REGION)
_s3_client = boto3.client('s3', config=_s3_config)

# CONUS bounding box
CONUS_LAT_MIN = 20.0
CONUS_LAT_MAX = 55.0
CONUS_LON_MIN = -130.0
CONUS_LON_MAX = -60.0

# Epoch for GLM product_time: seconds since 2000-01-01 12:00:00 UTC
_GOES_EPOCH = datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


# ── Timestamp parsing ────────────────────────────────────────────────────────

def parse_goes_token(token: str) -> datetime:
    """Parse a GOES filename timestamp token like 's20260520400000'.

    Format: [sec]YYYYDDDHHMMSSF (F = tenths of second).
    """
    s = token[1:]  # strip s/e/c prefix
    year = int(s[0:4])
    doy = int(s[4:7])
    hour = int(s[7:9])
    minu = int(s[9:11])
    sec = int(s[11:13])
    tenth = int(s[13:14]) if len(s) > 13 else 0
    dt = datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(
        days=doy - 1, hours=hour, minutes=minu,
        seconds=sec, milliseconds=tenth * 100
    )
    return dt


def parse_glm_filename(key: str) -> Optional[dict]:
    """Parse a GLM S3 key into metadata dict.

    Example key:
      GLM-L2-LCFA/2026/052/04/OR_GLM-L2-LCFA_G16_s20260520400000_e...nc
    """
    try:
        fname = key.split('/')[-1]
        parts = fname.split('_')
        satellite = parts[2]
        start_dt = parse_goes_token(parts[3])
        end_dt = parse_goes_token(parts[4])
        return {
            'key': key,
            'satellite': satellite,
            'start_dt': start_dt,
            'end_dt': end_dt,
            'start_ts': start_dt.timestamp(),
        }
    except Exception as e:
        logger.debug(f"Failed to parse GLM filename {key}: {e}")
        return None


# ── S3 listing ───────────────────────────────────────────────────────────────

def list_glm_files(dt: datetime, satellite: str = None,
                   lookback_minutes: int = 3) -> list[dict]:
    """List GLM files on S3 covering the last lookback_minutes."""
    if satellite is None:
        satellite = config.GOES_EAST_SAT_ID
    bucket = (config.GOES_EAST_GLM_BUCKET
              if satellite == config.GOES_EAST_SAT_ID
              else config.GOES_WEST_GLM_BUCKET)
    results = []

    start_dt = dt - timedelta(minutes=lookback_minutes)
    hours_to_check = set()
    cur = start_dt.replace(minute=0, second=0, microsecond=0)
    while cur <= dt:
        hours_to_check.add((cur.year, cur.timetuple().tm_yday, cur.hour))
        cur += timedelta(hours=1)

    for year, doy, hour in hours_to_check:
        prefix = f"{config.GLM_PRODUCT}/{year}/{doy:03d}/{hour:02d}/"
        try:
            paginator = _s3_client.get_paginator('list_objects_v2')
            for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
                for obj in page.get('Contents', []):
                    meta = parse_glm_filename(obj['Key'])
                    if meta and meta['start_dt'] >= start_dt:
                        results.append(meta)
        except Exception as e:
            logger.warning(f"Failed to list GLM {satellite} {prefix}: {e}")

    return results


# ── NetCDF parsing ───────────────────────────────────────────────────────────

def download_and_parse_glm(key: str, bucket: str,
                           satellite: str) -> list[dict]:
    """Download a GLM NetCDF file from S3 and extract CONUS flashes.

    Returns list of dicts with: flash_time, lat, lon, flash_area,
    quality_flag, satellite.  flash_time is a Unix timestamp (float).
    """
    with tempfile.NamedTemporaryFile(suffix='.nc', delete=False) as f:
        tmp_path = f.name

    try:
        _s3_client.download_file(bucket, key, tmp_path)

        with netCDF4.Dataset(tmp_path, 'r') as nc:
            product_time_sec = float(nc.variables['product_time'][:])
            product_time_dt = _GOES_EPOCH + timedelta(seconds=product_time_sec)

            # netCDF4 auto-applies scale_factor + add_offset
            flash_lat = nc.variables['flash_lat'][:].data.astype(np.float32)
            flash_lon = nc.variables['flash_lon'][:].data.astype(np.float32)
            flash_offset = nc.variables[
                'flash_time_offset_of_first_event'][:].data.astype(np.float64)

            # flash_area in km^2; flash_quality_flag is 0=good
            flash_area = nc.variables['flash_area'][:].data.astype(np.float32)
            if 'flash_quality_flag' in nc.variables:
                flash_qf = nc.variables[
                    'flash_quality_flag'][:].data.astype(np.int8)
            else:
                flash_qf = np.zeros(len(flash_lat), dtype=np.int8)

        if len(flash_lat) == 0:
            return []

        product_ts = product_time_dt.timestamp()
        flash_times = product_ts + flash_offset

        # CONUS spatial filter
        mask = (
            (flash_lat >= CONUS_LAT_MIN) & (flash_lat <= CONUS_LAT_MAX) &
            (flash_lon >= CONUS_LON_MIN) & (flash_lon <= CONUS_LON_MAX)
        )

        if not mask.any():
            return []

        lats = flash_lat[mask]
        lons = flash_lon[mask]
        areas = flash_area[mask]
        qflags = flash_qf[mask]
        times = flash_times[mask]

        flashes = []
        for i in range(len(lats)):
            flashes.append({
                'flash_time': float(times[i]),
                'lat': float(lats[i]),
                'lon': float(lons[i]),
                'flash_area': float(areas[i]),
                'quality_flag': int(qflags[i]),
                'satellite': satellite,
            })

        logger.debug(f"GLM {satellite} {key.split('/')[-1]}: "
                     f"{len(flashes)} CONUS flashes")
        return flashes

    except Exception as e:
        logger.warning(f"Failed to parse GLM file {key}: {e}")
        return []

    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


# ── Deduplication ────────────────────────────────────────────────────────────

def _approx_distance_km(lat1, lon1, lat2, lon2):
    """Fast approximate distance in km using flat-Earth projection."""
    avg_lat_rad = math.radians((lat1 + lat2) / 2.0)
    dlat_km = (lat2 - lat1) * 111.0
    dlon_km = (lon2 - lon1) * 111.0 * math.cos(avg_lat_rad)
    return math.sqrt(dlat_km * dlat_km + dlon_km * dlon_km)


def deduplicate_overlap(east_flashes: list[dict],
                        west_flashes: list[dict]) -> list[dict]:
    """Merge East and West satellite flash lists with overlap-zone dedup.

    East satellite owns east of LON_SPLIT, West owns west. In the
    overlap band, pairs within DEDUP_TIME_SEC and DEDUP_DIST_KM are
    merged. Winner is the satellite whose sub-satellite longitude is
    closer to the flash. Tie-break: smaller flash_area.
    """
    lon_split = config.GLM_LON_SPLIT
    overlap_deg = config.GLM_OVERLAP_DEG
    dedup_time = config.GLM_DEDUP_TIME_SEC
    dedup_dist_km = config.GLM_DEDUP_DIST_KM
    east_subsat = config.GOES_EAST_SUBSAT_LON
    west_subsat = config.GOES_WEST_SUBSAT_LON

    overlap_west = lon_split - overlap_deg
    overlap_east = lon_split + overlap_deg

    def in_overlap(f):
        return overlap_west <= f['lon'] <= overlap_east

    east_clear = [f for f in east_flashes if not in_overlap(f)]
    west_clear = [f for f in west_flashes if not in_overlap(f)]
    east_overlap = [f for f in east_flashes if in_overlap(f)]
    west_overlap = [f for f in west_flashes if in_overlap(f)]

    # Start with all East overlap flashes
    merged_overlap = list(east_overlap)
    west_suppressed = set()

    for i, fe in enumerate(east_overlap):
        for j, fw in enumerate(west_overlap):
            if j in west_suppressed:
                continue
            dt = abs(fe['flash_time'] - fw['flash_time'])
            if dt > dedup_time:
                continue
            dist = _approx_distance_km(
                fe['lat'], fe['lon'], fw['lat'], fw['lon'])
            if dist <= dedup_dist_km:
                # Pick satellite closer to flash location
                avg_lon = (fe['lon'] + fw['lon']) / 2.0
                de = abs(avg_lon - east_subsat)
                dw = abs(avg_lon - west_subsat)
                if dw < de:
                    merged_overlap[i] = fw
                elif dw == de and fw['flash_area'] < fe['flash_area']:
                    merged_overlap[i] = fw
                west_suppressed.add(j)

    # Add non-suppressed West overlap flashes
    for j, fw in enumerate(west_overlap):
        if j not in west_suppressed:
            merged_overlap.append(fw)

    return east_clear + west_clear + merged_overlap


def download_glm_time_range(start_dt: datetime, end_dt: datetime,
                            max_workers: int = 6) -> list[dict]:
    """Download and deduplicate all GLM flashes in a time range.

    Lists all GLM files on S3 for both G16 and G18 satellites covering
    [start_dt, end_dt], downloads/parses them in parallel, deduplicates
    the East/West overlap zone, and returns a flat list of flash dicts.
    """
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor, as_completed

    # Ensure timezone-aware (list_glm_files compares against tz-aware GOES tokens)
    if start_dt.tzinfo is None:
        start_dt = start_dt.replace(tzinfo=timezone.utc)
    if end_dt.tzinfo is None:
        end_dt = end_dt.replace(tzinfo=timezone.utc)

    lookback_min = max(1, int((end_dt - start_dt).total_seconds() / 60) + 1)

    east_id = config.GOES_EAST_SAT_ID
    west_id = config.GOES_WEST_SAT_ID

    east_files = list_glm_files(end_dt, satellite=east_id,
                                lookback_minutes=lookback_min)
    west_files = list_glm_files(end_dt, satellite=west_id,
                                lookback_minutes=lookback_min)

    all_files = []
    for f in east_files:
        all_files.append((f['key'], config.GOES_EAST_GLM_BUCKET, east_id,
                          f['start_ts']))
    for f in west_files:
        all_files.append((f['key'], config.GOES_WEST_GLM_BUCKET, west_id,
                          f['start_ts']))

    if not all_files:
        logger.info("GLM historical: no files found in range")
        return []

    logger.info(f"GLM historical: downloading {len(all_files)} files "
                f"({len(east_files)} {east_id}, {len(west_files)} {west_id})")

    # Download and parse in parallel
    by_time: dict = defaultdict(lambda: {east_id: [], west_id: []})

    def _fetch(args):
        key, bucket, sat, start_ts = args
        flashes = download_and_parse_glm(key, bucket, sat)
        return sat, start_ts, flashes

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_fetch, f) for f in all_files]
        for future in as_completed(futures):
            try:
                sat, start_ts, flashes = future.result()
                by_time[start_ts][sat].extend(flashes)
            except Exception as e:
                logger.warning(f"GLM historical fetch error: {e}")

    # Deduplicate each time group
    all_flashes = []
    for start_ts in sorted(by_time.keys()):
        sat_data = by_time[start_ts]
        merged = deduplicate_overlap(sat_data[east_id], sat_data[west_id])
        all_flashes.extend(merged)

    logger.info(f"GLM historical: {len(all_flashes)} flashes after dedup")
    return all_flashes


__all__ = [
    'parse_goes_token', 'parse_glm_filename', 'list_glm_files',
    'download_and_parse_glm', 'deduplicate_overlap',
    'download_glm_time_range',
]
