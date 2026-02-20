"""
Data download module for MRMS pre-computed isotherm reflectivity from NOAA S3.

Downloads Reflectivity_-10C and Reflectivity_-15C products directly,
eliminating the need for HRRR data and interpolation.
"""

import gzip
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Dict, List, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import boto3
from botocore import UNSIGNED
from botocore.config import Config
from tqdm import tqdm

import config
from modules.utils import (
    format_mrms_timestamp,
    check_cache,
    get_file_size_mb,
    format_file_size,
    PerformanceTimer,
    logger,
    generate_time_range
)


# Initialize S3 client for anonymous access (public buckets)
s3_config = Config(
    signature_version=UNSIGNED,
    region_name=config.AWS_REGION
)
s3_client = boto3.client('s3', config=s3_config)


def download_from_s3(bucket: str, key: str, output_path: Path,
                     show_progress: bool = True) -> bool:
    """Download file from S3 bucket."""
    try:
        response = s3_client.head_object(Bucket=bucket, Key=key)
        file_size = response['ContentLength']

        if show_progress:
            with tqdm(total=file_size, unit='B', unit_scale=True,
                     desc=f"Downloading {output_path.name}") as pbar:
                def callback(bytes_amount):
                    pbar.update(bytes_amount)
                s3_client.download_file(bucket, key, str(output_path),
                                       Callback=callback)
        else:
            s3_client.download_file(bucket, key, str(output_path))

        logger.info(f"Downloaded {format_file_size(file_size)}: {output_path.name}")
        return True

    except Exception as e:
        logger.error(f"Failed to download {key}: {str(e)}")
        return False


def find_nearest_mrms_file(dt: datetime, product: str,
                           tolerance_sec: int = 120) -> Optional[str]:
    """
    Find the nearest MRMS file on S3 to the requested datetime.

    MRMS files have irregular timestamps (~every 2 min). This lists files
    in the target hour and returns the S3 key of the closest match.
    """
    date_str = dt.strftime('%Y%m%d')
    hour_str = dt.strftime('%H')
    prefix = f'CONUS/{product}/{date_str}/MRMS_{product}_{date_str}-{hour_str}'

    try:
        result = s3_client.list_objects_v2(
            Bucket=config.MRMS_S3_BUCKET,
            Prefix=prefix,
            MaxKeys=100
        )

        if 'Contents' not in result or not result['Contents']:
            logger.warning(f"No MRMS files found for {dt} with prefix {prefix}")
            return None

        # Parse timestamps and find nearest
        best_key = None
        best_diff = timedelta(seconds=tolerance_sec + 1)

        for obj in result['Contents']:
            key = obj['Key']
            # Extract timestamp from filename: ...YYYYMMDD-HHMMSS.grib2.gz
            fname = key.split('/')[-1]
            ts_str = fname.split(f'{product}_')[1].split('.grib2')[0]
            try:
                file_dt = datetime.strptime(ts_str, '%Y%m%d-%H%M%S')
            except ValueError:
                continue

            diff = abs(file_dt - dt)
            if diff < best_diff:
                best_diff = diff
                best_key = key

        if best_key and best_diff.total_seconds() <= tolerance_sec:
            return best_key
        else:
            logger.warning(f"No MRMS file within {tolerance_sec}s of {dt}")
            return None

    except Exception as e:
        logger.error(f"Failed to list MRMS files: {str(e)}")
        return None


def download_mrms_isotherm(dt: datetime, temp_level: int,
                           output_dir: Optional[Path] = None,
                           use_cache: bool = True) -> Optional[Path]:
    """
    Download pre-computed MRMS isotherm reflectivity product.

    Args:
        dt: Datetime (UTC)
        temp_level: Temperature level (-10 or -15)
        output_dir: Output directory (default: config.MRMS_DIR)
        use_cache: Check cache before downloading

    Returns:
        Path to downloaded .grib2.gz file or None
    """
    if output_dir is None:
        output_dir = config.MRMS_DIR

    product = config.MRMS_ISOTHERM_PRODUCTS.get(temp_level)
    if product is None:
        logger.error(f"No product configured for {temp_level}C")
        return None

    # Check cache using a glob pattern for this product/hour
    date_str = dt.strftime('%Y%m%d')
    hour_min = dt.strftime('%H%M')
    cache_pattern = f'MRMS_{product}_{date_str}-{hour_min}*.grib2.gz'
    existing = list(output_dir.glob(cache_pattern))
    if use_cache and existing:
        # Find closest cached file
        for cached in existing:
            if check_cache(cached, config.CACHE_MAX_AGE_HOURS):
                logger.info(f"Using cached: {cached.name}")
                return cached

    # Find nearest file on S3
    s3_key = find_nearest_mrms_file(dt, product,
                                     config.MRMS_TIME_TOLERANCE_SEC)
    if s3_key is None:
        return None

    filename = s3_key.split('/')[-1]
    output_path = output_dir / filename

    # Check if this exact file is cached
    if use_cache and check_cache(output_path, config.CACHE_MAX_AGE_HOURS):
        logger.info(f"Using cached: {filename}")
        return output_path

    success = download_from_s3(config.MRMS_S3_BUCKET, s3_key, output_path,
                               show_progress=False)
    return output_path if success else None


def download_isotherm_time_window(
    start_dt: datetime, end_dt: datetime,
    temp_levels: List[int] = None,
    interval_minutes: int = 15,
    max_workers: int = 4
) -> Dict[int, List[Tuple[datetime, Path]]]:
    """
    Download pre-computed isotherm reflectivity for a time window.

    Returns:
        Dict mapping temp_level to list of (datetime, file_path) tuples,
        sorted chronologically.
    """
    if temp_levels is None:
        temp_levels = config.TEMP_LEVELS

    times = generate_time_range(start_dt, end_dt, interval_minutes)
    results = {t: [] for t in temp_levels}

    # Build all download tasks
    tasks = []
    for dt in times:
        for temp in temp_levels:
            tasks.append((dt, temp))

    logger.info(f"Downloading {len(tasks)} isotherm files "
                f"({len(times)} times x {len(temp_levels)} levels)")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        for dt, temp in tasks:
            f = executor.submit(download_mrms_isotherm, dt, temp)
            futures[f] = (dt, temp)

        for future in as_completed(futures):
            dt, temp = futures[future]
            try:
                path = future.result()
                if path:
                    results[temp].append((dt, path))
            except Exception as e:
                logger.error(f"Download failed for {temp}C at {dt}: {str(e)}")

    # Sort each level chronologically
    for temp in temp_levels:
        results[temp].sort(key=lambda x: x[0])

    total = sum(len(v) for v in results.values())
    logger.info(f"Downloaded {total} isotherm files")

    return results
