"""
Utility functions for MRMS Composite Reflectivity Viewer

Provides helper functions for time parsing, cache management, logging, etc.
"""

import os
import logging
from datetime import datetime, timedelta
from pathlib import Path
import hashlib
import json
from typing import Optional, Tuple, List, Dict, Any

import config


# Setup logging
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format=config.LOG_FORMAT
)
logger = logging.getLogger(__name__)


def parse_datetime(date_str: str, time_str: Optional[str] = None) -> datetime:
    """
    Parse date and optional time strings into datetime object.

    Args:
        date_str: Date string (YYYY-MM-DD, YYYYMMDD, or ISO format)
        time_str: Optional time string (HH:MM or HHMM)

    Returns:
        datetime object (UTC)

    Examples:
        parse_datetime('2025-01-15', '12:30') -> datetime(2025, 1, 15, 12, 30)
        parse_datetime('20250115', '1230') -> datetime(2025, 1, 15, 12, 30)
        parse_datetime('2025-01-15T10:30:00') -> datetime(2025, 1, 15, 10, 30)
    """
    # Handle ISO format from DatePickerSingle (e.g., "2026-01-07T09:32:32.812832")
    if 'T' in date_str:
        # Split on 'T' to separate date and time
        date_str = date_str.split('T')[0]

    # Parse date
    if '-' in date_str:
        date_obj = datetime.strptime(date_str, '%Y-%m-%d')
    else:
        date_obj = datetime.strptime(date_str, '%Y%m%d')

    # Parse time if provided
    if time_str:
        if ':' in time_str:
            time_obj = datetime.strptime(time_str, '%H:%M')
        else:
            time_obj = datetime.strptime(time_str, '%H%M')
        date_obj = date_obj.replace(hour=time_obj.hour, minute=time_obj.minute)

    return date_obj


def format_mrms_timestamp(dt: datetime) -> str:
    """
    Format datetime for MRMS filename convention.

    Args:
        dt: datetime object

    Returns:
        Timestamp string in MRMS format (YYYYMMDD-HHMMSS)

    Example:
        datetime(2025, 1, 15, 12, 30, 0) -> '20250115-123000'
    """
    return dt.strftime('%Y%m%d-%H%M%S')


def format_hrrr_cycle_and_fmin(dt: datetime) -> Tuple[str, str]:
    """
    Convert datetime to HRRR cycle and forecast minute.

    Args:
        dt: datetime object

    Returns:
        Tuple of (cycle, forecast_minute) as strings

    Examples:
        datetime(2025, 1, 15, 12, 0) -> ('12', '00')
        datetime(2025, 1, 15, 12, 15) -> ('12', '15')
        datetime(2025, 1, 15, 12, 30) -> ('12', '30')
    """
    cycle = dt.strftime('%H')
    minute = dt.minute

    # HRRR subhourly has forecasts at 00, 15, 30, 45 minutes
    valid_minutes = [0, 15, 30, 45]
    if minute not in valid_minutes:
        # Round to nearest valid minute
        minute = min(valid_minutes, key=lambda x: abs(x - minute))

    return cycle, f'{minute:02d}'


def generate_time_range(start_dt: datetime, end_dt: datetime,
                       interval_minutes: int = 15) -> List[datetime]:
    """
    Generate list of datetime objects at specified interval.

    Args:
        start_dt: Start datetime
        end_dt: End datetime
        interval_minutes: Time interval in minutes (default: 15)

    Returns:
        List of datetime objects

    Example:
        generate_time_range(
            datetime(2025, 1, 15, 12, 0),
            datetime(2025, 1, 15, 13, 0),
            15
        ) -> [datetime(12:00), datetime(12:15), datetime(12:30),
              datetime(12:45), datetime(13:00)]
    """
    times = []
    current = start_dt

    while current <= end_dt:
        times.append(current)
        current += timedelta(minutes=interval_minutes)

    return times


def get_cache_key(*args, **kwargs) -> str:
    """
    Generate unique cache key from arguments.

    Args:
        *args: Positional arguments
        **kwargs: Keyword arguments

    Returns:
        MD5 hash string

    Example:
        get_cache_key('mrms', '2025-01-15', '12:00', temp=-10)
    """
    # Create string representation of all arguments
    key_str = '_'.join(str(arg) for arg in args)
    key_str += '_'.join(f'{k}={v}' for k, v in sorted(kwargs.items()))

    # Return MD5 hash
    return hashlib.md5(key_str.encode()).hexdigest()


def check_cache(cache_path: Path, max_age_hours: Optional[int] = None) -> bool:
    """
    Check if cached file exists and is not too old.

    Args:
        cache_path: Path to cached file
        max_age_hours: Maximum age in hours (None = no age check)

    Returns:
        True if cache is valid, False otherwise
    """
    if not cache_path.exists():
        return False

    if max_age_hours is not None:
        file_age = datetime.now() - datetime.fromtimestamp(cache_path.stat().st_mtime)
        if file_age > timedelta(hours=max_age_hours):
            logger.info(f"Cache expired: {cache_path}")
            return False

    return True


def cleanup_old_files(directory: Path, older_than_days: int = 30):
    """
    Remove files older than specified number of days.

    Args:
        directory: Directory to clean
        older_than_days: Remove files older than this many days
    """
    if not directory.exists():
        return

    cutoff_time = datetime.now() - timedelta(days=older_than_days)
    removed_count = 0

    for filepath in directory.rglob('*'):
        if filepath.is_file():
            file_mtime = datetime.fromtimestamp(filepath.stat().st_mtime)
            if file_mtime < cutoff_time:
                filepath.unlink()
                removed_count += 1
                logger.debug(f"Removed old file: {filepath}")

    if removed_count > 0:
        logger.info(f"Cleaned up {removed_count} old files from {directory}")


def get_file_size_mb(filepath: Path) -> float:
    """
    Get file size in megabytes.

    Args:
        filepath: Path to file

    Returns:
        File size in MB
    """
    if filepath.exists():
        return filepath.stat().st_size / (1024 * 1024)
    return 0.0


def format_file_size(size_bytes: int) -> str:
    """
    Format file size in human-readable format.

    Args:
        size_bytes: Size in bytes

    Returns:
        Formatted string (e.g., "15.3 MB", "1.2 GB")
    """
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} TB"


def create_bbox_dict(lon_min: float, lon_max: float,
                     lat_min: float, lat_max: float) -> Dict[str, float]:
    """
    Create bounding box dictionary.

    Args:
        lon_min: Minimum longitude
        lon_max: Maximum longitude
        lat_min: Minimum latitude
        lat_max: Maximum latitude

    Returns:
        Dictionary with bbox coordinates
    """
    return {
        'lon_min': lon_min,
        'lon_max': lon_max,
        'lat_min': lat_min,
        'lat_max': lat_max
    }


def validate_bbox(bbox: Dict[str, float]) -> bool:
    """
    Validate bounding box coordinates.

    Args:
        bbox: Bounding box dictionary

    Returns:
        True if valid, False otherwise
    """
    if bbox is None:
        return True

    required_keys = ['lon_min', 'lon_max', 'lat_min', 'lat_max']
    if not all(key in bbox for key in required_keys):
        return False

    if bbox['lon_min'] >= bbox['lon_max']:
        return False
    if bbox['lat_min'] >= bbox['lat_max']:
        return False

    # Check reasonable bounds for CONUS
    if not (-180 <= bbox['lon_min'] <= 180):
        return False
    if not (-180 <= bbox['lon_max'] <= 180):
        return False
    if not (-90 <= bbox['lat_min'] <= 90):
        return False
    if not (-90 <= bbox['lat_max'] <= 90):
        return False

    return True


class PerformanceTimer:
    """Context manager for timing code execution."""

    def __init__(self, name: str = "Operation"):
        self.name = name
        self.start_time = None
        self.end_time = None

    def __enter__(self):
        self.start_time = datetime.now()
        logger.info(f"{self.name} started...")
        return self

    def __exit__(self, *args):
        self.end_time = datetime.now()
        elapsed = (self.end_time - self.start_time).total_seconds()
        logger.info(f"{self.name} completed in {elapsed:.2f} seconds")

    @property
    def elapsed_seconds(self) -> float:
        """Get elapsed time in seconds."""
        if self.start_time and self.end_time:
            return (self.end_time - self.start_time).total_seconds()
        return 0.0


def save_metadata(filepath: Path, metadata: Dict[str, Any]):
    """
    Save metadata JSON file alongside data file.

    Args:
        filepath: Path to data file
        metadata: Dictionary of metadata to save
    """
    metadata_path = filepath.with_suffix('.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2, default=str)


def load_metadata(filepath: Path) -> Optional[Dict[str, Any]]:
    """
    Load metadata JSON file.

    Args:
        filepath: Path to data file

    Returns:
        Metadata dictionary or None if not found
    """
    metadata_path = filepath.with_suffix('.json')
    if metadata_path.exists():
        with open(metadata_path, 'r') as f:
            return json.load(f)
    return None


def round_to_interval(dt: datetime, interval_minutes: int = 15) -> datetime:
    """
    Round datetime to nearest interval.

    Args:
        dt: datetime object
        interval_minutes: Interval in minutes

    Returns:
        Rounded datetime

    Example:
        round_to_interval(datetime(2025, 1, 15, 12, 37), 15)
        -> datetime(2025, 1, 15, 12, 30)
    """
    # Round minutes to nearest interval
    minutes = dt.minute
    rounded_minutes = round(minutes / interval_minutes) * interval_minutes

    # Handle overflow to next hour
    if rounded_minutes >= 60:
        dt = dt.replace(minute=0) + timedelta(hours=1)
    else:
        dt = dt.replace(minute=rounded_minutes, second=0, microsecond=0)

    return dt


# Export commonly used functions
__all__ = [
    'parse_datetime',
    'format_mrms_timestamp',
    'format_hrrr_cycle_and_fmin',
    'generate_time_range',
    'get_cache_key',
    'check_cache',
    'cleanup_old_files',
    'get_file_size_mb',
    'format_file_size',
    'create_bbox_dict',
    'validate_bbox',
    'PerformanceTimer',
    'save_metadata',
    'load_metadata',
    'round_to_interval',
    'logger'
]
