"""
GRIB2 .idx file parser and byte-range download utility.

Parses the inventory (.idx) files that accompany NOAA GRIB2 data on S3,
identifies byte offsets for specific fields, and downloads only the needed
GRIB2 messages via HTTP Range requests. This avoids downloading entire
100-400+ MB files when only a few fields are needed.
"""

from pathlib import Path
from typing import List, Dict, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

import boto3
from botocore import UNSIGNED
from botocore.config import Config

import config
from modules.utils import logger


# Reuse the anonymous S3 client config
_s3_config = Config(signature_version=UNSIGNED, region_name=config.AWS_REGION)
_s3_client = boto3.client('s3', config=_s3_config)


def fetch_idx(bucket: str, key: str) -> str:
    """
    Fetch .idx file contents from S3.

    Args:
        bucket: S3 bucket name
        key: S3 key for the .idx file

    Returns:
        Raw text content of the .idx file
    """
    try:
        response = _s3_client.get_object(Bucket=bucket, Key=key)
        return response['Body'].read().decode('utf-8')
    except Exception as e:
        logger.error(f"Failed to fetch idx {key}: {e}")
        return ''


def parse_idx(idx_text: str) -> List[Dict]:
    """
    Parse GRIB2 .idx file text into structured records.

    Each line format:
        MSG_NUM:BYTE_OFFSET:d=YYYYMMDDHH:VAR:LEVEL:FTIME:

    The end byte of record N is (start_byte of record N+1) - 1.
    The last record's end_byte is set to None (download to EOF).

    Returns:
        List of dicts with keys: msg_num, start_byte, end_byte, var, level,
        ftime, raw_line
    """
    records = []
    lines = [l.strip() for l in idx_text.strip().split('\n') if l.strip()]

    for line in lines:
        parts = line.split(':')
        if len(parts) < 6:
            continue
        try:
            records.append({
                'msg_num': int(parts[0]),
                'start_byte': int(parts[1]),
                'end_byte': None,  # filled in below
                'var': parts[3],
                'level': parts[4],
                'ftime': parts[5],
                'raw_line': line,
            })
        except (ValueError, IndexError):
            continue

    # Compute end bytes from the next record's start
    for i in range(len(records) - 1):
        records[i]['end_byte'] = records[i + 1]['start_byte'] - 1

    return records


def filter_records(records: List[Dict],
                   var_level_pairs: List[Tuple[str, str]]) -> List[Dict]:
    """
    Filter idx records by (variable, level_substring) pairs.

    Args:
        records: Parsed idx records from parse_idx()
        var_level_pairs: List of (variable, level_substring) tuples.
            The level is matched as a substring, so ('REFD', '263 K')
            matches 'REFD' at '263 K level'.

    Returns:
        Matching records
    """
    matched = []
    for rec in records:
        for var, level_sub in var_level_pairs:
            if rec['var'] == var and level_sub in rec['level']:
                matched.append(rec)
                break
    return matched


def get_file_size(bucket: str, key: str) -> Optional[int]:
    """Get the total size of an S3 object."""
    try:
        response = _s3_client.head_object(Bucket=bucket, Key=key)
        return response['ContentLength']
    except Exception as e:
        logger.error(f"Failed to get file size for {key}: {e}")
        return None


def download_byte_ranges(bucket: str, key: str, records: List[Dict],
                         output_path: Path, max_workers: int = 8) -> Optional[Path]:
    """
    Download specified byte ranges from an S3 object and concatenate into
    a single valid GRIB2 file.

    Each GRIB2 message is self-contained (starts with 'GRIB' magic bytes),
    so concatenating extracted messages produces a valid multi-message file
    that cfgrib/xarray can read.

    Args:
        bucket: S3 bucket name
        key: S3 key for the GRIB2 file
        records: Parsed idx records with start_byte and end_byte
        output_path: Where to write the concatenated GRIB2
        max_workers: Parallel range requests

    Returns:
        output_path on success, None on failure
    """
    if not records:
        logger.warning("No records to download")
        return None

    if output_path.exists():
        logger.info(f"Using cached: {output_path.name}")
        return output_path

    # For the last record (end_byte=None), get total file size
    file_size = None
    for rec in records:
        if rec['end_byte'] is None:
            if file_size is None:
                file_size = get_file_size(bucket, key)
            if file_size:
                rec['end_byte'] = file_size - 1

    def _fetch_range(rec):
        """Download a single byte range."""
        range_str = f"bytes={rec['start_byte']}-"
        if rec['end_byte'] is not None:
            range_str = f"bytes={rec['start_byte']}-{rec['end_byte']}"
        response = _s3_client.get_object(
            Bucket=bucket, Key=key, Range=range_str
        )
        return rec['msg_num'], response['Body'].read()

    try:
        # Download ranges in parallel
        chunks = {}
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(_fetch_range, r): r for r in records}
            for future in as_completed(futures):
                msg_num, data = future.result()
                chunks[msg_num] = data

        # Write in message order
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'wb') as f:
            for msg_num in sorted(chunks.keys()):
                f.write(chunks[msg_num])

        total_kb = output_path.stat().st_size / 1024
        logger.info(f"Downloaded {len(records)} records ({total_kb:.0f} KB): "
                     f"{output_path.name}")
        return output_path

    except Exception as e:
        logger.error(f"Byte-range download failed for {key}: {e}")
        if output_path.exists():
            output_path.unlink()
        return None


__all__ = [
    'fetch_idx',
    'parse_idx',
    'filter_records',
    'download_byte_ranges',
]
