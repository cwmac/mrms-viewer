"""
GLM background polling daemon.

Starts a single daemon thread that polls S3 for new GLM files,
downloads and parses them, deduplicates East/West overlap, and
inserts flashes into SQLite. Dash callbacks read concurrently via
WAL mode.
"""

import threading
from collections import defaultdict
from datetime import datetime, timezone

import config
from modules.utils import logger
from modules import glm_db, glm_flash

POLL_INTERVAL_SEC: int = config.GLM_POLL_INTERVAL_SEC
LOOKBACK_MINUTES: int = config.GLM_LOOKBACK_MINUTES
RETENTION_HOURS: float = config.GLM_RETENTION_HOURS

_poller_thread: threading.Thread | None = None
_stop_event = threading.Event()


def _poll_once() -> None:
    """Single poll cycle: list new files, ingest, prune."""
    now = datetime.now(tz=timezone.utc)

    east_id = config.GOES_EAST_SAT_ID
    west_id = config.GOES_WEST_SAT_ID

    east_files = glm_flash.list_glm_files(now, satellite=east_id,
                                           lookback_minutes=LOOKBACK_MINUTES)
    west_files = glm_flash.list_glm_files(now, satellite=west_id,
                                           lookback_minutes=LOOKBACK_MINUTES)

    new_east = [f for f in east_files if not glm_db.is_file_seen(f['key'])]
    new_west = [f for f in west_files if not glm_db.is_file_seen(f['key'])]

    total_new = len(new_east) + len(new_west)
    if total_new == 0:
        logger.debug("GLM poll: no new files")
        return

    logger.info(f"GLM poll: {len(new_east)} new {east_id} files, "
                f"{len(new_west)} new {west_id} files")

    # Group by start timestamp for dedup
    by_time: dict = defaultdict(lambda: {east_id: [], west_id: []})

    for f in new_east:
        bucket = config.GOES_EAST_GLM_BUCKET
        flashes = glm_flash.download_and_parse_glm(f['key'], bucket, east_id)
        by_time[f['start_ts']][east_id].extend(flashes)
        glm_db.mark_file_seen(f['key'], east_id, f['start_ts'])

    for f in new_west:
        bucket = config.GOES_WEST_GLM_BUCKET
        flashes = glm_flash.download_and_parse_glm(f['key'], bucket, west_id)
        by_time[f['start_ts']][west_id].extend(flashes)
        glm_db.mark_file_seen(f['key'], west_id, f['start_ts'])

    total_inserted = 0
    for start_ts, sat_data in by_time.items():
        merged = glm_flash.deduplicate_overlap(
            sat_data[east_id], sat_data[west_id]
        )
        inserted = glm_db.insert_flashes(merged)
        total_inserted += inserted

    if total_inserted:
        logger.info(f"GLM: inserted {total_inserted} flashes")

    # Prune old data
    retention_sec = RETENTION_HOURS * 3600
    cutoff_ts = now.timestamp() - retention_sec
    glm_db.prune_old_flashes(cutoff_ts)
    glm_db.prune_old_seen_files(cutoff_ts)


def _poller_loop() -> None:
    """Main loop for the daemon thread."""
    logger.info(f"GLM poller started (interval={POLL_INTERVAL_SEC}s, "
                f"retention={RETENTION_HOURS}h)")

    while not _stop_event.is_set():
        try:
            _poll_once()
        except Exception as e:
            logger.error(f"GLM poll cycle error: {e}", exc_info=True)

        _stop_event.wait(timeout=POLL_INTERVAL_SEC)

    logger.info("GLM poller stopped.")


def start_poller() -> threading.Thread:
    """Initialize the DB and start the background daemon thread."""
    global _poller_thread

    if _poller_thread is not None and _poller_thread.is_alive():
        logger.debug("GLM poller already running, skipping start.")
        return _poller_thread

    glm_db.init_db()

    _stop_event.clear()
    _poller_thread = threading.Thread(
        target=_poller_loop,
        name='glm-poller',
        daemon=True,
    )
    _poller_thread.start()
    return _poller_thread


def stop_poller() -> None:
    """Signal the poller to stop gracefully."""
    _stop_event.set()


__all__ = ['start_poller', 'stop_poller']
