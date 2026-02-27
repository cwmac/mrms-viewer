"""
Reflectivity Viewer - Modules Package

Contains all core functionality for downloading, processing, and visualizing
reflectivity data from MRMS (radar), HRRR (model), and RRFS (model).
"""

from modules.download import (
    download_mrms_isotherm,
    download_isotherm_time_window,
    find_nearest_mrms_file
)

from modules.download_hrrr import (
    download_hrrr_cycle,
    download_hrrr_time_window,
    download_hrrr_refd_263k,
    find_hrrr_cycle_for_time,
)

from modules.download_rrfs import (
    download_rrfs_cycle,
    download_rrfs_time_window,
    download_rrfs_refd_263k,
    find_rrfs_cycle_for_time,
)

from modules.processing import (
    load_isotherm_refl,
    load_model_refl,
    load_time_window,
    filter_reflectivity,
    crop_to_bbox
)

from modules.visualization import (
    create_figure,
    create_empty_figure,
)

from modules.reflectivity_derive import (
    derive_refd_258k,
)

from modules.glm_db import (
    init_db as glm_init_db,
    query_flashes,
    query_flashes_time_range,
    prune_old_flashes,
)

from modules.glm_flash import (
    list_glm_files,
    download_and_parse_glm,
    deduplicate_overlap,
    download_glm_time_range,
)

from modules.glm_poller import (
    start_poller as start_glm_poller,
    stop_poller as stop_glm_poller,
)

from modules.visualization import (
    build_lightning_trace_data,
)

from modules.glm_grid import (
    compute_fed,
    compute_flash_count,
    compute_dfed,
    render_grid_png,
    render_grid_contour_png,
    create_transparent_png,
    GRID_COORDINATES,
)

from modules.utils import (
    parse_datetime,
    generate_time_range,
    PerformanceTimer,
    logger
)

__version__ = '4.0.0'

__all__ = [
    # Download — MRMS
    'download_mrms_isotherm',
    'download_isotherm_time_window',
    'find_nearest_mrms_file',

    # Download — HRRR
    'download_hrrr_cycle',
    'download_hrrr_time_window',
    'download_hrrr_refd_263k',
    'find_hrrr_cycle_for_time',

    # Download — RRFS
    'download_rrfs_cycle',
    'download_rrfs_time_window',
    'download_rrfs_refd_263k',
    'find_rrfs_cycle_for_time',

    # Processing
    'load_isotherm_refl',
    'load_model_refl',
    'load_time_window',
    'filter_reflectivity',

    # Derivation
    'derive_refd_258k',

    # Visualization
    'create_figure',
    'create_empty_figure',

    # GLM Lightning
    'glm_init_db',
    'query_flashes',
    'query_flashes_time_range',
    'prune_old_flashes',
    'list_glm_files',
    'download_and_parse_glm',
    'deduplicate_overlap',
    'download_glm_time_range',
    'start_glm_poller',
    'stop_glm_poller',
    'build_lightning_trace_data',

    # GLM Gridded Overlays
    'compute_fed',
    'compute_flash_count',
    'compute_dfed',
    'render_grid_png',
    'render_grid_contour_png',
    'create_transparent_png',
    'GRID_COORDINATES',

    # Utils
    'parse_datetime',
    'generate_time_range',
    'PerformanceTimer',
    'logger'
]
