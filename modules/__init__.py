"""
MRMS Composite Reflectivity Viewer - Modules Package

Contains all core functionality for downloading, processing, and visualizing
MRMS isotherm reflectivity data.
"""

from modules.download import (
    download_mrms_isotherm,
    download_isotherm_time_window,
    find_nearest_mrms_file
)

from modules.processing import (
    load_isotherm_refl,
    load_time_window,
    filter_reflectivity,
    crop_to_bbox
)

from modules.visualization import (
    create_figure,
    create_empty_figure,
)

from modules.utils import (
    parse_datetime,
    generate_time_range,
    PerformanceTimer,
    logger
)

__version__ = '3.0.0'

__all__ = [
    # Download
    'download_mrms_isotherm',
    'download_isotherm_time_window',
    'find_nearest_mrms_file',

    # Processing
    'load_isotherm_refl',
    'load_time_window',
    'filter_reflectivity',

    # Visualization
    'create_figure',
    'create_empty_figure',

    # Utils
    'parse_datetime',
    'generate_time_range',
    'PerformanceTimer',
    'logger'
]
