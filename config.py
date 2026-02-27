"""
Configuration file for Reflectivity Viewer

Contains all paths, URLs, and settings for the application.
Supports MRMS (radar), HRRR (model), and RRFS (model) data sources.
"""

from pathlib import Path

# Directory paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / 'data'
MRMS_DIR = DATA_DIR / 'mrms'
HRRR_DIR = DATA_DIR / 'hrrr_refl'
RRFS_DIR = DATA_DIR / 'rrfs_refl'
PROCESSED_DIR = DATA_DIR / 'processed'

# Create directories if they don't exist
for dir_path in [MRMS_DIR, HRRR_DIR, RRFS_DIR, PROCESSED_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Data sources
DATA_SOURCES = ['MRMS', 'HRRR', 'RRFS']
DEFAULT_DATA_SOURCE = 'MRMS'

# NOAA S3 buckets (public, anonymous access)
MRMS_S3_BUCKET = 'noaa-mrms-pds'
HRRR_S3_BUCKET = 'noaa-hrrr-bdp-pds'
RRFS_S3_BUCKET = 'noaa-rrfs-pds'

# AWS S3 settings (public buckets, no authentication needed)
AWS_REGION = 'us-east-1'
AWS_NO_SIGN_REQUEST = True  # For anonymous access to public buckets

# Temperature levels (Celsius)
TEMP_LEVELS = [-10, -15]

# MRMS SeamlessHSR heights (km MSL)
MRMS_HEIGHTS = [
    0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75,
    3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0,
    8.5, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
    17.0, 18.0, 19.0
]

# HRRR pressure levels (mb) - standard isobaric levels
HRRR_PRESSURE_LEVELS = [
    1000, 975, 950, 925, 900, 850, 800, 750, 700, 650,
    600, 550, 500, 450, 400, 350, 300, 250, 200, 150, 100
]

# Dash app settings
DASH_HOST = '0.0.0.0'
DASH_PORT = 8050
DASH_DEBUG = False

# Wgrib2 path (for GRIB2 subsetting)
# User has wgrib2 installed at this location
WGRIB2_PATH = '/Users/cwmac/coding/wgrib2-3.7.0/build/wgrib2/wgrib2'

# Performance settings
USE_CACHE = True
CACHE_MAX_AGE_HOURS = 168  # 7 days for raw data
PROCESSED_CACHE_MAX_AGE_HOURS = 72  # 3 days for processed data
MAX_PARALLEL_DOWNLOADS = 12
MAX_PARALLEL_PROCESSING = 8
ENABLE_LAZY_LOADING = True
PREVIEW_DOWNSAMPLE_FACTOR = 2  # Downsample to every 2nd grid point for preview

# Data temporal resolution
MRMS_NATIVE_RESOLUTION_MIN = 2  # MRMS available every 2 minutes
HRRR_SUBHOURLY_RESOLUTION_MIN = 15  # HRRR subhourly every 15 minutes
DEFAULT_SAMPLING_INTERVAL_MIN = 15  # Default: match HRRR resolution

# Reflectivity settings
DEFAULT_MIN_DBZ = 0
DEFAULT_MAX_DBZ = 80
REFLECTIVITY_COLORSCALE = 'Jet'  # Standard radar colorscale

# Geographic settings (CONUS)
DEFAULT_MAP_CENTER_LAT = 37.0902
DEFAULT_MAP_CENTER_LON = -95.7129
DEFAULT_MAP_ZOOM = 4

# Map style options
MAP_STYLE = 'open-street-map'  # Options: 'open-street-map', 'carto-positron', 'stamen-terrain'

# Geographic region presets (matching SPC mesoanalysis sectors)
REGION_PRESETS = {
    'Northwest': {'lon_min': -129.33, 'lon_max': -100.94, 'lat_min': 35.84, 'lat_max': 52.29},
    'Southwest': {'lon_min': -125.67, 'lon_max': -101.12, 'lat_min': 27.26, 'lat_max': 43.36},
    'Great Basin': {'lon_min': -122.10, 'lon_max': -99.90, 'lat_min': 33.48, 'lat_max': 46.91},
    'Northern Plains': {'lon_min': -109.69, 'lon_max': -84.06, 'lat_min': 37.62, 'lat_max': 50.17},
    'Central Plains': {'lon_min': -108.42, 'lon_max': -86.25, 'lat_min': 31.26, 'lat_max': 43.30},
    'Southern Plains': {'lon_min': -109.04, 'lon_max': -84.87, 'lat_min': 24.34, 'lat_max': 38.32},
    'Midwest': {'lon_min': -103.22, 'lon_max': -79.42, 'lat_min': 31.95, 'lat_max': 45.53},
    'Great Lakes': {'lon_min': -96.27, 'lon_max': -74.20, 'lat_min': 37.77, 'lat_max': 50.32},
    'Northeast': {'lon_min': -89.54, 'lon_max': -64.04, 'lat_min': 36.11, 'lat_max': 51.31},
    'Mid-Atlantic': {'lon_min': -92.50, 'lon_max': -70.79, 'lat_min': 29.49, 'lat_max': 43.60},
    'Southeast': {'lon_min': -97.05, 'lon_max': -73.74, 'lat_min': 22.18, 'lat_max': 38.09},
    'Custom': 'custom',
}

REGION_MAP_CENTERS = {
    'Northwest': {'lat': 41.90, 'lon': -116.40, 'zoom': 5},
    'Southwest': {'lat': 33.07, 'lon': -114.67, 'zoom': 5},
    'Great Basin': {'lat': 38.35, 'lon': -112.30, 'zoom': 5},
    'Northern Plains': {'lat': 42.38, 'lon': -99.85, 'zoom': 5},
    'Central Plains': {'lat': 35.70, 'lon': -99.86, 'zoom': 5},
    'Southern Plains': {'lat': 29.50, 'lon': -99.70, 'zoom': 5},
    'Midwest': {'lat': 37.20, 'lon': -94.60, 'zoom': 5},
    'Great Lakes': {'lat': 42.80, 'lon': -88.80, 'zoom': 5},
    'Northeast': {'lat': 42.50, 'lon': -80.90, 'zoom': 5},
    'Mid-Atlantic': {'lat': 35.20, 'lon': -85.10, 'zoom': 5},
    'Southeast': {'lat': 28.45, 'lon': -89.20, 'zoom': 5},
}

# Logging settings
LOG_LEVEL = 'INFO'
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

# NetCDF compression settings
NETCDF_COMPRESSION = True
NETCDF_COMPLEVEL = 5  # Compression level (1-9, higher = more compression)

# Download retry settings
DOWNLOAD_MAX_RETRIES = 3
DOWNLOAD_TIMEOUT_SECONDS = 120

# MRMS pre-computed isotherm reflectivity products (no HRRR interpolation needed)
MRMS_ISOTHERM_PRODUCTS = {
    -10: 'Reflectivity_-10C_00.50',
    -15: 'Reflectivity_-15C_00.50',
}

# Temporal tolerance for finding nearest MRMS file (seconds)
MRMS_TIME_TOLERANCE_SEC = 120

# Time window defaults (for UI)
DEFAULT_TIME_WINDOW_HOURS = 1
MAX_TIME_WINDOW_HOURS = 24

# Preview mode settings
PREVIEW_MODE_ENABLED = True
PREVIEW_GRID_SPACING_KM = 5  # Approx grid spacing in preview mode

# Cache cleanup settings
AUTO_CLEANUP_ENABLED = True
CLEANUP_OLDER_THAN_DAYS = 7

# Performance monitoring
ENABLE_PERFORMANCE_METRICS = True
SHOW_DOWNLOAD_SIZES = True
SHOW_PROCESSING_TIME = True

# Error handling
RAISE_ON_MISSING_DATA = False  # If True, raise error when data not found; if False, show warning
INTERPOLATION_FILL_VALUE = float('nan')  # Value to use when interpolation out of bounds

# HRRR model settings
HRRR_CYCLE_LATENCY_HOURS = 1.5  # Time after cycle init before data is available on S3
HRRR_FORECAST_HOURS_STANDARD = 18
HRRR_FORECAST_HOURS_EXTENDED = 48  # Extended runs at 00/06/12/18 UTC
HRRR_EXTENDED_CYCLE_HOURS = [0, 6, 12, 18]  # Cycles with extended forecast range

# RRFS model settings
RRFS_CYCLE_HOURS = [0, 6, 12, 18]  # Available initialization hours (UTC)
RRFS_FORECAST_HOURS_MAJOR = 84
RRFS_FORECAST_HOURS_MINOR = 18

# Per-source temporal intervals (minutes)
SOURCE_INTERVALS = {
    'MRMS': {'latest': 2, 'historical': 15},
    'HRRR': {'latest': 60, 'historical': 60},
    'RRFS': {'latest': 60, 'historical': 60},
}

# Reflectivity derivation constants (Smith 1984 / WRF UPP)
# Snow density tuned so derived -15C/-10C ratio ≈ 0.88 (matches MRMS obs)
REFL_DERIVE_SNOW_DENSITY = 400.0    # kg/m^3
REFL_DERIVE_GRAUPEL_DENSITY = 400.0  # kg/m^3

# LAYTH-based -15C derivation
REFL_LAYTH_ALPHA_DBZ_PER_KM = 4.0   # dBZ reduction per km of layer thickness
REFL_LAYTH_MIN_DBZ = 5.0             # suppress noise below this in derived output

# RRFS 4000m AGL calibration offset (dBZ).
# RRFS encodes reflectivity as 'rare' (Radar reflectivity) which reads ~4 dBZ
# higher at 4000m AGL than HRRR's 'refd' (Derived radar reflectivity).
# Subtracting this offset aligns the RRFS -15C/-10C echo ratio with HRRR.
RRFS_4KM_DBZ_OFFSET = 4.0

# GLM Lightning settings
# GOES-16 was decommissioned April 2025; GOES-19 is now GOES-East
GOES_EAST_GLM_BUCKET = 'noaa-goes19'
GOES_WEST_GLM_BUCKET = 'noaa-goes18'
GOES_EAST_SAT_ID = 'G19'
GOES_WEST_SAT_ID = 'G18'
GLM_PRODUCT = 'GLM-L2-LCFA'
GLM_POLL_INTERVAL_SEC = 45
GLM_LOOKBACK_MINUTES = 6
GLM_RETENTION_HOURS = 2.0
GLM_LON_SPLIT = -105.0
GLM_OVERLAP_DEG = 10.0
GLM_DEDUP_TIME_SEC = 0.5
GLM_DEDUP_DIST_KM = 10.0
GOES_EAST_SUBSAT_LON = -75.2
GOES_WEST_SUBSAT_LON = -137.2
GLM_LIGHTNING_ENABLED_DEFAULT = True

# GLM gridded overlay settings
GLM_GRID_LAT_MIN = 20.0
GLM_GRID_LAT_MAX = 55.0
GLM_GRID_LON_MIN = -130.0
GLM_GRID_LON_MAX = -60.0
GLM_GRID_SPACING_DEG = 0.05    # ~5.5 km
GLM_GRID_ROWS = 700            # (55-20)/0.05
GLM_GRID_COLS = 1400           # (-60-(-130))/0.05
