# MRMS Reflectivity Viewer

Interactive web application for viewing NOAA MRMS (Multi-Radar Multi-Sensor) reflectivity data at constant temperature surfaces (-10C and -15C). Full-screen map with floating controls, inspired by the [NSSL MRMS Product Viewer](https://mrms.nssl.noaa.gov/qvs/product_viewer/).

## Features

- Full-screen dark-themed map with NWS reflectivity color table
- Pre-computed MRMS isotherm reflectivity products (-10C and -15C)
- Time animation with play/pause, step controls, and dwell on last frame
- dBZ range filtering and overlay opacity control
- Preview mode for faster loading (2x downsampling)
- Parallel downloads and GRIB2 processing from NOAA AWS S3
- Pre-rendered PNG tiles with browser and server caching

## Prerequisites

- Python 3.8+
- [eccodes](https://confluence.ecmwf.int/display/ECC) C library (required by cfgrib)

```bash
# macOS
brew install eccodes

# Ubuntu/Debian
sudo apt-get install libeccodes-dev

# Conda
conda install -c conda-forge eccodes
```

## Setup

```bash
cd mrms-viewer
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python app.py
```

Open http://localhost:8050

1. Click **Load Latest** for the most recent data, or set a date/time and click **Load Historical**
2. Use the time bar at the bottom to animate through timesteps

### Controls

| Control | Description |
|---------|-------------|
| **Date / Start (UTC)** | Start of the time window |
| **Hours** | Duration to load (30m, 1, 2, 3, 4, 6, 8, 12, or 24h) |
| **Level** | Temperature isotherm (-10C or -15C) |
| **dBZ Range** | Filter visible reflectivity values |
| **Preview** | Enable 2x downsampling for faster loads |
| **Opacity** | Adjust radar overlay transparency |
| **Play/Pause** | Animate through timesteps (500ms interval, 1.5s dwell on last frame) |

## Data Source

All data is downloaded from the public NOAA MRMS S3 bucket (`s3://noaa-mrms-pds`) with anonymous access — no AWS credentials required.

Products used:
- `Reflectivity_-10C_00.50` — Reflectivity at the -10C isotherm
- `Reflectivity_-15C_00.50` — Reflectivity at the -15C isotherm

These are pre-computed by NOAA, so no HRRR temperature interpolation is needed. Native resolution is ~1 km with ~2-minute updates. Load Latest uses 2-minute intervals; Load Historical uses 15-minute intervals.

Data is cached locally for 7 days. Rendered tiles are served with immutable HTTP cache headers.

## Project Structure

```
mrms-viewer/
  app.py              Main Dash application
  config.py           Paths, URLs, and tunable settings
  requirements.txt    Python dependencies
  modules/
    __init__.py        Package exports
    download.py        MRMS data download from NOAA S3
    processing.py      GRIB2 loading, cropping, filtering
    visualization.py   Plotly figure and PNG tile rendering
    utils.py           Logging, timing, helpers
  assets/
    styles.css         Full-screen map and floating panel styles
    radar.js           MapLibre nearest-neighbor resampling override
  data/                Local data cache (gitignored)
    mrms/              Raw GRIB2 files
    tiles/             Pre-rendered PNG radar overlay tiles
```

## Configuration

Key settings in `config.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `DASH_PORT` | 8050 | Web server port |
| `TEMP_LEVELS` | [-10, -15] | Isotherm levels (Celsius) |
| `MAX_PARALLEL_DOWNLOADS` | 4 | Concurrent S3 downloads |
| `MAX_PARALLEL_PROCESSING` | 4 | Concurrent GRIB2 file loading |
| `PREVIEW_DOWNSAMPLE_FACTOR` | 2 | Grid point skip in preview mode |
| `DEFAULT_TIME_WINDOW_HOURS` | 1 | Default time window duration |
| `CACHE_MAX_AGE_HOURS` | 168 | Raw data cache lifetime (7 days) |

## Using the Data Modules Standalone

The download and processing modules can be used independently of the Dash viewer — for example, to feed MRMS reflectivity data into your own dashboard or analysis pipeline.

### Prerequisites

Same as above: Python 3.8+, eccodes, and `pip install -r requirements.txt`. Then make sure the `mrms-viewer` directory is on your Python path or run scripts from the project root.

### Load Latest Data (Real-Time)

Grab the most recent 30 minutes of MRMS data at native 2-minute resolution:

```python
from datetime import datetime, timedelta
from modules.download import download_isotherm_time_window
from modules.processing import load_time_window, filter_reflectivity

# Download the last 30 min at 2-min intervals
now = datetime.utcnow()
start = now - timedelta(minutes=30)

downloaded = download_isotherm_time_window(
    start_dt=start,
    end_dt=now,
    temp_levels=[-10],        # -10C isotherm (or [-15], or both [-10, -15])
    interval_minutes=2,       # 2 min = MRMS native cadence
    max_workers=4,
)

# Load GRIB2 files into xarray DataArrays
data = load_time_window(downloaded, preview_mode=False)

# data[-10] is a list of xr.DataArray, one per timestep
for i, da in enumerate(data[-10]):
    print(f"Frame {i}: shape={da.shape}, "
          f"lat=[{da.latitude.values.min():.1f}, {da.latitude.values.max():.1f}], "
          f"lon=[{da.longitude.values.min():.1f}, {da.longitude.values.max():.1f}]")
```

### Load Historical Data

Load a specific time window at 15-minute intervals:

```python
from datetime import datetime
from modules.download import download_isotherm_time_window
from modules.processing import load_time_window

start = datetime(2025, 5, 2, 18, 0)  # 2025-05-02 18:00 UTC
end = datetime(2025, 5, 2, 20, 0)    # 2 hour window

downloaded = download_isotherm_time_window(
    start_dt=start,
    end_dt=end,
    temp_levels=[-10, -15],   # Both isotherms
    interval_minutes=15,      # 15 min for historical
    max_workers=4,
)

data = load_time_window(downloaded)

print(f"-10C frames: {len(data[-10])}")
print(f"-15C frames: {len(data[-15])}")
```

### Temperature Isotherms

Two pre-computed NOAA products are available — no HRRR interpolation needed:

| Level | Product Name | Description |
|-------|-------------|-------------|
| `-10` | `Reflectivity_-10C_00.50` | Reflectivity at the -10C isotherm |
| `-15` | `Reflectivity_-15C_00.50` | Reflectivity at the -15C isotherm |

Pass `temp_levels=[-10]`, `temp_levels=[-15]`, or `temp_levels=[-10, -15]` to download one or both.

### dBZ Range Filtering

Filter reflectivity values to a specific dBZ range (e.g., only show 20-60 dBZ). Values outside the range become NaN:

```python
from modules.processing import filter_reflectivity

da = data[-10][0]  # First timestep, -10C

# Keep only 20-60 dBZ (hail/convective signatures)
filtered = filter_reflectivity(da, min_dbz=20, max_dbz=60)

# Or just set a minimum threshold
filtered = filter_reflectivity(da, min_dbz=35)
```

### Cropping to a Region

Subset the data to a geographic bounding box:

```python
from modules.processing import crop_to_bbox

da = data[-10][0]

# Crop to central Oklahoma
cropped = crop_to_bbox(da,
    lat_min=34.0, lat_max=37.0,
    lon_min=-99.0, lon_max=-96.0,
    padding=0.5,  # Extra margin in degrees
)
```

### Working with the DataArrays

Each frame is a standard `xarray.DataArray` with `latitude` and `longitude` coordinates:

```python
import numpy as np

da = data[-10][0]

# Raw numpy array of reflectivity values (dBZ)
values = da.values                    # shape: (3500, 7000) for full CONUS

# Coordinate arrays
lats = da.latitude.values             # 1D array of latitudes
lons = da.longitude.values            # 1D array of longitudes

# Basic stats (ignoring NaN)
print(f"Max dBZ: {np.nanmax(values):.1f}")
print(f"Coverage: {np.count_nonzero(~np.isnan(values))} pixels with data")
```

### Rendering to PNG

Convert a reflectivity array to a PNG image using the NWS color table:

```python
from modules.visualization import refl_to_png

da = data[-10][0]
url = refl_to_png(
    da.values,
    min_refl=0,       # Min dBZ to render
    max_refl=80,      # Max dBZ to render
    tile_id="my_tile", # Unique filename (saved to data/tiles/)
)
# Returns: "/tiles/my_tile.png"
```

### Key Functions Reference

| Function | Module | Description |
|----------|--------|-------------|
| `download_isotherm_time_window()` | `modules.download` | Download GRIB2 files from S3 for a time range |
| `download_mrms_isotherm()` | `modules.download` | Download a single timestep |
| `load_time_window()` | `modules.processing` | Load downloaded files into xarray DataArrays |
| `load_isotherm_refl()` | `modules.processing` | Load a single GRIB2 file |
| `filter_reflectivity()` | `modules.processing` | Apply min/max dBZ thresholds |
| `crop_to_bbox()` | `modules.processing` | Crop to lat/lon bounding box |
| `refl_to_png()` | `modules.visualization` | Render reflectivity array to PNG |
| `get_coordinates()` | `modules.visualization` | Get corner coords for map overlay |

## How It Works

1. **Download** — Fetches MRMS isotherm GRIB2 files from S3 in parallel, using the nearest available file within 120 seconds of each requested timestep.

2. **Process** — Decompresses `.grib2.gz` files (streaming), loads with cfgrib/xarray, converts longitude from 0-360 to -180/180, replaces fill values with NaN.

3. **Render** — Converts each 2D reflectivity grid to a PNG using the NWS color table (16 color bins from 5-75 dBZ). Pixels outside the dBZ range are transparent.

4. **Display** — Plotly Scattermap with the PNG served as a MapLibre image layer. Frame switching replaces the entire layer array via `dash.Patch()`. A background script (`radar.js`) overrides MapLibre's texture filtering to `raster-resampling: nearest` for crisp pixel rendering.

## Troubleshooting

| Problem | Solution |
|---------|----------|
| No data found | S3 data is near real-time (~1 min latency). Check that your date/time is in UTC. |
| cfgrib import error | Install eccodes: `brew install eccodes` |
| Slow first load | GRIB2 files are downloaded from S3. Subsequent loads use the local cache. |
| Tiles look stale | Delete `data/tiles/*.png` to force re-rendering. |
| Clear all cached data | `rm -rf data/mrms/* data/tiles/*` |
