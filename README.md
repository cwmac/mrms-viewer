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

1. Select a date and start time (UTC)
2. Choose a time window (1-24 hours)
3. Click **Load Data**
4. Use the time bar at the bottom to animate through timesteps

### Controls

| Control | Description |
|---------|-------------|
| **Date / Start (UTC)** | Start of the time window |
| **Hours** | Duration to load (1, 2, 3, 4, 6, 8, 12, or 24h) |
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

These are pre-computed by NOAA, so no HRRR temperature interpolation is needed. Native resolution is ~1 km with ~2-minute updates (sampled at 15-minute intervals).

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

## How It Works

1. **Download** — Fetches MRMS isotherm GRIB2 files from S3 in parallel, using the nearest available file within 120 seconds of each requested timestep.

2. **Process** — Decompresses `.grib2.gz` files (streaming), loads with cfgrib/xarray, converts longitude from 0-360 to -180/180, replaces fill values with NaN.

3. **Render** — Converts each 2D reflectivity grid to a PNG using the NWS color table (16 color bins from 5-75 dBZ). Pixels outside the dBZ range are transparent.

4. **Display** — Plotly Scattermap with the PNG served as a MapLibre image layer. Frame switching replaces the entire layer array via `dash.Patch()`. A background script (`radar.js`) overrides MapLibre's texture filtering to `raster-resampling: nearest` for crisp pixel rendering.

## Troubleshooting

| Problem | Solution |
|---------|----------|
| No data found | Data is typically ~1-2 hours behind real-time. Try an older date. |
| cfgrib import error | Install eccodes: `brew install eccodes` |
| Slow first load | GRIB2 files are downloaded from S3. Subsequent loads use the local cache. |
| Tiles look stale | Delete `data/tiles/*.png` to force re-rendering. |
| Clear all cached data | `rm -rf data/mrms/* data/tiles/*` |
