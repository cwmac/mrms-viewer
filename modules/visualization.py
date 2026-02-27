"""
Visualization module for creating interactive Plotly figures.

Renders reflectivity data as raster image overlays on dark-themed
maps using Plotly's Scattermap (Plotly 6.x API).
"""

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import xarray as xr
from PIL import Image

import config
from modules.utils import logger


# Directory for generated tile images
TILES_DIR = config.DATA_DIR / 'tiles'
TILES_DIR.mkdir(parents=True, exist_ok=True)

# NWS reflectivity color table: (dBZ threshold, R, G, B)
_NWS_COLORS = [
    (5,  4, 233, 231),    # Light cyan
    (10, 1, 159, 244),    # Blue
    (15, 3,   0, 244),    # Dark blue
    (20, 2, 253,   2),    # Green
    (25, 1, 197,   1),    # Dark green
    (30, 0, 142,   0),    # Darker green
    (35, 253, 248, 2),    # Yellow
    (40, 229, 188, 0),    # Gold
    (45, 253, 149, 0),    # Orange
    (50, 253,   0, 0),    # Red
    (55, 212,   0, 0),    # Dark red
    (60, 188,   0, 0),    # Darker red
    (65, 248,   0, 253),  # Magenta
    (70, 152,  84, 198),  # Purple
    (75, 253, 253, 253),  # White
]


def _build_nws_lut():
    """Build a 256-entry RGBA lookup table mapping dBZ index to colors."""
    lut = np.zeros((256, 4), dtype=np.uint8)
    for i in range(256):
        dbz = i * 75.0 / 255.0
        if dbz < 5:
            continue
        r, g, b = _NWS_COLORS[-1][1], _NWS_COLORS[-1][2], _NWS_COLORS[-1][3]
        for j in range(len(_NWS_COLORS) - 1):
            lo_dbz, lr, lg, lb = _NWS_COLORS[j]
            hi_dbz, hr, hg, hb = _NWS_COLORS[j + 1]
            if lo_dbz <= dbz < hi_dbz:
                t = (dbz - lo_dbz) / (hi_dbz - lo_dbz)
                r = int(lr + t * (hr - lr))
                g = int(lg + t * (hg - lg))
                b = int(lb + t * (hb - lb))
                break
        lut[i] = [r, g, b, 210]
    return lut


_NWS_LUT = _build_nws_lut()

def build_lightning_trace_data(rows, now_ts: float = None) -> dict:
    """Convert DB rows to arrays for dash.Patch() update of trace index 1.

    Age-based coloring + quality filtering:
      0-60s: bright yellow, opacity 0.9
      60-180s: dimmer yellow, opacity 0.6
      180-300s: faded, opacity 0.3

    Returns dict with keys: lat, lon, marker_color, marker_opacity.
    """
    if not rows:
        return {'lat': [], 'lon': [], 'marker_color': [],
                'marker_opacity': []}

    import time as _time
    if now_ts is None:
        now_ts = _time.time()

    lats = []
    lons = []
    colors = []
    opacities = []

    for r in rows:
        # Quality filter: only show quality_flag == 0 for raw display
        if r['quality_flag'] != 0:
            continue

        age = now_ts - r['flash_time']
        if age < 60:
            color = 'rgb(0, 255, 255)'
            opacity = 0.9
        elif age < 180:
            color = 'rgb(0, 210, 230)'
            opacity = 0.6
        else:
            color = 'rgb(0, 160, 190)'
            opacity = 0.3

        lats.append(float(r['lat']))
        lons.append(float(r['lon']))
        colors.append(color)
        opacities.append(opacity)

    return {'lat': lats, 'lon': lons, 'marker_color': colors,
            'marker_opacity': opacities}


def _reproject_to_mercator(rgba: np.ndarray, lat_arr: np.ndarray) -> np.ndarray:
    """Resample RGBA image from equirectangular to Web Mercator row spacing.

    MapLibre distributes image rows evenly in Mercator y-space.  If the
    source image has rows evenly spaced in latitude, the overlay shifts
    north by up to ~240 km at mid-CONUS.  This resamples so rows are
    evenly spaced in Mercator y, eliminating the distortion.

    Args:
        rgba: (H, W, 4) uint8 array.
        lat_arr: 1-D latitude array, length H, must be monotonically
                 descending (north → south, matching row order).

    Returns:
        Resampled RGBA array, same shape.
    """
    n_rows = rgba.shape[0]
    lat_rad = np.radians(lat_arr)
    src_merc_y = np.log(np.tan(np.pi / 4 + lat_rad / 2))

    # Target: evenly spaced Mercator y from north (max) to south (min)
    dst_merc_y = np.linspace(src_merc_y[0], src_merc_y[-1], n_rows)

    # Map each target row to a fractional source row via Mercator y
    # np.interp needs increasing x, so flip (south-to-north)
    src_rows = np.arange(n_rows, dtype=np.float64)
    src_merc_flip = src_merc_y[::-1]
    src_rows_flip = src_rows[::-1]
    dst_src_rows = np.interp(dst_merc_y, src_merc_flip, src_rows_flip)

    # Nearest-neighbour keeps crisp radar pixels
    idx = np.clip(np.round(dst_src_rows).astype(int), 0, n_rows - 1)
    return rgba[idx, :, :]


def refl_to_png(refl: np.ndarray, min_refl: float, max_refl: float,
                tile_id: str, lat_arr: np.ndarray = None) -> str:
    """Render reflectivity array to PNG on disk. Returns URL path.

    If *lat_arr* (1-D, descending) is provided the image is reprojected
    from equirectangular to Web Mercator row spacing so it aligns
    correctly on a MapLibre basemap.
    """
    out_path = TILES_DIR / f"{tile_id}.png"
    if out_path.exists():
        return f"/tiles/{tile_id}.png"

    invalid = np.isnan(refl) | (refl < min_refl) | (refl > max_refl)
    indices = np.clip(refl, 0, 75) * (255.0 / 75.0)
    indices[invalid] = 0
    indices = indices.astype(np.uint8)
    rgba = _NWS_LUT[indices]
    rgba[invalid] = [0, 0, 0, 0]

    # Reproject regular lat/lon grids to Mercator
    if lat_arr is not None and lat_arr.ndim == 1 and len(lat_arr) == rgba.shape[0]:
        rgba = _reproject_to_mercator(rgba, lat_arr)

    img = Image.fromarray(rgba, 'RGBA')
    img.save(str(out_path), format='PNG', compress_level=3)

    size_kb = out_path.stat().st_size / 1024
    logger.info(f"Rendered tile {tile_id}.png "
                f"({refl.shape[0]}x{refl.shape[1]}, {size_kb:.0f} KB)")
    return f"/tiles/{tile_id}.png"


def get_coordinates(refl_data: xr.DataArray):
    """Get geographic corner coordinates for a DataArray.

    Expands by half a grid cell so pixel edges (not centers) define the
    bounding box.  This prevents a systematic shift when the image is
    placed on the map.
    """
    lat = refl_data['latitude'].values
    lon = refl_data['longitude'].values

    lat_min, lat_max = float(lat.min()), float(lat.max())
    lon_min, lon_max = float(lon.min()), float(lon.max())

    # Estimate half-pixel size from coordinate spacing
    if lat.ndim == 1 and len(lat) > 1:
        half_dlat = abs(float(lat[1] - lat[0])) / 2.0
    elif lat.ndim == 2 and lat.shape[0] > 1:
        half_dlat = abs(float(lat[1, 0] - lat[0, 0])) / 2.0
    else:
        half_dlat = 0.0

    if lon.ndim == 1 and len(lon) > 1:
        half_dlon = abs(float(lon[1] - lon[0])) / 2.0
    elif lon.ndim == 2 and lon.shape[1] > 1:
        half_dlon = abs(float(lon[0, 1] - lon[0, 0])) / 2.0
    else:
        half_dlon = 0.0

    return [
        [lon_min - half_dlon, lat_max + half_dlat],  # top-left
        [lon_max + half_dlon, lat_max + half_dlat],  # top-right
        [lon_max + half_dlon, lat_min - half_dlat],  # bottom-right
        [lon_min - half_dlon, lat_min - half_dlat],  # bottom-left
    ]


def create_figure(
    initial_tile_url: str,
    coordinates: list,
    active_temp: int,
    time_str: str,
    opacity: float = 0.85,
) -> go.Figure:
    """
    Create figure with a single image layer on a Scattermap (Plotly 6.x).
    Nearest-neighbor resampling is applied via assets/radar.js.

    Trace index map (colorbars are now rendered as HTML/CSS in app.py):
      data[0]: invisible anchor (stabilises map layers during Patch updates)
      data[1]: raw lightning flashes
    """
    fig = go.Figure()

    # Invisible anchor trace (index 0) — a single off-screen point that
    # keeps Plotly's map renderer stable when the lightning trace is cleared.
    fig.add_trace(go.Scattermap(
        lat=[0], lon=[0],
        mode='markers',
        marker=dict(size=0, opacity=0, showscale=False),
        hoverinfo='skip',
        showlegend=False,
    ))

    # Lightning trace (index 1) — initially empty, populated by callback
    fig.add_trace(go.Scattermap(
        lat=[],
        lon=[],
        mode='markers',
        marker=dict(size=8, opacity=0.75, color=[], showscale=False),
        hoverinfo='skip',
        showlegend=False,
        name='glm-lightning',
    ))

    # Import here to avoid circular import
    from modules.glm_grid import GRID_COORDINATES, create_transparent_png
    transparent_url = create_transparent_png()

    _glm_layer = {
        'sourcetype': 'image',
        'source': transparent_url,
        'coordinates': GRID_COORDINATES,
        'below': 'traces',
        'opacity': 0.7,
    }

    layers = [
        # layers[0]: Reflectivity
        {
            'sourcetype': 'image',
            'source': initial_tile_url,
            'coordinates': coordinates,
            'below': 'traces',
            'opacity': opacity,
        },
        # layers[1]: FED 1-min
        dict(_glm_layer),
        # layers[2]: FED 5-min
        dict(_glm_layer),
        # layers[3]: dFED
        dict(_glm_layer),
        # layers[4]: Count 1-min
        dict(_glm_layer),
        # layers[5]: Count 5-min
        dict(_glm_layer),
    ]

    fig.update_layout(
        map=dict(
            style='carto-darkmatter',
            center=dict(
                lat=config.DEFAULT_MAP_CENTER_LAT,
                lon=config.DEFAULT_MAP_CENTER_LON,
            ),
            zoom=config.DEFAULT_MAP_ZOOM,
            layers=layers,
        ),
        margin=dict(l=0, r=0, t=0, b=0),
        hovermode='closest',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#e0e0e0'),
    )

    return fig


def create_empty_figure(message: str = None) -> go.Figure:
    """Create empty map figure with optional message overlay."""
    fig = go.Figure(go.Scattermap(marker=dict(showscale=False)))
    layout = dict(
        map=dict(
            style='carto-darkmatter',
            center=dict(lat=config.DEFAULT_MAP_CENTER_LAT,
                        lon=config.DEFAULT_MAP_CENTER_LON),
            zoom=config.DEFAULT_MAP_ZOOM,
        ),
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#e0e0e0'),
    )
    if message:
        layout['annotations'] = [dict(
            text=message,
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=18, color="#8892a4"),
        )]
    fig.update_layout(**layout)
    return fig


__all__ = [
    'create_figure',
    'create_empty_figure',
    'refl_to_png',
    'get_coordinates',
    'TILES_DIR',
    'build_lightning_trace_data',
    # Traces: data[0]=anchor, data[1]=lightning.  Layers: [0]=Refl, [1]=FED_1m, [2]=FED_5m,
    # [3]=dFED, [4]=Count_1m, [5]=Count_5m
]
