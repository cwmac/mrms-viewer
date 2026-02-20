"""
Visualization module for creating interactive Plotly figures.

Renders reflectivity data as raster image overlays on dark-themed
maps using Plotly's Scattermap (Plotly 6.x API).
"""

import io
from datetime import datetime
from pathlib import Path
from typing import List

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


def refl_to_png(refl: np.ndarray, min_refl: float, max_refl: float,
                tile_id: str) -> str:
    """Render reflectivity array to PNG on disk. Returns URL path."""
    out_path = TILES_DIR / f"{tile_id}.png"
    if out_path.exists():
        return f"/tiles/{tile_id}.png"

    invalid = np.isnan(refl) | (refl < min_refl) | (refl > max_refl)
    indices = np.clip(refl, 0, 75) * (255.0 / 75.0)
    indices[invalid] = 0
    indices = indices.astype(np.uint8)
    rgba = _NWS_LUT[indices]
    rgba[invalid] = [0, 0, 0, 0]

    img = Image.fromarray(rgba, 'RGBA')
    img.save(str(out_path), format='PNG', compress_level=6)

    size_kb = out_path.stat().st_size / 1024
    logger.info(f"Rendered tile {tile_id}.png "
                f"({refl.shape[0]}x{refl.shape[1]}, {size_kb:.0f} KB)")
    return f"/tiles/{tile_id}.png"


def _get_nws_colorscale():
    """Return normalized Plotly colorscale for the colorbar trace."""
    colors = [
        (0,  'rgba(0,0,0,0)'),
        (5,  'rgb(4,233,231)'),
        (10, 'rgb(1,159,244)'),
        (15, 'rgb(3,0,244)'),
        (20, 'rgb(2,253,2)'),
        (25, 'rgb(1,197,1)'),
        (30, 'rgb(0,142,0)'),
        (35, 'rgb(253,248,2)'),
        (40, 'rgb(229,188,0)'),
        (45, 'rgb(253,149,0)'),
        (50, 'rgb(253,0,0)'),
        (55, 'rgb(212,0,0)'),
        (60, 'rgb(188,0,0)'),
        (65, 'rgb(248,0,253)'),
        (70, 'rgb(152,84,198)'),
        (75, 'rgb(253,253,253)'),
    ]
    return [[dbz / 75, c] for dbz, c in colors]


def get_coordinates(refl_data: xr.DataArray):
    """Get geographic corner coordinates for a DataArray."""
    lat = refl_data['latitude'].values
    lon = refl_data['longitude'].values
    lat_min, lat_max = float(lat.min()), float(lat.max())
    lon_min, lon_max = float(lon.min()), float(lon.max())
    return [
        [lon_min, lat_max],  # top-left
        [lon_max, lat_max],  # top-right
        [lon_max, lat_min],  # bottom-right
        [lon_min, lat_min],  # bottom-left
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
    """
    fig = go.Figure()

    # Invisible trace for colorbar
    fig.add_trace(go.Scattermap(
        lat=[0], lon=[0],
        mode='markers',
        marker=dict(
            size=0, opacity=0,
            color=[0],
            colorscale=_get_nws_colorscale(),
            cmin=0, cmax=75,
            showscale=True,
            colorbar=dict(
                title=dict(text="dBZ", font=dict(color='#e0e0e0', size=13)),
                thickness=15, len=0.6, x=1.01, y=0.5,
                tickvals=[5, 10, 20, 30, 40, 50, 60, 70],
                ticktext=['5', '10', '20', '30', '40', '50', '60', '70'],
                bgcolor='rgba(22,33,62,0.85)',
                tickfont=dict(color='#e0e0e0', size=11),
                bordercolor='rgba(15,52,96,0.6)',
                borderwidth=1,
            ),
        ),
        hoverinfo='skip',
        showlegend=False,
    ))

    layers = [{
        'sourcetype': 'image',
        'source': initial_tile_url,
        'coordinates': coordinates,
        'below': 'traces',
        'opacity': opacity,
    }]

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


def create_empty_figure(message: str = "No data available") -> go.Figure:
    """Create empty map figure with message overlay."""
    fig = go.Figure(go.Scattermap())
    fig.update_layout(
        map=dict(
            style='carto-darkmatter',
            center=dict(lat=config.DEFAULT_MAP_CENTER_LAT,
                        lon=config.DEFAULT_MAP_CENTER_LON),
            zoom=config.DEFAULT_MAP_ZOOM,
        ),
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#e0e0e0'),
        annotations=[dict(
            text=message,
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=18, color="#8892a4"),
        )],
    )
    return fig


def format_timestamp(dt: datetime) -> str:
    """Format datetime for display."""
    return dt.strftime('%Y-%m-%d %H:%M UTC')


__all__ = [
    'create_figure',
    'create_empty_figure',
    'refl_to_png',
    'get_coordinates',
    'format_timestamp',
    'TILES_DIR',
]
