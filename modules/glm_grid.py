"""
GLM gridded overlay products.

Computes Flash Extent Density (FED), Flash Count, and dFED on a fixed
CONUS grid. Renders grids to RGBA PNG tiles for MapLibre image layers.

Grid: 0.05 deg spacing, 700 rows x 1400 cols covering CONUS (20-55N, 130-60W).
"""

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from contourpy import contour_generator, LineType
from scipy.ndimage import gaussian_filter

import config
from modules.utils import logger

# Output directory — use config.DATA_DIR directly to avoid circular import
TILES_DIR = config.DATA_DIR / 'tiles'
TILES_DIR.mkdir(parents=True, exist_ok=True)

# Grid constants
GRID_LAT_MIN = config.GLM_GRID_LAT_MIN
GRID_LAT_MAX = config.GLM_GRID_LAT_MAX
GRID_LON_MIN = config.GLM_GRID_LON_MIN
GRID_LON_MAX = config.GLM_GRID_LON_MAX
GRID_SPACING = config.GLM_GRID_SPACING_DEG
GRID_ROWS = config.GLM_GRID_ROWS
GRID_COLS = config.GLM_GRID_COLS

# Fixed coordinates for all GLM grid overlays (used by MapLibre image layers)
GRID_COORDINATES = [
    [GRID_LON_MIN, GRID_LAT_MAX],   # top-left
    [GRID_LON_MAX, GRID_LAT_MAX],   # top-right
    [GRID_LON_MAX, GRID_LAT_MIN],   # bottom-right
    [GRID_LON_MIN, GRID_LAT_MIN],   # bottom-left
]

# Approximate km per degree at mid-CONUS latitude (~37.5N)
_KM_PER_DEG = 111.0
_KM_PER_CELL = GRID_SPACING * _KM_PER_DEG  # ~5.55 km


# ── Precomputed circle stencils ─────────────────────────────────────────

def _build_circle_stencils(max_radius_cells=10):
    """Precompute circle stencils for integer radii (in grid cells).

    Returns dict: radius_cells -> (row_offsets, col_offsets) arrays.
    """
    stencils = {}
    for r in range(max_radius_cells + 1):
        if r == 0:
            stencils[0] = (np.array([0]), np.array([0]))
            continue
        offsets_r = []
        offsets_c = []
        for dr in range(-r, r + 1):
            for dc in range(-r, r + 1):
                if dr * dr + dc * dc <= r * r:
                    offsets_r.append(dr)
                    offsets_c.append(dc)
        stencils[r] = (np.array(offsets_r), np.array(offsets_c))
    return stencils


_CIRCLE_STENCILS = _build_circle_stencils(max_radius_cells=10)


def _get_stencil(radius_cells):
    """Get circle stencil for a given radius, clamping to max precomputed."""
    r = max(0, min(radius_cells, max(_CIRCLE_STENCILS.keys())))
    return _CIRCLE_STENCILS[r]


# ── Grid computation ────────────────────────────────────────────────────

def _flash_to_grid_idx(lat, lon):
    """Convert lat/lon to grid row/col. Returns (row, col) or None."""
    row = int((GRID_LAT_MAX - lat) / GRID_SPACING)
    col = int((lon - GRID_LON_MIN) / GRID_SPACING)
    if 0 <= row < GRID_ROWS and 0 <= col < GRID_COLS:
        return row, col
    return None


def compute_fed(flashes) -> np.ndarray:
    """Compute Flash Extent Density: rasterize flash footprints.

    Each flash footprint is a circle with radius = sqrt(flash_area / pi).
    All grid cells within that circle are incremented.

    Args:
        flashes: list of dicts or sqlite3.Row with lat, lon, flash_area.

    Returns:
        2D array (GRID_ROWS x GRID_COLS) of flash counts per cell.
    """
    grid = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)

    for f in flashes:
        idx = _flash_to_grid_idx(f['lat'], f['lon'])
        if idx is None:
            continue

        row, col = idx
        area = f['flash_area']
        if area <= 0:
            # Zero-area flash: treat as single cell
            grid[row, col] += 1.0
            continue

        radius_km = math.sqrt(area / math.pi)
        radius_cells = round(radius_km / _KM_PER_CELL)
        radius_cells = max(0, min(radius_cells, 10))

        dr, dc = _get_stencil(radius_cells)
        rows = row + dr
        cols = col + dc

        # Clip to grid bounds
        valid = (
            (rows >= 0) & (rows < GRID_ROWS) &
            (cols >= 0) & (cols < GRID_COLS)
        )
        grid[rows[valid], cols[valid]] += 1.0

    return grid


def compute_flash_count(flashes) -> np.ndarray:
    """Compute centroid-based flash count per grid cell.

    Args:
        flashes: list of dicts or sqlite3.Row with lat, lon.

    Returns:
        2D array (GRID_ROWS x GRID_COLS) of flash counts per cell.
    """
    grid = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)

    for f in flashes:
        idx = _flash_to_grid_idx(f['lat'], f['lon'])
        if idx is None:
            continue
        grid[idx[0], idx[1]] += 1.0

    return grid


def compute_dfed(flashes_recent, flashes_old) -> np.ndarray:
    """Compute dFED: FED(recent) - FED(old). Diverging field."""
    fed_recent = compute_fed(flashes_recent)
    fed_old = compute_fed(flashes_old)
    return fed_recent - fed_old


# ── Colormaps (256-entry RGBA LUTs) ─────────────────────────────────────

def _build_fed_lut():
    """FED colormap: transparent -> yellow -> orange -> red -> magenta -> white."""
    lut = np.zeros((256, 4), dtype=np.uint8)
    # Index 0 = transparent (no flashes)
    stops = [
        (1,   255, 255, 100, 180),   # pale yellow
        (32,  255, 230, 50,  200),   # yellow
        (64,  255, 180, 0,   210),   # orange
        (128, 255, 50,  0,   220),   # red
        (192, 230, 0,   200, 230),   # magenta
        (255, 255, 255, 255, 240),   # white
    ]
    for i in range(1, 256):
        # Find bounding stops
        lo = stops[0]
        hi = stops[-1]
        for s in range(len(stops) - 1):
            if stops[s][0] <= i <= stops[s + 1][0]:
                lo = stops[s]
                hi = stops[s + 1]
                break
        t = (i - lo[0]) / max(1, hi[0] - lo[0])
        lut[i] = [
            int(lo[1] + t * (hi[1] - lo[1])),
            int(lo[2] + t * (hi[2] - lo[2])),
            int(lo[3] + t * (hi[3] - lo[3])),
            int(lo[4] + t * (hi[4] - lo[4])),
        ]
    return lut


def _build_flash_count_lut():
    """Flash Count colormap: transparent -> blue -> cyan -> green -> yellow -> red."""
    lut = np.zeros((256, 4), dtype=np.uint8)
    stops = [
        (1,   50,  50,  255, 180),   # blue
        (48,  0,   180, 255, 200),   # cyan
        (96,  0,   220, 80,  210),   # green
        (160, 255, 230, 0,   220),   # yellow
        (255, 255, 30,  0,   240),   # red
    ]
    for i in range(1, 256):
        lo = stops[0]
        hi = stops[-1]
        for s in range(len(stops) - 1):
            if stops[s][0] <= i <= stops[s + 1][0]:
                lo = stops[s]
                hi = stops[s + 1]
                break
        t = (i - lo[0]) / max(1, hi[0] - lo[0])
        lut[i] = [
            int(lo[1] + t * (hi[1] - lo[1])),
            int(lo[2] + t * (hi[2] - lo[2])),
            int(lo[3] + t * (hi[3] - lo[3])),
            int(lo[4] + t * (hi[4] - lo[4])),
        ]
    return lut


def _build_dfed_lut():
    """dFED diverging colormap: blue (decreasing) -> transparent -> red (increasing)."""
    lut = np.zeros((256, 4), dtype=np.uint8)
    # 0-127: blue range (decreasing), 128 = zero, 129-255: red range (increasing)
    for i in range(0, 128):
        intensity = int((127 - i) / 127.0 * 255)
        alpha = int((127 - i) / 127.0 * 200)
        lut[i] = [30, 80, intensity, alpha]
    # 128 = transparent (no change)
    lut[128] = [0, 0, 0, 0]
    for i in range(129, 256):
        intensity = int((i - 128) / 127.0 * 255)
        alpha = int((i - 128) / 127.0 * 200)
        lut[i] = [intensity, 30, 30, alpha]
    return lut


_FED_LUT = _build_fed_lut()
_FLASH_COUNT_LUT = _build_flash_count_lut()
_DFED_LUT = _build_dfed_lut()

# Map product names to LUTs
PRODUCT_LUTS = {
    'fed': _FED_LUT,
    'flash_count': _FLASH_COUNT_LUT,
    'dfed': _DFED_LUT,
}

# ── Contour line configuration ───────────────────────────────────────────

CONTOUR_LEVELS = {
    'fed':         [1, 5, 10, 15, 20],
    'flash_count': [1, 3, 5, 7, 10],
    'dfed':        [-10, -5, -2, 2, 5, 10],
}

# RGBA colors per level — hot pink for FED, white for Count, blue/red for dFED
CONTOUR_COLORS = {
    'fed': {
        1: (255, 50, 200, 160), 5: (255, 50, 200, 190),
        10: (255, 50, 200, 220), 15: (255, 50, 200, 240),
        20: (255, 50, 200, 255),
    },
    'flash_count': {
        1: (255, 255, 255, 160), 3: (255, 255, 255, 190),
        5: (255, 255, 255, 220), 7: (255, 255, 255, 240),
        10: (255, 255, 255, 255),
    },
    'dfed': {
        -10: (50, 100, 255, 255), -5: (80, 140, 255, 220),
        -2: (120, 180, 255, 180), 2: (255, 150, 120, 180),
        5: (255, 80, 60, 220), 10: (255, 30, 30, 255),
    },
}

CONTOUR_WIDTHS = {
    'fed':         {1: 1, 5: 2, 10: 2, 15: 3, 20: 3},
    'flash_count': {1: 1, 3: 2, 5: 2, 7: 3, 10: 3},
    'dfed':        {-10: 3, -5: 2, -2: 1, 2: 1, 5: 2, 10: 3},
}

CONTOUR_SMOOTH_SIGMA = 1.5


# ── Mercator reprojection (precomputed for fixed grid) ──────────────────

def _build_mercator_row_map():
    """Precompute row index mapping from equirectangular to Mercator.

    MapLibre distributes image rows evenly in Mercator y-space between
    the coordinate edges (GRID_LAT_MAX / GRID_LAT_MIN).  This builds a
    nearest-neighbour lookup so each Mercator-spaced row picks the
    correct source latitude row.
    """
    # Grid latitudes: descending from GRID_LAT_MAX to GRID_LAT_MIN
    # Row 0 = GRID_LAT_MAX - GRID_SPACING/2 (cell center of first row)
    lat_arr = np.linspace(
        GRID_LAT_MAX - GRID_SPACING / 2,
        GRID_LAT_MIN + GRID_SPACING / 2,
        GRID_ROWS
    )
    lat_rad = np.radians(lat_arr)
    src_merc_y = np.log(np.tan(np.pi / 4 + lat_rad / 2))

    # Target: evenly spaced Mercator y matching MapLibre's coordinate edges
    edge_north = np.radians(GRID_LAT_MAX)
    edge_south = np.radians(GRID_LAT_MIN)
    merc_north = np.log(np.tan(np.pi / 4 + edge_north / 2))
    merc_south = np.log(np.tan(np.pi / 4 + edge_south / 2))
    dst_merc_y = np.linspace(merc_north, merc_south, GRID_ROWS)

    # np.interp needs increasing x, so flip
    src_rows = np.arange(GRID_ROWS, dtype=np.float64)
    dst_src_rows = np.interp(dst_merc_y, src_merc_y[::-1], src_rows[::-1])

    return np.clip(np.round(dst_src_rows).astype(int), 0, GRID_ROWS - 1)


_MERC_ROW_MAP = _build_mercator_row_map()


# ── PNG rendering ───────────────────────────────────────────────────────

def render_grid_png(grid_data: np.ndarray, product: str,
                    tile_id: str, vmin: float = 0, vmax: float = 20,
                    diverging: bool = False) -> str:
    """Normalize grid to 0-255, apply colormap LUT, save RGBA PNG.

    The image is reprojected from equirectangular to Web Mercator row
    spacing so it aligns correctly on a MapLibre basemap.

    Args:
        grid_data: 2D array (GRID_ROWS x GRID_COLS).
        product: one of 'fed', 'flash_count', 'dfed'.
        tile_id: unique filename stem.
        vmin, vmax: value range for normalization.
        diverging: if True, maps [-vmax, +vmax] to [0, 255] with 128=zero.

    Returns:
        URL path string like '/tiles/{tile_id}.png'.
    """
    out_path = TILES_DIR / f"{tile_id}.png"
    if out_path.exists():
        return f"/tiles/{tile_id}.png"

    lut = PRODUCT_LUTS.get(product, _FED_LUT)

    if diverging:
        # Map [-vmax, +vmax] to [0, 255] with 128 = zero
        indices = ((grid_data / max(vmax, 0.01)) * 127.0 + 128.0)
        indices = np.clip(indices, 0, 255).astype(np.uint8)
        # Set cells near zero to transparent (128)
        near_zero = np.abs(grid_data) < 0.01
        indices[near_zero] = 128
    else:
        # Map [vmin, vmax] to [0, 255], zero stays 0 (transparent)
        clipped = np.clip(grid_data, vmin, vmax)
        range_val = max(vmax - vmin, 0.01)
        indices = ((clipped - vmin) / range_val * 254.0 + 1.0)
        indices = np.clip(indices, 0, 255).astype(np.uint8)
        # Zero values stay transparent
        indices[grid_data <= 0] = 0

    rgba = lut[indices]

    # Reproject from equirectangular to Mercator row spacing
    rgba = rgba[_MERC_ROW_MAP, :, :]

    img = Image.fromarray(rgba, 'RGBA')
    img.save(str(out_path), format='PNG', compress_level=3)

    size_kb = out_path.stat().st_size / 1024
    logger.debug(f"Rendered GLM grid {tile_id}.png "
                 f"({GRID_ROWS}x{GRID_COLS}, {size_kb:.0f} KB)")
    return f"/tiles/{tile_id}.png"


def render_grid_contour_png(grid_data: np.ndarray, product: str,
                            tile_id: str, vmin: float = 0, vmax: float = 20,
                            diverging: bool = False) -> str:
    """Render contour lines of grid data to a transparent RGBA PNG.

    Uses contourpy to extract iso-level paths and PIL ImageDraw to render
    them as thin colored lines. The image is reprojected from
    equirectangular to Web Mercator row spacing.

    Same signature as render_grid_png() for drop-in replacement.
    """
    out_path = TILES_DIR / f"{tile_id}_c.png"
    if out_path.exists():
        return f"/tiles/{tile_id}_c.png"

    levels = CONTOUR_LEVELS.get(product, [1, 5, 10])
    colors = CONTOUR_COLORS.get(product, {})
    widths = CONTOUR_WIDTHS.get(product, {})

    # Smooth grid for cleaner contours
    smoothed = gaussian_filter(grid_data.astype(np.float64),
                               sigma=CONTOUR_SMOOTH_SIGMA)

    # Create transparent RGBA image (equirectangular)
    h, w = grid_data.shape
    img = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # x/y arrays for contourpy (column = x, row = y)
    x = np.arange(w, dtype=np.float64)
    y = np.arange(h, dtype=np.float64)

    gen = contour_generator(
        x=x, y=y, z=smoothed,
        line_type=LineType.SeparateCode,
    )

    for level in levels:
        rgba = colors.get(level, (255, 255, 255, 200))
        width = widths.get(level, 2)

        lines_result = gen.lines(level)
        # lines_result is (list_of_arrays, list_of_codes)
        line_arrays = lines_result[0] if lines_result else []

        for coords in line_arrays:
            if coords is None or len(coords) < 2:
                continue
            # coords is Nx2 array of (x, y) = (col, row) points
            pts = [(float(c[0]), float(c[1])) for c in coords]
            draw.line(pts, fill=rgba, width=width)

    # Convert to numpy for Mercator reprojection
    rgba_arr = np.array(img)
    rgba_arr = rgba_arr[_MERC_ROW_MAP, :, :]

    img = Image.fromarray(rgba_arr, 'RGBA')
    img.save(str(out_path), format='PNG', compress_level=3)

    size_kb = out_path.stat().st_size / 1024
    logger.debug(f"Rendered contour {tile_id}_c.png "
                 f"({h}x{w}, {size_kb:.0f} KB)")
    return f"/tiles/{tile_id}_c.png"


# 1x1 transparent PNG for disabled layers
_TRANSPARENT_PNG_PATH = TILES_DIR / '_transparent.png'


def create_transparent_png() -> str:
    """Create/return a 1x1 transparent PNG URL for disabled layers."""
    if not _TRANSPARENT_PNG_PATH.exists():
        img = Image.new('RGBA', (1, 1), (0, 0, 0, 0))
        img.save(str(_TRANSPARENT_PNG_PATH), format='PNG')
    return '/tiles/_transparent.png'


# Ensure transparent PNG exists at module load
create_transparent_png()


__all__ = [
    'GRID_COORDINATES',
    'GRID_ROWS', 'GRID_COLS', 'GRID_SPACING',
    'compute_fed', 'compute_flash_count', 'compute_dfed',
    'render_grid_png', 'render_grid_contour_png', 'create_transparent_png',
    'PRODUCT_LUTS',
]
