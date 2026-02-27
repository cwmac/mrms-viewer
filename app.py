"""
Reflectivity Viewer - Main Dash Application

Interactive web application for viewing NOAA reflectivity data at constant
temperature surfaces (-10C, -15C) from MRMS (radar), HRRR (model), and RRFS (model).

Full-screen map with floating controls, inspired by the NSSL MRMS Product Viewer.
"""

import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np

import dash
from dash import dcc, html, Input, Output, State, ctx
from flask import send_from_directory, make_response

import config
from modules.download import download_isotherm_time_window
from modules.download_hrrr import download_hrrr_cycle, find_hrrr_cycle_for_time
from modules.download_rrfs import download_rrfs_cycle, find_rrfs_cycle_for_time
from modules.processing import load_time_window
from modules.visualization import (
    create_figure,
    create_empty_figure,
    refl_to_png,
    get_coordinates,
    build_lightning_trace_data,
    TILES_DIR,
)
from modules.glm_poller import start_poller as start_glm_poller
from modules.glm_db import query_flashes, query_flashes_time_range
from modules.glm_flash import download_glm_time_range
from modules.glm_grid import (
    compute_fed, compute_flash_count, compute_dfed,
    render_grid_png, render_grid_contour_png, create_transparent_png,
    GRID_COORDINATES,
)
from modules.utils import (
    parse_datetime,
    PerformanceTimer,
    cleanup_old_files,
    logger
)


# ============================================================================
# App initialization
# ============================================================================

app = dash.Dash(
    __name__,
    title="Reflectivity Viewer",
    update_title="Loading...",
    suppress_callback_exceptions=True
)
server = app.server  # Expose Flask server for gunicorn

# Clean stale cache files on startup
if config.AUTO_CLEANUP_ENABLED:
    for _dir in [config.MRMS_DIR, config.HRRR_DIR, config.RRFS_DIR,
                 config.PROCESSED_DIR, TILES_DIR]:
        cleanup_old_files(_dir, config.CLEANUP_OLDER_THAN_DAYS)

# Start GLM lightning background poller
start_glm_poller()


# Simple LRU cache to prevent unbounded memory growth
class LRUCache:
    def __init__(self, maxsize=5):
        self._cache = OrderedDict()
        self._maxsize = maxsize

    def get(self, key):
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        return None

    def set(self, key, value):
        if key in self._cache:
            self._cache.move_to_end(key)
        self._cache[key] = value
        while len(self._cache) > self._maxsize:
            self._cache.popitem(last=False)


data_cache = LRUCache(maxsize=5)

# GLM tile cache — populated on-demand when user enables a GLM overlay,
# avoiding 20-40s of pre-rendering on initial load.
_glm_tile_cache = {}  # {cache_key: glm_tile_urls_dict}


# Flask route for serving rendered PNG tiles with aggressive caching
@app.server.route('/tiles/<path:filename>')
def serve_tile(filename):
    resp = make_response(send_from_directory(str(TILES_DIR), filename))
    resp.headers['Cache-Control'] = 'public, max-age=86400, immutable'
    resp.headers['Content-Type'] = 'image/png'
    return resp


# ============================================================================
# Layout — Full-screen map with floating controls
# ============================================================================

app.layout = html.Div([

    # === FULL-SCREEN MAP ===
    dcc.Graph(
        id='main-plot',
        figure=create_empty_figure(),
        config={'scrollZoom': True, 'displayModeBar': False},
        style={
            'position': 'absolute',
            'top': 0, 'left': 0, 'right': 0, 'bottom': 0,
            'height': '100vh', 'width': '100vw',
        },
    ),

    # === FLOATING SETTINGS PANEL (top-left) ===
    html.Div([
        # Panel header
        html.Div([
            html.Span("Reflectivity Viewer", className='panel-title'),
            html.Button('\u2212', id='btn-collapse', className='collapse-btn'),
        ], className='panel-header'),

        # Collapsible body
        html.Div(id='panel-body', children=[
            html.Div([
                html.Label("Source"),
                dcc.Dropdown(
                    id='source-selector',
                    options=[
                        {'label': 'MRMS', 'value': 'mrms'},
                        {'label': 'HRRR', 'value': 'hrrr'},
                        {'label': 'RRFS', 'value': 'rrfs'},
                    ],
                    value='mrms',
                    clearable=False,
                ),
            ], className='panel-field'),

            html.Div([
                html.Label("Date"),
                dcc.DatePickerSingle(
                    id='date-picker',
                    date=datetime.utcnow().strftime('%Y-%m-%d'),
                    display_format='YYYY-MM-DD',
                ),
            ], className='panel-field'),

            # MRMS: free-text start time input
            html.Div([
                html.Label("Start (UTC)"),
                dcc.Input(id='start-time-input', type='text',
                          placeholder='HH:MM',
                          value=(datetime.utcnow() - timedelta(minutes=30)).strftime('%H:%M')),
            ], className='panel-field', id='start-time-field'),

            # HRRR/RRFS: init hour dropdown (hidden by default)
            html.Div([
                html.Label("Init"),
                dcc.Dropdown(
                    id='init-hour-dropdown',
                    options=[],
                    value=None,
                    clearable=False,
                    placeholder='Select cycle...',
                ),
            ], className='panel-field', id='init-hour-field',
               style={'display': 'none'}),

            html.Div([
                html.Label("Hours", id='hours-label'),
                dcc.Dropdown(
                    id='time-window-dropdown',
                    options=[{'label': '30m', 'value': 0.5}] +
                            [{'label': f'{h}h', 'value': h}
                             for h in [1, 2, 3, 4, 6, 8, 12, 24]],
                    value=0.5,
                    clearable=False,
                ),
            ], className='panel-field', id='time-window-field'),

            html.Div([
                html.Label("Level"),
                html.Div([
                    html.Button('-10C', id='btn-temp-10', n_clicks=0,
                                className='level-btn level-btn-active'),
                    html.Button('-15C', id='btn-temp-15', n_clicks=0,
                                className='level-btn'),
                ], className='level-buttons'),
                dcc.Store(id='temp-toggle', data=-10),
            ], className='panel-field'),

            html.Div([
                html.Label("dBZ Range"),
                dcc.RangeSlider(
                    id='refl-filter',
                    min=0, max=80, step=5,
                    value=[config.DEFAULT_MIN_DBZ, config.DEFAULT_MAX_DBZ],
                    marks={0: '0', 20: '20', 40: '40', 60: '60', 80: '80'},
                ),
            ], className='panel-field'),

            html.Div([
                html.Label("Overlays"),
                dcc.Checklist(
                    id='lightning-overlay-checklist',
                    options=[
                        {'label': ' Reflectivity', 'value': 'reflectivity'},
                        {'label': ' Raw Flashes', 'value': 'raw_flashes'},
                        {'label': ' Count 1m', 'value': 'count_1min'},
                        {'label': ' Count 5m', 'value': 'count_5min'},
                        {'label': ' FED 1m', 'value': 'fed_1min'},
                        {'label': ' FED 5m', 'value': 'fed_5min'},
                        {'label': ' dFED', 'value': 'dfed'},
                    ],
                    value=['reflectivity'] + (['raw_flashes'] if config.GLM_LIGHTNING_ENABLED_DEFAULT else []),
                    className='lightning-overlay-check',
                ),
            ], className='panel-field'),

            html.Div([
                html.Button('Load', id='load-button', n_clicks=0),
                html.Button('Load Latest', id='load-latest-button', n_clicks=0),
            ], className='panel-actions'),

            html.Div(id='load-status', className='load-status'),
        ]),
    ], className='floating-panel', id='settings-panel'),

    # === MAP LOADING OVERLAY ===
    html.Div(id='loading-overlay', className='loading-overlay',
             style={'display': 'none'}, children=[
        html.Div(className='loading-overlay-content', children=[
            html.Div(className='loading-spinner'),
            html.Div("Loading data...", className='loading-text'),
        ]),
    ]),

    # === TIMESTAMP BADGE (top-right) ===
    html.Div([
        html.Div(id='timestamp-display', children="--:-- UTC"),
        html.Div(id='utc-clock', className='utc-clock'),
        dcc.Interval(id='clock-interval', interval=1000, n_intervals=0),
    ], className='timestamp-badge'),

    # === COLORBAR STRIP (above time bar) ===
    html.Div([
        # dBZ
        html.Div([
            html.Div([
                html.Span("5", className='cbar-min'),
                html.Div(className='cbar-gradient cbar-dbz'),
                html.Span("75", className='cbar-max'),
            ], className='cbar-bar-row'),
            html.Span("dBZ", className='cbar-label'),
        ], className='cbar-item'),
        # FED
        html.Div([
            html.Div([
                html.Span("1", className='cbar-min'),
                html.Div(className='cbar-gradient cbar-fed'),
                html.Span("20", className='cbar-max'),
            ], className='cbar-bar-row'),
            html.Span("FED", className='cbar-label'),
        ], className='cbar-item'),
        # Count
        html.Div([
            html.Div([
                html.Span("1", className='cbar-min'),
                html.Div(className='cbar-gradient cbar-count'),
                html.Span("10", className='cbar-max'),
            ], className='cbar-bar-row'),
            html.Span("Count", className='cbar-label'),
        ], className='cbar-item'),
        # dFED
        html.Div([
            html.Div([
                html.Span("-10", className='cbar-min'),
                html.Div(className='cbar-gradient cbar-dfed'),
                html.Span("10", className='cbar-max'),
            ], className='cbar-bar-row'),
            html.Span("dFED", className='cbar-label'),
        ], className='cbar-item'),
    ], className='colorbar-strip'),

    # === FLOATING TIME BAR (bottom, full width) ===
    html.Div([
        html.Div([
            html.Button('\u23EE', id='btn-first', n_clicks=0, className='anim-btn'),
            html.Button('\u25C0', id='btn-prev', n_clicks=0, className='anim-btn'),
            html.Button('\u25B6', id='btn-play', n_clicks=0,
                        className='anim-btn anim-btn-play'),
            html.Button('\u25B6', id='btn-next', n_clicks=0, className='anim-btn'),
            html.Button('\u23ED', id='btn-last', n_clicks=0, className='anim-btn'),
        ], className='anim-buttons'),

        html.Div([
            dcc.Slider(
                id='time-slider',
                min=0, max=0, step=1, value=0,
                marks={},
            ),
        ], className='time-slider-wrap'),

        html.Div([
            html.Label("Refl"),
            dcc.Slider(
                id='opacity-slider',
                min=0, max=100, step=5, value=85,
                marks={},
                tooltip={"placement": "top", "always_visible": False},
            ),
        ], className='opacity-wrap'),

        html.Div([
            html.Label("Ltng"),
            dcc.Slider(
                id='lightning-opacity-slider',
                min=0, max=100, step=5, value=100,
                marks={},
                tooltip={"placement": "top", "always_visible": False},
            ),
        ], className='opacity-wrap'),

        dcc.Interval(id='interval', interval=500, disabled=True),
        dcc.Interval(id='lightning-interval', interval=30_000, disabled=False),
    ], className='floating-time-bar', id='time-bar'),

    # One-shot interval to auto-load on page open (disabled for server deployment)
    dcc.Interval(id='auto-load', interval=500, max_intervals=0),

    # Hidden stores
    dcc.Store(id='data-store', storage_type='memory'),
    dcc.Store(id='time-list-store', storage_type='memory'),
    dcc.Store(id='tile-urls-store', storage_type='memory'),
    dcc.Store(id='coordinates-store', storage_type='memory'),
    dcc.Store(id='play-state', data={'playing': False}, storage_type='memory'),
    dcc.Store(id='panel-collapsed', data=False, storage_type='memory'),
    dcc.Store(id='dwell-counter', data=0, storage_type='memory'),

], className='app-root')


# ============================================================================
# Callbacks
# ============================================================================

# --- Live UTC clock ---
app.clientside_callback(
    """
    function(n) {
        var d = new Date();
        var hh = String(d.getUTCHours()).padStart(2, '0');
        var mm = String(d.getUTCMinutes()).padStart(2, '0');
        var ss = String(d.getUTCSeconds()).padStart(2, '0');
        return hh + ':' + mm + ':' + ss + ' UTC';
    }
    """,
    Output('utc-clock', 'children'),
    Input('clock-interval', 'n_intervals'),
)

# --- Level toggle buttons ---
app.clientside_callback(
    """
    function(n10, n15) {
        var triggered = window.dash_clientside.callback_context.triggered;
        if (!triggered || !triggered.length) return [window.dash_clientside.no_update,
            window.dash_clientside.no_update, window.dash_clientside.no_update];
        var id = triggered[0].prop_id.split('.')[0];
        if (id === 'btn-temp-10') {
            return [-10, 'level-btn level-btn-active', 'level-btn'];
        } else {
            return [-15, 'level-btn', 'level-btn level-btn-active'];
        }
    }
    """,
    Output('temp-toggle', 'data'),
    Output('btn-temp-10', 'className'),
    Output('btn-temp-15', 'className'),
    Input('btn-temp-10', 'n_clicks'),
    Input('btn-temp-15', 'n_clicks'),
    prevent_initial_call=True
)


# --- Panel collapse ---
app.clientside_callback(
    """
    function(n_clicks, collapsed) {
        if (!n_clicks) return [window.dash_clientside.no_update,
                               window.dash_clientside.no_update];
        var newState = !collapsed;
        return [
            newState ? {display: 'none'} : {},
            newState
        ];
    }
    """,
    Output('panel-body', 'style'),
    Output('panel-collapsed', 'data'),
    Input('btn-collapse', 'n_clicks'),
    State('panel-collapsed', 'data'),
    prevent_initial_call=True
)


# --- Source selector: toggle init-hour vs start-time, update options ---
@app.callback(
    Output('start-time-field', 'style'),
    Output('init-hour-field', 'style'),
    Output('init-hour-dropdown', 'options'),
    Output('init-hour-dropdown', 'value'),
    Output('time-window-field', 'style'),
    Output('time-window-dropdown', 'options'),
    Output('time-window-dropdown', 'value'),
    Input('source-selector', 'value'),
    Input('date-picker', 'date'),
)
def update_source_controls(source, selected_date):
    """Adjust panel controls based on selected data source and date."""
    if source in ('hrrr', 'rrfs'):
        # Show init-hour dropdown, hide start-time and hours
        start_style = {'display': 'none'}
        init_style = {}
        hrs_style = {'display': 'none'}

        # Determine which cycles are available based on date + latency
        now = datetime.utcnow()
        try:
            sel = parse_datetime(selected_date) if selected_date else now
        except Exception:
            sel = now
        is_today = sel.date() == now.date()
        is_future = sel.date() > now.date()

        if source == 'hrrr':
            hours = list(range(24))
            latency_hrs = config.HRRR_CYCLE_LATENCY_HOURS
            _, latest_cycle, _ = find_hrrr_cycle_for_time(now)
        else:
            hours = config.RRFS_CYCLE_HOURS
            latency_hrs = 3.0  # RRFS has longer latency
            _, latest_cycle, _ = find_rrfs_cycle_for_time(now)

        if is_future:
            # Future date — all cycles disabled
            options = [{'label': f'{h:02d}Z', 'value': h, 'disabled': True}
                       for h in hours]
            default_val = hours[0]
        elif is_today:
            # Today — disable cycles not yet available
            cutoff_hour = now.hour - latency_hrs
            options = []
            for h in hours:
                available = h <= cutoff_hour
                options.append({
                    'label': f'{h:02d}Z',
                    'value': h,
                    'disabled': not available,
                })
            default_val = latest_cycle
        else:
            # Past date — all available
            options = [{'label': f'{h:02d}Z', 'value': h} for h in hours]
            default_val = hours[-1]

        hrs_options = [{'label': 'All', 'value': 999}]
        hrs_default = 999
    else:
        # MRMS: show start-time and hours, hide init-hour dropdown
        start_style = {}
        init_style = {'display': 'none'}
        hrs_style = {}

        hrs_options = ([{'label': '30m', 'value': 0.5}] +
                       [{'label': f'{h}h', 'value': h}
                        for h in [1, 2, 3, 4, 6, 8, 12, 24]])
        hrs_default = 0.5
        options = []
        default_val = None

    return (start_style, init_style, options, default_val,
            hrs_style, hrs_options, hrs_default)


# --- GLM pre-rendering for historical mode ---
def _prerender_glm_tiles(all_flashes: list[dict], time_list: list,
                         cache_key: str) -> dict:
    """Pre-render GLM grid PNGs and raw flash trace data for each frame.

    Works entirely in-memory from the downloaded flash list — no DB
    round-trips needed.  Returns dict of {product: [url_or_data_per_frame]}.
    """
    transparent_url = create_transparent_png()

    products = {
        'fed_1min': [],
        'fed_5min': [],
        'dfed': [],
        'count_1min': [],
        'count_5min': [],
        'raw_flashes': [],
    }

    if not all_flashes:
        n = len(time_list)
        for key in products:
            if key == 'raw_flashes':
                empty = {'lat': [], 'lon': [], 'marker_color': [],
                         'marker_opacity': []}
                products[key] = [empty] * n
            else:
                products[key] = [transparent_url] * n
        return products

    # Sort flashes by time for efficient windowed filtering
    all_flashes.sort(key=lambda f: f['flash_time'])
    flash_times = np.array([f['flash_time'] for f in all_flashes])

    def _render_frame(i, dt):
        """Render all GLM products for a single time frame."""
        if dt.tzinfo is None:
            t = dt.replace(tzinfo=timezone.utc).timestamp()
        else:
            t = dt.timestamp()
        tag = f"{cache_key}_f{i}"

        def _window(t_start, t_end):
            mask = (flash_times >= t_start) & (flash_times <= t_end)
            idx = np.where(mask)[0]
            return [all_flashes[j] for j in idx]

        f_1min = _window(t - 60, t)
        f_5min = _window(t - 300, t)
        f_old_5min = _window(t - 600, t - 300)

        f_1min_good = [f for f in f_1min if f.get('quality_flag', 0) == 0]
        f_5min_good = [f for f in f_5min if f.get('quality_flag', 0) == 0]
        f_old_5min_good = [f for f in f_old_5min
                           if f.get('quality_flag', 0) == 0]

        frame = {}
        frame['fed_1min'] = (
            render_grid_contour_png(compute_fed(f_1min_good), 'fed',
                                    f'hfed1_{tag}', vmin=0, vmax=20)
            if f_1min_good else transparent_url)
        frame['fed_5min'] = (
            render_grid_contour_png(compute_fed(f_5min_good), 'fed',
                                    f'hfed5_{tag}', vmin=0, vmax=50)
            if f_5min_good else transparent_url)
        frame['dfed'] = (
            render_grid_contour_png(compute_dfed(f_5min_good, f_old_5min_good),
                                    'dfed', f'hdfed_{tag}',
                                    vmin=0, vmax=10, diverging=True)
            if f_5min_good and f_old_5min_good else transparent_url)
        frame['count_1min'] = (
            render_grid_contour_png(compute_flash_count(f_1min_good),
                                    'flash_count', f'hfc1_{tag}',
                                    vmin=0, vmax=10)
            if f_1min_good else transparent_url)
        frame['count_5min'] = (
            render_grid_contour_png(compute_flash_count(f_5min_good),
                                    'flash_count', f'hfc5_{tag}',
                                    vmin=0, vmax=10)
            if f_5min_good else transparent_url)
        frame['raw_flashes'] = build_lightning_trace_data(
            [{'flash_time': f['flash_time'], 'lat': f['lat'],
              'lon': f['lon'], 'quality_flag': f['quality_flag']}
             for f in f_5min],
            now_ts=t)
        return i, frame

    # Render all frames in parallel
    with ThreadPoolExecutor(max_workers=config.MAX_PARALLEL_PROCESSING) as executor:
        results = list(executor.map(
            lambda args: _render_frame(*args),
            enumerate(time_list)))

    # Reassemble into products dict in frame order
    results.sort(key=lambda x: x[0])
    for _, frame in results:
        for key in products:
            products[key].append(frame[key])

    total_tiles = sum(len(v) for k, v in products.items()
                      if k != 'raw_flashes')
    logger.info(f"GLM historical: pre-rendered {total_tiles} tiles "
                f"for {len(time_list)} frames")
    return products


# --- Load data ---
@app.callback(
    Output('data-store', 'data'),
    Output('time-list-store', 'data'),
    Output('load-status', 'children'),
    Output('time-slider', 'max'),
    Output('time-slider', 'marks'),
    Output('time-slider', 'value'),
    Output('main-plot', 'figure'),
    Output('tile-urls-store', 'data'),
    Output('coordinates-store', 'data'),
    Output('date-picker', 'date'),
    Output('start-time-input', 'value'),
    Input('load-button', 'n_clicks'),
    Input('load-latest-button', 'n_clicks'),
    Input('auto-load', 'n_intervals'),
    State('date-picker', 'date'),
    State('start-time-input', 'value'),
    State('init-hour-dropdown', 'value'),
    State('time-window-dropdown', 'value'),
    State('temp-toggle', 'data'),
    State('opacity-slider', 'value'),
    State('refl-filter', 'value'),
    State('source-selector', 'value'),
    running=[
        (Output('load-button', 'disabled'), True, False),
        (Output('load-latest-button', 'disabled'), True, False),
        (Output('loading-overlay', 'style'), {}, {'display': 'none'}),
    ],
    prevent_initial_call=True
)
def load_and_process_data(n_clicks, n_clicks_latest, auto_load,
                          date_str, start_time_str,
                          init_hour, window_hours, active_temp,
                          opacity, dbz_range, source):
    """Download data, pre-render ALL tiles, build figure with single image layer."""
    is_auto = ctx.triggered_id == 'auto-load'
    if not is_auto and n_clicks == 0 and n_clicks_latest == 0:
        return dash.no_update

    source = source or 'mrms'
    is_model = source in ('hrrr', 'rrfs')

    try:
        preview_mode = True  # always use preview for speed
        is_latest = ctx.triggered_id in ('load-latest-button', 'auto-load')
        frame_meta = None  # Only set for model sources

        download_levels = config.TEMP_LEVELS
        cycle_dt = None  # Set for model sources (used for frame_meta alignment)

        with PerformanceTimer("Data download"):
            if source == 'hrrr':
                # Resolve the cycle
                if is_latest:
                    cycle_date, cycle_hour, _ = find_hrrr_cycle_for_time(
                        datetime.utcnow())
                else:
                    # Use date picker + init hour dropdown
                    parsed_date = parse_datetime(date_str)
                    cycle_date = parsed_date.strftime('%Y%m%d')
                    cycle_hour = int(init_hour) if init_hour is not None else 0

                max_fhr = 6

                cycle_dt = datetime.strptime(cycle_date, '%Y%m%d').replace(
                    hour=cycle_hour)
                logger.info(f"Loading HRRR {cycle_hour:02d}Z cycle, "
                            f"F00-F{max_fhr:02d}, level={active_temp}C")
                downloaded_files, frame_meta = download_hrrr_cycle(
                    cycle_date, cycle_hour,
                    fhr_start=0, fhr_end=max_fhr,
                    temp_levels=download_levels,
                    max_workers=config.MAX_PARALLEL_DOWNLOADS
                )
                # Update date field to reflect the actual cycle
                date_str = f"{cycle_date[:4]}-{cycle_date[4:6]}-{cycle_date[6:]}"
                start_time_str = f"{cycle_hour:02d}:00"

            elif source == 'rrfs':
                if is_latest:
                    cycle_date, cycle_hour, _ = find_rrfs_cycle_for_time(
                        datetime.utcnow())
                else:
                    parsed_date = parse_datetime(date_str)
                    cycle_date = parsed_date.strftime('%Y%m%d')
                    cycle_hour = int(init_hour) if init_hour is not None else 0

                max_fhr = 6
                cycle_dt = datetime.strptime(cycle_date, '%Y%m%d').replace(
                    hour=cycle_hour)

                logger.info(f"Loading RRFS {cycle_hour:02d}Z cycle, "
                            f"F000-F{max_fhr:03d}, level={active_temp}C")
                downloaded_files, frame_meta = download_rrfs_cycle(
                    cycle_date, cycle_hour,
                    fhr_start=0, fhr_end=max_fhr,
                    temp_levels=download_levels,
                    max_workers=config.MAX_PARALLEL_DOWNLOADS
                )
                date_str = f"{cycle_date[:4]}-{cycle_date[4:6]}-{cycle_date[6:]}"
                start_time_str = f"{cycle_hour:02d}:00"

            else:
                # MRMS: time-window approach (unchanged)
                if is_latest:
                    now_utc = datetime.utcnow()
                    start_dt = now_utc - timedelta(hours=window_hours)
                    date_str = start_dt.strftime('%Y-%m-%d')
                    start_time_str = start_dt.strftime('%H:%M')
                else:
                    start_dt = parse_datetime(date_str, start_time_str)
                end_dt = start_dt + timedelta(hours=window_hours)

                intervals = config.SOURCE_INTERVALS.get('MRMS',
                    {'latest': 2, 'historical': 15})
                interval = intervals['latest'] if is_latest else intervals['historical']

                downloaded_files = download_isotherm_time_window(
                    start_dt, end_dt,
                    temp_levels=download_levels,
                    interval_minutes=interval,
                    max_workers=config.MAX_PARALLEL_DOWNLOADS
                )

        total_files = sum(len(v) for v in downloaded_files.values())
        if total_files == 0:
            return (None, None,
                    html.Div("No data found.", style={'color': '#e94560'}),
                    0, {}, 0,
                    create_empty_figure("No data found. Try a more recent date/cycle."),
                    None, None, date_str, start_time_str)

        with PerformanceTimer("Data loading"):
            processed_data = load_time_window(downloaded_files, preview_mode,
                                              source=source)

        # Build master time list from UNION of all levels' valid_dts.
        # This ensures tile indices are aligned across temp levels
        # (prevents the reversal bug where different levels have different
        # frames at the same slider position).
        master_dts = set()
        for temp in download_levels:
            for dt, _ in downloaded_files.get(temp, []):
                master_dts.add(dt)
        time_list = sorted(master_dts)

        if not time_list:
            return (None, None,
                    html.Div("Failed to load.", style={'color': '#e94560'}),
                    0, {}, 0,
                    create_empty_figure("Failed to load data."),
                    None, None, date_str, start_time_str)

        # Build valid_dt -> DataArray mapping for each level.
        # load_time_window preserves indices (None for failed loads),
        # so we can zip file_list with arrays safely.
        dt_to_da = {}
        for temp in download_levels:
            file_list = downloaded_files.get(temp, [])
            das = processed_data.get(temp, [])
            mapping = {}
            for (dt, _), da in zip(file_list, das):
                if da is not None:
                    mapping[dt] = da
            dt_to_da[temp] = mapping

        # Rebuild frame_meta aligned to master time_list
        if is_model and cycle_dt:
            frame_meta = []
            for dt in time_list:
                fhr = int((dt - cycle_dt).total_seconds() / 3600)
                frame_meta.append({
                    'init': f"{cycle_dt.hour:02d}Z",
                    'fhr': fhr,
                    'valid': dt.isoformat(),
                })

        if is_model:
            for temp in download_levels:
                mapping = dt_to_da[temp]
                logger.info(f"  Level {temp}C: {len(mapping)} frames loaded")

        cache_key = f"{source}_{date_str}_{start_time_str}_{window_hours}"
        data_cache.set(cache_key, processed_data)

        # Pre-render ALL tiles, aligned to master time list
        min_dbz, max_dbz = (dbz_range or [config.DEFAULT_MIN_DBZ,
                                           config.DEFAULT_MAX_DBZ])
        tile_urls = {}
        transparent = create_transparent_png()

        with PerformanceTimer("Tile pre-rendering"):
            for temp in download_levels:
                mapping = dt_to_da[temp]
                render_tasks = []
                for i, dt in enumerate(time_list):
                    if dt in mapping:
                        render_tasks.append((i, mapping[dt]))

                def _render_tile(args, _temp=temp):
                    i, da = args
                    tile_id = (f"{cache_key}_{_temp}_{i}_"
                               f"{int(min_dbz)}_{int(max_dbz)}")
                    lat_coords = da.coords['latitude'].values
                    lat_1d = (lat_coords if lat_coords.ndim == 1
                              else lat_coords[:, 0])
                    return i, refl_to_png(da.values, min_dbz, max_dbz,
                                          tile_id, lat_arr=lat_1d)

                with ThreadPoolExecutor(
                    max_workers=config.MAX_PARALLEL_PROCESSING
                ) as executor:
                    results = list(executor.map(_render_tile, render_tasks))

                url_map = dict(results)
                tile_urls[str(temp)] = [
                    url_map.get(i, transparent)
                    for i in range(len(time_list))
                ]
                logger.info(f"  {temp}C: {len(render_tasks)}/{len(time_list)} "
                            f"tiles rendered")
            total_tiles = sum(
                1 for urls in tile_urls.values()
                for u in urls if u != transparent
            )
            logger.info(f"Pre-rendered {total_tiles} tiles")

        # Get coordinates from first available DataArray
        first_da = None
        for temp in download_levels:
            mapping = dt_to_da[temp]
            for dt in time_list:
                if dt in mapping:
                    first_da = mapping[dt]
                    break
            if first_da is not None:
                break

        coordinates = get_coordinates(first_da)

        # GLM tiles are loaded on-demand when the user enables a GLM overlay
        # (see update_lightning_overlays callback). This avoids 20-40s of
        # upfront download + pre-rendering.
        glm_tile_urls = None

        # Initial tile URL and timestamp
        initial_url = tile_urls.get(str(active_temp),
                                     list(tile_urls.values())[0])[0]

        fig = create_figure(
            initial_tile_url=initial_url,
            coordinates=coordinates,
            active_temp=active_temp,
            time_str=time_list[0].strftime('%Y-%m-%d %H:%M UTC'),
            opacity=(opacity or 85) / 100.0,
        )

        # Build store data with frame metadata for models
        store_data = {
            'cache_key': cache_key,
            'time_list': [dt.isoformat() for dt in time_list],
            'temp_levels': config.TEMP_LEVELS,
            'source': source,
            'frame_meta': frame_meta,  # None for MRMS
            'glm_tiles': glm_tile_urls,  # None if no GLM data found
        }

        # Slider marks: F00/F01/... for models, HH:MM for MRMS
        n_marks = len(time_list)
        mark_step = max(1, n_marks // 10)
        if is_model and frame_meta:
            slider_marks = {
                i: f"F{frame_meta[i]['fhr']:02d}"
                for i in range(0, n_marks, mark_step)
            }
        else:
            slider_marks = {
                i: time_list[i].strftime('%H:%M')
                for i in range(0, n_marks, mark_step)
            }

        # Status message
        if is_model and frame_meta:
            init_label = frame_meta[0]['init']
            status_msg = html.Div([
                html.Div(f"{source.upper()} {init_label} Run: "
                         f"F00-F{frame_meta[-1]['fhr']:02d} "
                         f"({n_marks} frames)",
                         style={'color': '#4ade80'}),
            ])
        else:
            file_counts = {t: len(v) for t, v in downloaded_files.items()}
            status_msg = html.Div([
                html.Div(f"MRMS: {n_marks} timesteps",
                         style={'color': '#4ade80'}),
                html.Div(f"Files: {file_counts}",
                         style={'fontSize': '10px'}),
            ])

        return (
            store_data,
            [dt.isoformat() for dt in time_list],
            status_msg,
            len(time_list) - 1,
            slider_marks,
            0,
            fig,
            tile_urls,
            coordinates,
            date_str,
            start_time_str,
        )

    except Exception as e:
        logger.error(f"Failed to load data: {str(e)}", exc_info=True)
        return (None, None,
                html.Div(f"Error: {str(e)}", style={'color': '#e94560'}),
                0, {}, 0,
                create_empty_figure(f"Error: {str(e)}"),
                None, None,
                dash.no_update, dash.no_update)


# --- Frame switching (server-side Patch) ---
@app.callback(
    Output('main-plot', 'figure', allow_duplicate=True),
    Output('timestamp-display', 'children'),
    Input('temp-toggle', 'data'),
    Input('time-slider', 'value'),
    Input('lightning-overlay-checklist', 'value'),
    State('tile-urls-store', 'data'),
    State('data-store', 'data'),
    prevent_initial_call=True
)
def switch_frame(temp_level, time_idx, overlay_values, tile_urls,
                 store_data):
    if not tile_urls or not store_data:
        raise dash.exceptions.PreventUpdate

    urls = tile_urls.get(str(temp_level), [])
    time_list = store_data.get('time_list', [])
    showing_temp = temp_level
    # If requested temp level wasn't downloaded, fall back to whichever is available
    if not urls:
        logger.warning(f"No tiles for {temp_level}C, falling back "
                       f"(available: {[k for k,v in tile_urls.items() if v]})")
        for fb_key, fallback_urls in tile_urls.items():
            if fallback_urls:
                urls = fallback_urls
                showing_temp = int(fb_key)
                break
    if not urls or not time_list:
        raise dash.exceptions.PreventUpdate

    if time_idx >= len(urls):
        time_idx = len(urls) - 1
    if time_idx < 0:
        time_idx = 0

    # Build timestamp display with model run info
    source = store_data.get('source', 'mrms')
    frame_meta = store_data.get('frame_meta')

    temp_label = f"{showing_temp}C"
    if showing_temp != temp_level:
        temp_label += f" (no {temp_level}C data — reload)"
    if frame_meta and time_idx < len(frame_meta) and time_idx < len(time_list):
        meta = frame_meta[time_idx]
        dt = datetime.fromisoformat(time_list[time_idx])
        ts = (f"{source.upper()} {meta['init']} Run \u00b7 "
              f"{temp_label} \u00b7 F{meta['fhr']:02d} \u00b7 "
              f"Valid {dt.strftime('%Y-%m-%d %H:%M UTC')}")
    elif time_idx < len(time_list):
        dt = datetime.fromisoformat(time_list[time_idx])
        ts = f"MRMS {temp_label} \u00b7 {dt.strftime('%Y-%m-%d %H:%M UTC')}"
    else:
        ts = '--:-- UTC'

    # Use Patch to update only the layer source URL — preserves map
    # viewport (center, zoom, bearing) so the user can pan/zoom while
    # the animation plays.  Opacity is handled by the clientside callback.
    fig = dash.Patch()
    enabled = set(overlay_values or [])

    # Reflectivity layer — swap to transparent when unchecked
    if 'reflectivity' in enabled:
        fig['layout']['map']['layers'][0]['source'] = urls[time_idx]
    else:
        fig['layout']['map']['layers'][0]['source'] = create_transparent_png()

    # Historical GLM: swap pre-rendered lightning layers per frame
    cache_key = store_data.get('cache_key', '')
    glm_tiles = store_data.get('glm_tiles') or _glm_tile_cache.get(cache_key)
    if glm_tiles:
        transparent = create_transparent_png()
        _PRODUCT_LAYERS = {
            'fed_1min': 1, 'fed_5min': 2, 'dfed': 3,
            'count_1min': 4, 'count_5min': 5,
        }
        for product, layer_idx in _PRODUCT_LAYERS.items():
            urls_list = glm_tiles.get(product, [])
            if product in enabled and time_idx < len(urls_list):
                fig['layout']['map']['layers'][layer_idx]['source'] = \
                    urls_list[time_idx]
            else:
                fig['layout']['map']['layers'][layer_idx]['source'] = \
                    transparent

        # Raw flashes
        raw_list = glm_tiles.get('raw_flashes', [])
        if 'raw_flashes' in enabled and time_idx < len(raw_list):
            trace = raw_list[time_idx]
            fig['data'][1]['lat'] = trace['lat']
            fig['data'][1]['lon'] = trace['lon']
            fig['data'][1]['marker']['color'] = trace['marker_color']
            fig['data'][1]['marker']['opacity'] = trace['marker_opacity']
        else:
            # Keep an invisible anchor point so Plotly doesn't reset
            # the map layers when the only trace is empty.
            fig['data'][1]['lat'] = []
            fig['data'][1]['lon'] = []
            fig['data'][1]['marker']['color'] = []
            fig['data'][1]['marker']['opacity'] = []

    return fig, ts


# --- Opacity slider (clientside — direct MapLibre API) ---
app.clientside_callback(
    """
    function(opacity) {
        if (opacity === null || opacity === undefined)
            return window.dash_clientside.no_update;
        var op = opacity / 100.0;

        // #main-plot is the Dash dcc.Graph wrapper — the real Plotly graph
        // div with _fullLayout is a child (typically .js-plotly-plot).
        var wrapper = document.getElementById('main-plot');
        if (!wrapper) return window.dash_clientside.no_update;

        var gd = wrapper.querySelector('.js-plotly-plot') || wrapper;
        if (!gd._fullLayout) {
            // Search all descendant divs for the one with _fullLayout
            var divs = wrapper.querySelectorAll('div');
            for (var i = 0; i < divs.length; i++) {
                if (divs[i]._fullLayout) {
                    gd = divs[i];
                    break;
                }
            }
        }

        if (!gd._fullLayout) return window.dash_clientside.no_update;

        // Find the MapLibre map instance in Plotly's subplot structure
        var fl = gd._fullLayout;
        var map = null;
        var keys = Object.keys(fl);
        for (var k = 0; k < keys.length; k++) {
            var obj = fl[keys[k]];
            if (obj && obj._subplot && obj._subplot.map) {
                map = obj._subplot.map;
                break;
            }
        }

        if (!map) return window.dash_clientside.no_update;

        // Set opacity only on the FIRST raster layer (reflectivity at layers[0])
        // GLM overlay layers (1-4) have opacity managed by lightning clientside callback
        var style = map.getStyle();
        var layers = style.layers;
        var rasterCount = 0;
        for (var j = 0; j < layers.length; j++) {
            if (layers[j].type === 'raster') {
                if (rasterCount === 0) {
                    map.setPaintProperty(layers[j].id, 'raster-opacity', op);
                }
                rasterCount++;
            }
        }
        return window.dash_clientside.no_update;
    }
    """,
    Output('play-state', 'data', allow_duplicate=True),
    Input('opacity-slider', 'value'),
    prevent_initial_call=True
)


# --- Lightning opacity slider (clientside — direct MapLibre API) ---
app.clientside_callback(
    """
    function(opacity) {
        if (opacity === null || opacity === undefined)
            return window.dash_clientside.no_update;
        var op = opacity / 100.0;

        var wrapper = document.getElementById('main-plot');
        if (!wrapper) return window.dash_clientside.no_update;

        var gd = wrapper.querySelector('.js-plotly-plot') || wrapper;
        if (!gd._fullLayout) {
            var divs = wrapper.querySelectorAll('div');
            for (var i = 0; i < divs.length; i++) {
                if (divs[i]._fullLayout) {
                    gd = divs[i];
                    break;
                }
            }
        }

        if (!gd._fullLayout) return window.dash_clientside.no_update;

        var fl = gd._fullLayout;
        var map = null;
        var keys = Object.keys(fl);
        for (var k = 0; k < keys.length; k++) {
            var obj = fl[keys[k]];
            if (obj && obj._subplot && obj._subplot.map) {
                map = obj._subplot.map;
                break;
            }
        }

        if (!map) return window.dash_clientside.no_update;

        // Set opacity on raster layers 1-5 (GLM overlays), skip 0 (reflectivity)
        var style = map.getStyle();
        var layers = style.layers;
        var rasterCount = 0;
        for (var j = 0; j < layers.length; j++) {
            if (layers[j].type === 'raster') {
                if (rasterCount >= 1 && rasterCount <= 5) {
                    map.setPaintProperty(layers[j].id, 'raster-opacity', op);
                }
                rasterCount++;
            }
        }
        return window.dash_clientside.no_update;
    }
    """,
    Output('play-state', 'data', allow_duplicate=True),
    Input('lightning-opacity-slider', 'value'),
    prevent_initial_call=True
)


# --- Tile prefetching (browser cache warm-up) ---
app.clientside_callback(
    """
    function(tileUrls) {
        if (!tileUrls) return window.dash_clientside.no_update;
        Object.values(tileUrls).forEach(function(urls) {
            urls.forEach(function(url) {
                var img = new Image();
                img.src = url;
            });
        });
        return window.dash_clientside.no_update;
    }
    """,
    Output('play-state', 'data', allow_duplicate=True),
    Input('tile-urls-store', 'data'),
    prevent_initial_call=True
)


# --- Lightning overlay refresh ---
@app.callback(
    Output('main-plot', 'figure', allow_duplicate=True),
    Input('lightning-interval', 'n_intervals'),
    Input('lightning-overlay-checklist', 'value'),
    State('tile-urls-store', 'data'),
    State('data-store', 'data'),
    State('time-slider', 'value'),
    prevent_initial_call=True
)
def update_lightning_overlays(n_intervals, overlay_values, tile_urls,
                              store_data, time_idx):
    """Refresh all GLM overlays: gridded products (layers 1-5) and raw
    flash points (trace index 1) via dash.Patch().

    In historical mode (glm_tiles present in store_data), interval ticks
    are skipped — frame switching handles layer updates. Checklist changes
    re-apply pre-rendered tiles for the current frame.

    Opacity is handled by a separate clientside callback that targets
    MapLibre's raster-opacity directly.
    """
    if not tile_urls:
        raise dash.exceptions.PreventUpdate

    # Historical mode: check data-store first, then module-level cache
    cache_key = (store_data or {}).get('cache_key', '')
    glm_tiles = (store_data or {}).get('glm_tiles') or _glm_tile_cache.get(cache_key)

    # On-demand GLM loading: if a gridded GLM overlay is enabled but
    # tiles haven't been rendered yet, download + render now.
    # raw_flashes has a live DB fallback, so it doesn't trigger this.
    _GRIDDED_GLM = {'fed_1min', 'fed_5min', 'dfed', 'count_1min', 'count_5min'}
    enabled_gridded = set(overlay_values or []) & _GRIDDED_GLM
    if not glm_tiles and enabled_gridded and cache_key and store_data:
        time_list_raw = store_data.get('time_list', [])
        if time_list_raw:
            time_list = [datetime.fromisoformat(s) for s in time_list_raw]
            glm_start = time_list[0] - timedelta(minutes=10)
            glm_end = time_list[-1]
            logger.info("GLM on-demand: downloading historical flashes...")
            historical_flashes = download_glm_time_range(glm_start, glm_end)
            if historical_flashes:
                logger.info("GLM on-demand: rendering tiles...")
                glm_tiles = _prerender_glm_tiles(
                    historical_flashes, time_list, cache_key)
            else:
                glm_tiles = None
            _glm_tile_cache[cache_key] = glm_tiles

    if glm_tiles:
        if ctx.triggered_id == 'lightning-interval':
            raise dash.exceptions.PreventUpdate
        # Checklist changed — update layers for current frame
        enabled = set(overlay_values or [])
        transparent = create_transparent_png()
        fig = dash.Patch()
        _PRODUCT_LAYERS = {
            'fed_1min': 1, 'fed_5min': 2, 'dfed': 3,
            'count_1min': 4, 'count_5min': 5,
        }
        idx = time_idx or 0
        for product, layer_idx in _PRODUCT_LAYERS.items():
            urls_list = glm_tiles.get(product, [])
            if product in enabled and idx < len(urls_list):
                fig['layout']['map']['layers'][layer_idx]['source'] = \
                    urls_list[idx]
            else:
                fig['layout']['map']['layers'][layer_idx]['source'] = \
                    transparent
        # Raw flashes
        raw_list = glm_tiles.get('raw_flashes', [])
        if 'raw_flashes' in enabled and idx < len(raw_list):
            trace = raw_list[idx]
            fig['data'][1]['lat'] = trace['lat']
            fig['data'][1]['lon'] = trace['lon']
            fig['data'][1]['marker']['color'] = trace['marker_color']
            fig['data'][1]['marker']['opacity'] = trace['marker_opacity']
        else:
            fig['data'][1]['lat'] = []
            fig['data'][1]['lon'] = []
            fig['data'][1]['marker']['color'] = []
            fig['data'][1]['marker']['opacity'] = []
        return fig

    enabled = set(overlay_values or [])
    now_ts = time.time()
    transparent_url = create_transparent_png()
    epoch_tag = int(now_ts)

    fig = dash.Patch()

    # ── Query flash data as needed ──
    flashes_1min = None
    flashes_5min = None
    flashes_old_5min = None

    need_1min = 'fed_1min' in enabled or 'count_1min' in enabled
    need_5min = 'fed_5min' in enabled or 'count_5min' in enabled or 'dfed' in enabled

    if need_1min:
        _raw = query_flashes_time_range(now_ts - 60, now_ts)
        flashes_1min = [f for f in _raw if f['quality_flag'] == 0]
    if need_5min:
        _raw = query_flashes_time_range(now_ts - 300, now_ts)
        flashes_5min = [f for f in _raw if f['quality_flag'] == 0]
    if 'dfed' in enabled:
        _raw = query_flashes_time_range(now_ts - 600, now_ts - 300)
        flashes_old_5min = [f for f in _raw if f['quality_flag'] == 0]

    # ── Gridded overlays (layers 1-5) ──

    # Layer 1: FED 1-min
    if 'fed_1min' in enabled and flashes_1min:
        grid = compute_fed(flashes_1min)
        url = render_grid_contour_png(grid, 'fed', f'fed1_{epoch_tag}',
                                      vmin=0, vmax=20)
        fig['layout']['map']['layers'][1]['source'] = url
    else:
        fig['layout']['map']['layers'][1]['source'] = transparent_url

    # Layer 2: FED 5-min
    if 'fed_5min' in enabled and flashes_5min:
        grid = compute_fed(flashes_5min)
        url = render_grid_contour_png(grid, 'fed', f'fed5_{epoch_tag}',
                                      vmin=0, vmax=50)
        fig['layout']['map']['layers'][2]['source'] = url
    else:
        fig['layout']['map']['layers'][2]['source'] = transparent_url

    # Layer 3: dFED (current 5min vs previous 5min)
    if 'dfed' in enabled and flashes_5min and flashes_old_5min:
        grid = compute_dfed(flashes_5min, flashes_old_5min)
        url = render_grid_contour_png(grid, 'dfed', f'dfed_{epoch_tag}',
                                      vmin=0, vmax=10, diverging=True)
        fig['layout']['map']['layers'][3]['source'] = url
    else:
        fig['layout']['map']['layers'][3]['source'] = transparent_url

    # Layer 4: Count 1-min
    if 'count_1min' in enabled and flashes_1min:
        grid = compute_flash_count(flashes_1min)
        url = render_grid_contour_png(grid, 'flash_count', f'fc1_{epoch_tag}',
                                      vmin=0, vmax=10)
        fig['layout']['map']['layers'][4]['source'] = url
    else:
        fig['layout']['map']['layers'][4]['source'] = transparent_url

    # Layer 5: Count 5-min
    if 'count_5min' in enabled and flashes_5min:
        grid = compute_flash_count(flashes_5min)
        url = render_grid_contour_png(grid, 'flash_count', f'fc5_{epoch_tag}',
                                      vmin=0, vmax=10)
        fig['layout']['map']['layers'][5]['source'] = url
    else:
        fig['layout']['map']['layers'][5]['source'] = transparent_url

    # ── Raw flash points (trace index 0) ──
    if 'raw_flashes' in enabled:
        since_ts = now_ts - 300  # 5 minutes
        rows = query_flashes(since_ts)
        trace_data = build_lightning_trace_data(rows, now_ts)
        fig['data'][1]['lat'] = trace_data['lat']
        fig['data'][1]['lon'] = trace_data['lon']
        fig['data'][1]['marker']['color'] = trace_data['marker_color']
        fig['data'][1]['marker']['opacity'] = trace_data['marker_opacity']
    else:
        fig['data'][1]['lat'] = []
        fig['data'][1]['lon'] = []
        fig['data'][1]['marker']['color'] = []
        fig['data'][1]['marker']['opacity'] = []

    # Clean up old grid tile PNGs (>5 min old)
    _cleanup_old_grid_tiles(now_ts)

    active_overlays = len(enabled)
    logger.debug(f"Lightning overlays updated: {active_overlays} active")
    return fig


def _cleanup_old_grid_tiles(now_ts: float, max_age_sec: float = 300):
    """Remove old GLM grid tile PNGs to prevent disk bloat."""
    from modules.glm_grid import TILES_DIR as GLM_TILES_DIR
    prefixes = ('fed1_', 'fed5_', 'dfed_', 'fc1_', 'fc5_',
                 'hfed1_', 'hfed5_', 'hdfed_', 'hfc1_', 'hfc5_')
    for p in GLM_TILES_DIR.iterdir():
        if p.name.startswith(prefixes) and p.suffix == '.png':
            try:
                # Extract epoch tag from filename
                stem = p.stem
                parts = stem.rsplit('_', 1)
                if len(parts) == 2 and parts[1].isdigit():
                    tile_epoch = int(parts[1])
                    if now_ts - tile_epoch > max_age_sec:
                        p.unlink()
            except (ValueError, OSError):
                pass


# --- Time slider controls ---
# Dwell: pause on the last frame for DWELL_TICKS extra interval cycles before looping
DWELL_TICKS = 3  # 3 × 500ms = 1.5s pause on last frame

@app.callback(
    Output('time-slider', 'value', allow_duplicate=True),
    Output('dwell-counter', 'data'),
    Input('btn-first', 'n_clicks'),
    Input('btn-prev', 'n_clicks'),
    Input('btn-next', 'n_clicks'),
    Input('btn-last', 'n_clicks'),
    Input('interval', 'n_intervals'),
    State('time-slider', 'value'),
    State('time-slider', 'max'),
    State('dwell-counter', 'data'),
    prevent_initial_call=True
)
def control_time_slider(first, prev, next_btn, last, interval_count,
                       current_val, max_val, dwell):
    if max_val == 0:
        return 0, 0

    triggered_id = ctx.triggered_id

    if triggered_id == 'btn-first':
        return 0, 0
    elif triggered_id == 'btn-prev':
        return max(0, current_val - 1), 0
    elif triggered_id == 'btn-next':
        return min(max_val, current_val + 1), 0
    elif triggered_id == 'btn-last':
        return max_val, 0
    elif triggered_id == 'interval':
        if current_val >= max_val:
            # We're on the last frame — dwell before looping
            if (dwell or 0) < DWELL_TICKS:
                return dash.no_update, (dwell or 0) + 1
            # Dwell complete, loop back
            return 0, 0
        return current_val + 1, 0

    return current_val, 0


# --- Play/Pause ---
@app.callback(
    Output('interval', 'disabled'),
    Output('btn-play', 'children'),
    Input('btn-play', 'n_clicks'),
    State('interval', 'disabled'),
    prevent_initial_call=True
)
def toggle_play(n_clicks, is_disabled):
    if n_clicks == 0:
        return True, '\u25B6'
    if is_disabled:
        return False, '\u23F8'
    else:
        return True, '\u25B6'


# ============================================================================
# Run
# ============================================================================

if __name__ == '__main__':
    logger.info("Starting MRMS Reflectivity Viewer")
    logger.info(f"Access at: http://{config.DASH_HOST}:{config.DASH_PORT}")

    app.run(
        host=config.DASH_HOST,
        port=config.DASH_PORT,
        debug=config.DASH_DEBUG,
        use_reloader=False,
    )
