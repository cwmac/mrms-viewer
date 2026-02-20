"""
MRMS Composite Reflectivity Viewer - Main Dash Application

Interactive web application for viewing NOAA MRMS reflectivity data
at constant temperature surfaces (-10C, -15C).

Full-screen map with floating controls, inspired by the NSSL MRMS Product Viewer.
"""

from collections import OrderedDict
from datetime import datetime, timedelta

import dash
from dash import dcc, html, Input, Output, State, ctx
from flask import send_from_directory, make_response

import config
from modules.download import download_isotherm_time_window
from modules.processing import load_time_window, filter_reflectivity
from modules.visualization import (
    create_figure,
    create_empty_figure,
    refl_to_png,
    get_coordinates,
    TILES_DIR,
)
from modules.utils import (
    parse_datetime,
    PerformanceTimer,
    logger
)


# ============================================================================
# App initialization
# ============================================================================

app = dash.Dash(
    __name__,
    title="MRMS Reflectivity Viewer",
    update_title="Loading...",
    suppress_callback_exceptions=True
)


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
        figure=create_empty_figure("Select options and click Load Data"),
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
            html.Span("MRMS Reflectivity Viewer", className='panel-title'),
            html.Button('\u2212', id='btn-collapse', className='collapse-btn'),
        ], className='panel-header'),

        # Collapsible body
        html.Div(id='panel-body', children=[
            html.Div([
                html.Label("Date"),
                dcc.DatePickerSingle(
                    id='date-picker',
                    date=datetime.utcnow().strftime('%Y-%m-%d'),
                    display_format='YYYY-MM-DD',
                ),
            ], className='panel-field'),

            html.Div([
                html.Label("Start (UTC)"),
                dcc.Input(id='start-time-input', type='text',
                          placeholder='HH:MM',
                          value=(datetime.utcnow() - timedelta(minutes=30)).strftime('%H:%M')),
            ], className='panel-field'),

            html.Div([
                html.Label("Hours"),
                dcc.Dropdown(
                    id='time-window-dropdown',
                    options=[{'label': '30m', 'value': 0.5}] +
                            [{'label': f'{h}h', 'value': h}
                             for h in [1, 2, 3, 4, 6, 8, 12, 24]],
                    value=0.5,
                    clearable=False,
                ),
            ], className='panel-field'),

            html.Div([
                html.Label("Level"),
                dcc.RadioItems(
                    id='temp-toggle',
                    options=[
                        {'label': '-10C', 'value': -10},
                        {'label': '-15C', 'value': -15},
                    ],
                    value=-10, inline=True,
                    className='temp-radio',
                ),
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
                dcc.Checklist(
                    id='preview-mode-toggle',
                    options=[{'label': ' Preview (faster)', 'value': 'preview'}],
                    value=['preview'],
                    className='preview-check',
                ),
            ], className='panel-field'),

            html.Div([
                html.Button('Load Historical', id='load-button', n_clicks=0),
                html.Button('Load Latest', id='load-latest-button', n_clicks=0),
            ], className='panel-actions'),

            html.Div(id='load-status', className='load-status'),
        ]),
    ], className='floating-panel', id='settings-panel'),

    # === FLOATING TIME BAR (bottom) ===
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

        html.Div(id='timestamp-display', className='timestamp-display',
                 children="--:-- UTC"),

        html.Div([
            html.Label("Opacity"),
            dcc.Slider(
                id='opacity-slider',
                min=0, max=100, step=5, value=85,
                marks={},
                tooltip={"placement": "top", "always_visible": False},
            ),
        ], className='opacity-wrap'),

        dcc.Interval(id='interval', interval=500, disabled=True),
    ], className='floating-time-bar', id='time-bar'),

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
    State('date-picker', 'date'),
    State('start-time-input', 'value'),
    State('time-window-dropdown', 'value'),
    State('preview-mode-toggle', 'value'),
    State('temp-toggle', 'value'),
    State('opacity-slider', 'value'),
    State('refl-filter', 'value'),
    prevent_initial_call=True
)
def load_and_process_data(n_clicks, n_clicks_latest, date_str, start_time_str,
                          window_hours, preview_toggle, active_temp, opacity,
                          dbz_range):
    """Download data, pre-render ALL tiles, build figure with single image layer."""
    if n_clicks == 0 and n_clicks_latest == 0:
        return dash.no_update

    empty_return = (None, None,
                    html.Div("Error", style={'color': 'red'}),
                    0, {}, 0, create_empty_figure("Error"), None, None,
                    dash.no_update, dash.no_update)

    try:
        # If "Load Latest" was clicked, use current UTC time
        if ctx.triggered_id == 'load-latest-button':
            now_utc = datetime.utcnow()
            start_dt = now_utc - timedelta(hours=window_hours)
            date_str = start_dt.strftime('%Y-%m-%d')
            start_time_str = start_dt.strftime('%H:%M')
        else:
            start_dt = parse_datetime(date_str, start_time_str)
        end_dt = start_dt + timedelta(hours=window_hours)
        logger.info(f"Loading data from {start_dt} to {end_dt}")

        preview_mode = 'preview' in (preview_toggle or [])
        is_latest = ctx.triggered_id == 'load-latest-button'
        interval = 2 if is_latest else 15

        with PerformanceTimer("Data download"):
            downloaded_files = download_isotherm_time_window(
                start_dt, end_dt,
                temp_levels=config.TEMP_LEVELS,
                interval_minutes=interval,
                max_workers=config.MAX_PARALLEL_DOWNLOADS
            )

        total_files = sum(len(v) for v in downloaded_files.values())
        if total_files == 0:
            return (None, None,
                    html.Div("No data found.", style={'color': '#e94560'}),
                    0, {}, 0,
                    create_empty_figure("No data found. Try a more recent date."),
                    None, None, date_str, start_time_str)

        with PerformanceTimer("Data loading"):
            processed_data = load_time_window(downloaded_files, preview_mode)

        # Build time list
        time_list = []
        for temp_level in config.TEMP_LEVELS:
            if downloaded_files.get(temp_level):
                time_list = [dt for dt, _ in downloaded_files[temp_level]]
                break

        if not time_list:
            return (None, None,
                    html.Div("Failed to load.", style={'color': '#e94560'}),
                    0, {}, 0,
                    create_empty_figure("Failed to load data."),
                    None, None, date_str, start_time_str)

        cache_key = f"{date_str}_{start_time_str}_{window_hours}"
        data_cache.set(cache_key, processed_data)

        # Pre-render ALL tiles
        min_dbz, max_dbz = (dbz_range or [config.DEFAULT_MIN_DBZ, config.DEFAULT_MAX_DBZ])
        tile_urls = {}

        with PerformanceTimer("Tile pre-rendering"):
            for temp in config.TEMP_LEVELS:
                urls = []
                for i, da in enumerate(processed_data.get(temp, [])):
                    tile_id = f"{cache_key}_{temp}_{i}_{int(min_dbz)}_{int(max_dbz)}"
                    url = refl_to_png(da.values, min_dbz, max_dbz, tile_id)
                    urls.append(url)
                tile_urls[str(temp)] = urls
            total_tiles = sum(len(v) for v in tile_urls.values())
            logger.info(f"Pre-rendered {total_tiles} tiles")

        # Get coordinates
        first_da = None
        for temp in config.TEMP_LEVELS:
            das = processed_data.get(temp, [])
            if das:
                first_da = das[0]
                break

        coordinates = get_coordinates(first_da)

        # Initial tile URL
        initial_url = tile_urls.get(str(active_temp), list(tile_urls.values())[0])[0]
        time_str = time_list[0].strftime('%Y-%m-%d %H:%M UTC')

        fig = create_figure(
            initial_tile_url=initial_url,
            coordinates=coordinates,
            active_temp=active_temp,
            time_str=time_str,
            opacity=(opacity or 85) / 100.0,
        )

        store_data = {
            'cache_key': cache_key,
            'time_list': [dt.isoformat() for dt in time_list],
            'temp_levels': config.TEMP_LEVELS,
        }

        slider_marks = {
            i: time_list[i].strftime('%H:%M')
            for i in range(0, len(time_list), max(1, len(time_list) // 10))
        }

        file_counts = {t: len(v) for t, v in downloaded_files.items()}
        status_msg = html.Div([
            html.Div(f"Loaded {len(time_list)} timesteps",
                     style={'color': '#4ade80'}),
            html.Div(f"Files: {file_counts}", style={'fontSize': '10px'}),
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
        logger.error(f"Failed to load data: {str(e)}")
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
    Input('temp-toggle', 'value'),
    Input('time-slider', 'value'),
    Input('opacity-slider', 'value'),
    State('tile-urls-store', 'data'),
    State('coordinates-store', 'data'),
    State('data-store', 'data'),
    prevent_initial_call=True
)
def switch_frame(temp_level, time_idx, opacity, tile_urls, coordinates, store_data):
    if not tile_urls or not store_data or not coordinates:
        raise dash.exceptions.PreventUpdate

    urls = tile_urls.get(str(temp_level), [])
    time_list = store_data.get('time_list', [])
    if not urls or not time_list:
        raise dash.exceptions.PreventUpdate

    if time_idx >= len(urls):
        time_idx = len(urls) - 1
    if time_idx < 0:
        time_idx = 0

    op = (opacity or 85) / 100.0

    patched = dash.Patch()
    patched['layout']['map']['layers'] = [{
        'sourcetype': 'image',
        'source': urls[time_idx],
        'coordinates': coordinates,
        'below': 'traces',
        'opacity': op,
    }]

    ts = '--:-- UTC'
    if time_idx < len(time_list):
        dt = datetime.fromisoformat(time_list[time_idx])
        ts = dt.strftime('%Y-%m-%d %H:%M UTC')

    return patched, ts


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
        debug=config.DASH_DEBUG
    )
