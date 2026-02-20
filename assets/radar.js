/**
 * Apply raster-resampling: nearest to Plotly's MapLibre raster layers.
 * Plotly hardcodes 'linear' in its layers.js and doesn't expose this setting.
 * This script finds the MapLibre map instance and overrides it.
 */
(function() {
    function findMapInstance() {
        var plotDiv = document.getElementById('main-plot');
        if (!plotDiv || !plotDiv._fullLayout) return null;
        var fl = plotDiv._fullLayout;

        // Deep search: look through all properties for a MapLibre map
        var keys = Object.keys(fl);
        for (var i = 0; i < keys.length; i++) {
            var val = fl[keys[i]];
            if (!val || typeof val !== 'object') continue;

            // Check _subplot.map
            if (val._subplot) {
                if (val._subplot.map && typeof val._subplot.map.addSource === 'function') {
                    return val._subplot.map;
                }
                if (typeof val._subplot.addSource === 'function') {
                    return val._subplot;
                }
            }
        }

        // Try _plots if it exists
        if (fl._plots) {
            var plotKeys = Object.keys(fl._plots);
            for (var j = 0; j < plotKeys.length; j++) {
                var plot = fl._plots[plotKeys[j]];
                if (plot && plot.map && typeof plot.map.addSource === 'function') {
                    return plot.map;
                }
                if (plot && typeof plot.addSource === 'function') {
                    return plot;
                }
            }
        }

        return null;
    }

    function applyNearest() {
        try {
            var map = findMapInstance();
            if (!map || !map.isStyleLoaded || !map.isStyleLoaded()) return;
            var style = map.getStyle();
            if (!style || !style.layers) return;
            for (var i = 0; i < style.layers.length; i++) {
                var layer = style.layers[i];
                if (layer.type === 'raster') {
                    var current = map.getPaintProperty(layer.id, 'raster-resampling');
                    if (current !== 'nearest') {
                        map.setPaintProperty(layer.id, 'raster-resampling', 'nearest');
                        console.log('radar.js: set nearest resampling on', layer.id);
                    }
                }
            }
        } catch(e) {
            // Silently retry on next interval
        }
    }

    // Poll every 200ms to catch new/rebuilt layers after Patch updates
    setInterval(applyNearest, 200);
})();
