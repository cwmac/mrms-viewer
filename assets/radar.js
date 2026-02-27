/**
 * Force nearest-neighbor (pixelated) rendering on the map canvas.
 *
 * Plotly never sets raster-resampling on MapLibre image layers, and its
 * Patch()-based updates recreate layers every frame, resetting any style
 * overrides.  Instead we patch the WebGL context directly: every call to
 * gl.texParameteri that sets TEXTURE_MAG_FILTER is forced to gl.NEAREST.
 *
 * This gives crisp, blocky pixels when zoomed in — matching how NOAA and
 * NWS radar viewers render gridded data.  The vector basemap (roads, labels)
 * is largely unaffected because vector features are drawn with shaders,
 * not texture lookups.
 */
(function () {
    'use strict';

    function patchCanvas(canvas) {
        if (canvas._radarPatched) return;

        // Get the WebGL context that MapLibre is already using.
        // We must NOT call getContext() with different params or it returns null.
        var gl = canvas.getContext('webgl2') || canvas.getContext('webgl');
        if (!gl) return;

        var orig = gl.texParameteri.bind(gl);
        gl.texParameteri = function (target, pname, param) {
            if (pname === gl.TEXTURE_MAG_FILTER) {
                param = gl.NEAREST;
            }
            return orig(target, pname, param);
        };

        canvas._radarPatched = true;
    }

    // The MapLibre canvas may not exist on first script load.  Poll until
    // it appears, then patch it once.
    var interval = setInterval(function () {
        var canvas = document.querySelector(
            '#main-plot .maplibregl-canvas, #main-plot .mapboxgl-canvas'
        );
        if (canvas) {
            patchCanvas(canvas);
            clearInterval(interval);
        }
    }, 100);
})();
