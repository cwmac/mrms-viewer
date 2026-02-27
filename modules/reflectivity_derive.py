"""
Reflectivity derivation at arbitrary temperature isotherms.

Computes equivalent reflectivity at the -15C (258K) isotherm by
interpolating hydrometeor mixing ratios from pressure-level data and
applying Smith (1984) / WRF UPP Z-R/Z-S/Z-G relationships.

Used for HRRR and RRFS model data where REFD at 258K is not a
direct output.
"""

import threading
from pathlib import Path
from typing import Optional

import numpy as np
import xarray as xr

import config
from modules.utils import logger, PerformanceTimer

# eccodes/cfgrib is not thread-safe; serialize all GRIB decoding
_cfgrib_lock = threading.Lock()


# Physical constants
R_DRY = 287.05  # Specific gas constant for dry air (J/(kg·K))


def _air_density(pressure_pa: np.ndarray, temperature_k: np.ndarray) -> np.ndarray:
    """Compute air density from pressure and temperature (ideal gas law)."""
    return pressure_pa / (R_DRY * temperature_k)


def interpolate_to_isotherm(field_3d: np.ndarray, tmp_3d: np.ndarray,
                             pressures: np.ndarray,
                             target_temp_k: float = 258.0) -> np.ndarray:
    """
    Interpolate a 3D field to the temperature isotherm level.

    For each grid column, finds the two pressure levels that bracket the
    target temperature and linearly interpolates the field between them.

    Args:
        field_3d: 3D array (n_levels, ny, nx) — field to interpolate
        tmp_3d: 3D array (n_levels, ny, nx) — temperature in Kelvin
        pressures: 1D array of pressure levels (Pa), descending order
            (surface to top, or sorted internally)
        target_temp_k: Target temperature in Kelvin

    Returns:
        2D array (ny, nx) of interpolated values. NaN where the isotherm
        is below the surface or above the top level.
    """
    n_levels, ny, nx = tmp_3d.shape
    result = np.full((ny, nx), np.nan, dtype=np.float32)

    # Ensure pressures are sorted descending (surface first = highest pressure)
    if pressures[0] < pressures[-1]:
        pressures = pressures[::-1]
        tmp_3d = tmp_3d[::-1]
        field_3d = field_3d[::-1]

    # Temperature generally decreases with altitude (decreasing pressure).
    # Find where temperature crosses the target from above.
    for k in range(n_levels - 1):
        # Temperature at this level and the next (higher altitude)
        t_lo = tmp_3d[k]      # lower altitude (warmer)
        t_hi = tmp_3d[k + 1]  # higher altitude (cooler)

        # Find grid points where target is between these two levels
        mask = ((t_lo >= target_temp_k) & (t_hi < target_temp_k)) | \
               ((t_lo <= target_temp_k) & (t_hi > target_temp_k))

        # Skip if no points match
        if not mask.any():
            continue

        # Only interpolate where we haven't already found the isotherm
        mask = mask & np.isnan(result)

        # Linear interpolation weight
        denom = t_lo[mask] - t_hi[mask]
        # Avoid division by zero
        safe = np.abs(denom) > 0.01
        weight = np.zeros_like(denom)
        weight[safe] = (t_lo[mask][safe] - target_temp_k) / denom[safe]
        weight = np.clip(weight, 0, 1)

        # Interpolate the field
        f_lo = field_3d[k][mask]
        f_hi = field_3d[k + 1][mask]
        result[mask] = f_lo + weight * (f_hi - f_lo)

    return result


def compute_reflectivity_from_mixing_ratios(
    rwmr: np.ndarray, snmr: np.ndarray, grle: np.ndarray,
    rho_air: np.ndarray
) -> np.ndarray:
    """
    Compute equivalent reflectivity factor from hydrometeor mixing ratios.

    Based on Smith (1984) and the WRF UPP reflectivity parameterization:
    - Rain: Z_rain = 720 * (rho_air * q_r)^1.75
    - Snow: Z_snow = (|Kice|^2/|Kwater|^2) * Z_factor_snow
    - Graupel: Z_graup = (|Kice|^2/|Kwater|^2) * Z_factor_graupel

    Args:
        rwmr: Rain water mixing ratio (kg/kg), 2D
        snmr: Snow mixing ratio (kg/kg), 2D
        grle: Graupel mixing ratio (kg/kg), 2D
        rho_air: Air density (kg/m^3), 2D

    Returns:
        2D array of reflectivity in dBZ
    """
    # Dielectric factor ratio |K_ice|^2 / |K_water|^2
    K_RATIO = 0.224

    rho_snow = config.REFL_DERIVE_SNOW_DENSITY
    rho_graupel = config.REFL_DERIVE_GRAUPEL_DENSITY

    # Convert mixing ratios to content (kg/m^3)
    # and ensure non-negative
    qr = np.maximum(rwmr * rho_air, 0)  # rain water content
    qs = np.maximum(snmr * rho_air, 0)  # snow water content
    qg = np.maximum(grle * rho_air, 0)  # graupel water content

    # Reflectivity factor Z (mm^6/m^3) for each species
    # Rain: Marshall-Palmer DSD, Z = 720 * (1000*qr)^1.75
    z_rain = 720.0 * np.power(qr * 1000.0 + 1e-12, 1.75)
    z_rain[qr < 1e-10] = 0

    # Snow: Gunn-Marshall DSD, with dielectric correction
    z_snow = K_RATIO * 720.0 * np.power(qs * 1000.0 / rho_snow * 1000.0 + 1e-12, 1.75) * \
             np.power(rho_snow / 1000.0, 1.75) * 1000.0**1.75
    # Simplified: use the standard UPP formulation
    # Z_snow = 0.224 * 720 * (rho_air * qs * 1e3)^1.75 * (1e3/rho_s)^0.75
    z_snow = K_RATIO * 720.0 * np.power(qs * 1e3 + 1e-12, 1.75) * \
             np.power(1e3 / rho_snow, 0.75)
    z_snow[qs < 1e-10] = 0

    # Graupel: similar to snow with different density
    z_graupel = K_RATIO * 720.0 * np.power(qg * 1e3 + 1e-12, 1.75) * \
                np.power(1e3 / rho_graupel, 0.75)
    z_graupel[qg < 1e-10] = 0

    # Total reflectivity factor
    z_total = z_rain + z_snow + z_graupel

    # Convert to dBZ
    dbz = np.full_like(z_total, np.nan)
    valid = z_total > 0
    dbz[valid] = 10.0 * np.log10(z_total[valid])

    return dbz


def _load_3d_fields(data_path: Path):
    """Load TMP and mixing ratios from a multi-field GRIB2 pressure-level file.

    Returns:
        (tmp_3d_xr, pressures_pa, fields_dict) where tmp_3d_xr is the
        xarray DataArray for temperature, pressures_pa is 1-D numpy in Pa,
        and fields_dict maps 'rwmr'/'snmr'/'grle' to 3-D numpy arrays.
    """
    ds_tmp = xr.open_dataset(
        data_path, engine='cfgrib',
        backend_kwargs={'indexpath': '', 'filter_by_keys': {
            'shortName': 't',
            'typeOfLevel': 'isobaricInhPa',
        }}
    )
    tmp_var = list(ds_tmp.data_vars)[0]
    tmp_3d = ds_tmp[tmp_var]  # (isobaricInhPa, y, x)

    pres_dim = [d for d in tmp_3d.dims if 'isobaric' in d.lower()][0]
    pressures_hpa = tmp_3d.coords[pres_dim].values
    pressures_pa = pressures_hpa * 100.0

    fields = {}
    for short_name in ('rwmr', 'snmr', 'grle'):
        try:
            ds_field = xr.open_dataset(
                data_path, engine='cfgrib',
                backend_kwargs={'indexpath': '', 'filter_by_keys': {
                    'shortName': short_name,
                    'typeOfLevel': 'isobaricInhPa',
                }}
            )
            var_name = list(ds_field.data_vars)[0]
            fields[short_name] = ds_field[var_name].values
        except Exception as e:
            logger.warning(f"Could not load {short_name}: {e}")
            fields[short_name] = np.zeros_like(tmp_3d.values)

    return tmp_3d, pressures_pa, fields


def _smith_dbz_at_isotherm(tmp_vals, pressures_pa, fields, target_temp_k):
    """Compute Smith (1984) reflectivity at a single isotherm.

    Returns 2-D dBZ array (ny, nx).
    """
    rwmr_iso = interpolate_to_isotherm(
        fields['rwmr'], tmp_vals, pressures_pa, target_temp_k=target_temp_k)
    snmr_iso = interpolate_to_isotherm(
        fields['snmr'], tmp_vals, pressures_pa, target_temp_k=target_temp_k)
    grle_iso = interpolate_to_isotherm(
        fields['grle'], tmp_vals, pressures_pa, target_temp_k=target_temp_k)

    rho_3d = _air_density(
        pressures_pa[:, None, None] * np.ones_like(tmp_vals), tmp_vals)
    rho_iso = interpolate_to_isotherm(
        rho_3d, tmp_vals, pressures_pa, target_temp_k=target_temp_k)
    rho_iso = np.where(np.isnan(rho_iso), 0.7, rho_iso)

    return compute_reflectivity_from_mixing_ratios(
        rwmr_iso, snmr_iso, grle_iso, rho_iso)


def derive_refd_at_isotherm(data_path: Path, output_path: Path,
                            target_temp_k: float = 258.0,
                            native_ref_path: Optional[Path] = None,
                            ref_temp_k: float = 263.0) -> Optional[Path]:
    """
    Derive reflectivity at an arbitrary temperature isotherm.

    **Delta approach** (when *native_ref_path* is provided):
    Computes Smith (1984) Z at both the target isotherm (258 K) and the
    reference isotherm (263 K), takes the dBZ difference (delta), and
    applies it to the model's native REFD at the reference level.  This
    cancels the absolute calibration bias of the Smith Z-R relationships
    while preserving the physically meaningful change between isotherms:

        final_258K = native_263K + (Smith_258K − Smith_263K)

    **Standalone mode** (no native_ref_path):
    Returns the raw Smith-derived dBZ at the target isotherm.

    Args:
        data_path: Multi-field GRIB2 with TMP + mixing ratios on pressure
                   levels (from download_*_258k_fields).
        output_path: Where to save the 2-D reflectivity NetCDF.
        target_temp_k: Target isotherm in Kelvin (default 258 K = −15 °C).
        native_ref_path: Optional path to the model's native REFD GRIB2 at
                         the reference isotherm (e.g. REFD at 263 K).
        ref_temp_k: Reference isotherm in Kelvin (default 263 K = −10 °C).

    Returns:
        output_path on success, None on failure.
    """
    if output_path.exists():
        logger.info(f"Using cached derived: {output_path.name}")
        return output_path

    temp_c = target_temp_k - 273.15
    try:
        with PerformanceTimer(f"Deriving REFD at {target_temp_k:.0f}K "
                              f"({temp_c:.0f}C) from {data_path.name}"):
            tmp_3d_xr, pressures_pa, fields = _load_3d_fields(data_path)
            pres_dim = [d for d in tmp_3d_xr.dims
                        if 'isobaric' in d.lower()][0]
            tmp_vals = tmp_3d_xr.values

            # Smith dBZ at the target isotherm
            dbz_target = _smith_dbz_at_isotherm(
                tmp_vals, pressures_pa, fields, target_temp_k)

            if native_ref_path is not None and native_ref_path.exists():
                # Delta approach: also derive Smith dBZ at reference isotherm
                dbz_ref = _smith_dbz_at_isotherm(
                    tmp_vals, pressures_pa, fields, ref_temp_k)

                delta = dbz_target - dbz_ref  # should be negative overall

                # Physically, reflectivity must decrease from -10C to
                # -15C (less water content at colder temperatures).
                # Cap delta at 0 to enforce this — prevents the Smith
                # Z-R overestimate in convective ice zones from
                # creating more -15C echoes than -10C.
                delta = np.minimum(delta, 0.0)

                # Load native REFD at the reference isotherm
                if native_ref_path.suffix == '.nc':
                    ds_native = xr.open_dataset(native_ref_path)
                else:
                    ds_native = xr.open_dataset(
                        native_ref_path, engine='cfgrib',
                        backend_kwargs={'indexpath': ''})
                native_var = list(ds_native.data_vars)[0]
                native_dbz = ds_native[native_var].values.astype(np.float32)
                native_dbz[native_dbz < -900] = np.nan

                # Apply delta to native
                dbz = native_dbz + delta

                logger.info(
                    f"Delta approach: native 263K median="
                    f"{np.nanmedian(native_dbz):.1f}, "
                    f"delta median={np.nanmedian(delta):.1f}, "
                    f"final median={np.nanmedian(dbz):.1f} dBZ")
            else:
                # Standalone: raw Smith derivation
                dbz = dbz_target

            # Build output DataArray
            spatial_dims = [d for d in tmp_3d_xr.dims if d != pres_dim]
            var_name = f'refd_{int(target_temp_k)}k'
            da_out = xr.DataArray(
                dbz, dims=spatial_dims,
                coords={k: v for k, v in tmp_3d_xr.coords.items()
                        if k != pres_dim},
                name=var_name,
                attrs={
                    'units': 'dBZ',
                    'long_name': (f'Derived reflectivity at '
                                  f'{target_temp_k:.0f}K ({temp_c:.0f}C)'),
                }
            )

            output_path.parent.mkdir(parents=True, exist_ok=True)
            da_out.to_netcdf(str(output_path))
            logger.info(f"Saved derived REFD {target_temp_k:.0f}K: "
                        f"{output_path.name}")
            return output_path

    except Exception as e:
        logger.error(f"Failed to derive REFD at {target_temp_k:.0f}K: {e}")
        if output_path.exists():
            output_path.unlink()
        return None


def derive_refd_258k_from_layth(refd_263k_path: Path, layth_path: Path,
                                 output_path: Path) -> Optional[Path]:
    """
    Derive reflectivity at 258K (-15C) using LAYTH isothermal thickness.

    Applies an empirical dBZ lapse rate scaled by the thickness of the
    261K-256K layer to the native REFD at 263K:

        REFD_258K = REFD_263K - alpha * (LAYTH / 1000)

    Args:
        refd_263k_path: Path to GRIB2 file with REFD at 263K (-10C).
        layth_path: Path to GRIB2 file with LAYTH (261K-256K layer thickness).
        output_path: Where to save the derived 2D reflectivity NetCDF.

    Returns:
        output_path on success, None on failure.
    """
    if output_path.exists():
        logger.info(f"Using cached LAYTH-derived: {output_path.name}")
        return output_path

    try:
        with PerformanceTimer(f"LAYTH derivation from {refd_263k_path.name}"):
            # Decode GRIB under lock (eccodes is not thread-safe)
            with _cfgrib_lock:
                ds_263k = xr.open_dataset(refd_263k_path, engine='cfgrib',
                                          backend_kwargs={'indexpath': ''})
                var_263k = list(ds_263k.data_vars)[0]
                refd_263k = ds_263k[var_263k].values.astype(np.float32)
                da_ref = ds_263k[var_263k]

                ds_layth = xr.open_dataset(layth_path, engine='cfgrib',
                                          backend_kwargs={'indexpath': ''})
                var_layth = list(ds_layth.data_vars)[0]
                layth_m = ds_layth[var_layth].values.astype(np.float32)

            refd_263k[refd_263k < -900] = np.nan

            # Compute derived 258K reflectivity
            alpha = config.REFL_LAYTH_ALPHA_DBZ_PER_KM
            layth_km = np.maximum(layth_m, 0) / 1000.0
            refd_258k = refd_263k - alpha * layth_km

            # Never exceed the -10C value
            refd_258k = np.minimum(refd_258k, refd_263k)

            # Suppress noise below threshold
            min_dbz = config.REFL_LAYTH_MIN_DBZ
            refd_258k[refd_258k < min_dbz] = np.nan

            # Mask where 263K is NaN
            refd_258k[np.isnan(refd_263k)] = np.nan

            # Diagnostic: pixel ratio
            n_263k = int(np.sum(~np.isnan(refd_263k) & (refd_263k >= min_dbz)))
            n_258k = int(np.sum(~np.isnan(refd_258k)))
            ratio = n_258k / n_263k if n_263k > 0 else 0.0
            logger.info(f"LAYTH derivation: 263K pixels={n_263k}, "
                        f"258K pixels={n_258k}, ratio={ratio:.3f}")

            # Build output DataArray using coords from the 263K file
            da_out = xr.DataArray(
                refd_258k, dims=da_ref.dims,
                coords=da_ref.coords,
                name='refd_258k',
                attrs={
                    'units': 'dBZ',
                    'long_name': 'Derived reflectivity at 258K (-15C) via LAYTH',
                    'alpha_dbz_per_km': alpha,
                }
            )

            output_path.parent.mkdir(parents=True, exist_ok=True)
            da_out.to_netcdf(str(output_path))
            logger.info(f"Saved LAYTH-derived REFD 258K: {output_path.name}")
            return output_path

    except Exception as e:
        logger.error(f"Failed LAYTH derivation: {e}")
        if output_path.exists():
            output_path.unlink()
        return None


# Backward-compatible alias
derive_refd_258k = derive_refd_at_isotherm


__all__ = [
    'interpolate_to_isotherm',
    'compute_reflectivity_from_mixing_ratios',
    'derive_refd_at_isotherm',
    'derive_refd_258k',
    'derive_refd_258k_from_layth',
]
