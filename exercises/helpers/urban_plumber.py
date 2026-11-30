"""Prepare offline TEB inputs from a local Urban-PLUMBER v1 site directory.

`tower_inputs` reads the site CSV with pandas and the forcing and observation
NetCDFs with xarray's netCDF4 engine. NumPy handles wind and radiation.
TEB-MSU's `forcing_utils` aligns the time series. The stock CAPITOUL namelist
from the checkout selected by `setup()` supplies the starting values.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import xarray as xr

from .model import FIELDS, check_forcing, parameters


def _surface_albedos(midday, roof, aspect):
    """Estimate roof, road and wall albedos with SURY equations 15–16.

    `midday` is the observed midday albedo of the whole footprint, `roof` is
    its roof plan-area fraction, and `aspect` is canyon height divided by width.
    Return namelist overrides, or an empty dict if an inferred albedo falls
    outside [0, 1].
    """
    # Toulouse reference materials: keep the asphalt fixed and scale roof and wall together.
    road_ref, roof_ref, wall_ref = 0.08, 0.15, 0.25
    canyon_weight = (1 - roof) * np.exp(-0.6 * aspect) / (1 + 2 * aspect)
    scale = (midday - canyon_weight * road_ref) / (
        roof * roof_ref + canyon_weight * 2 * aspect * wall_ref
    )
    roof_albedo, wall_albedo = float(scale * roof_ref), float(scale * wall_ref)
    if not (0 <= roof_albedo <= 1 and 0 <= wall_albedo <= 1):
        warnings.warn("The SURY estimate is outside physical albedo bounds. "
                      "Keeping the three albedos from the CAPITOUL namelist.", stacklevel=2)
        return {}
    if not 0.5 <= scale <= 2:
        warnings.warn(f"SURY albedo scale {scale:.2f} is far from the Toulouse reference. "
                      "Review the inferred roof and wall albedos.", stacklevel=2)
    return dict(urb_alb_rf_so=roof_albedo, urb_alb_rd_so=road_ref, urb_alb_wl_so=wall_albedo)


def site_namelist(site_file, utc_offset):
    """Configure the tower location and district from site metadata.

    Parameters
    ----------
    site_file : str or Path
        Path to `<SITE>_sitedata_v1.csv` with `parameter` and `value` columns.
    utc_offset : int or integer-valued float
        Local standard time minus UTC in hours (−12 to +14), from the forcing
        NetCDF attribute `local_utc_offset_hours`.

    Returns
    -------
    site : dict
        `lat` and `lon` in degrees north and east, `height` in metres above
        the mean roof (instrument height above ground minus mean building
        height), and `utc` in whole hours (local standard time minus UTC).
    namelist : f90nml.Namelist
        Complete `tebopts` and `tebparams` groups. Building use, thermal
        properties and schedules come from the TEB-MSU CAPITOUL namelist.
    """
    table = pd.read_csv(site_file, usecols=["parameter", "value"]).dropna(subset=["parameter"])
    meta = table.set_index(table["parameter"].str.strip(), verify_integrity=True)["value"]
    required = ("latitude", "longitude", "measurement_height_above_ground", "building_mean_height",
                "canyon_height_width_ratio", "roof_area_fraction", "tree_area_fraction",
                "grass_area_fraction", "bare_soil_area_fraction")
    values = pd.to_numeric(meta.reindex(required), errors="coerce")
    invalid = values.index[~np.isfinite(values)]
    if len(invalid):
        raise ValueError(f"{site_file}: missing or invalid {', '.join(invalid)}")

    lat, lon = float(values.latitude), float(values.longitude)
    height, aspect = float(values.building_mean_height), float(values.canyon_height_width_ratio)
    above_roof = float(values.measurement_height_above_ground) - height
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError(f"{site_file}: invalid latitude or longitude")
    if min(height, aspect, above_roof) <= 0:
        raise ValueError(f"{site_file}: require positive building height, canyon H/W and tower height above roof")
    offset = float(utc_offset)
    if not offset.is_integer() or not -12 <= offset <= 14:
        raise ValueError("The TEB traffic schedule requires a valid whole-hour UTC offset.")
    site = {"lat": lat, "lon": lon, "height": above_roof, "utc": int(offset)}

    roof = float(values.roof_area_fraction)
    garden_parts = values[["tree_area_fraction", "grass_area_fraction", "bare_soil_area_fraction"]]
    garden = float(garden_parts.sum())
    if not (0 < roof < 1 and garden_parts.between(0, 1).all() and roof + garden < 1):
        raise ValueError(f"{site_file}: invalid roof or garden fractions, or no road area left")
    water = float(meta.get("water_area_fraction", np.nan))
    if not np.isnan(water) and not (0 <= water <= 1 - roof - garden + 1e-6):
        raise ValueError(f"{site_file}: invalid water_area_fraction")
    if water > 0:
        warnings.warn(f"{site_file}: the single TEB tile represents the water fraction ({water:g}) "
                      "as part of the residual road area.", stacklevel=2)

    params = dict(urb_h_bld=height, urb_h2w=aspect, urb_fr_bld=roof, fr_garden=garden,
                  teb_utc_hour=site["utc"])
    wall_area = float(meta.get("wall_to_plan_area_ratio", np.nan))
    if not np.isnan(wall_area):
        if not np.isfinite(wall_area) or wall_area < 0:
            raise ValueError(f"{site_file}: invalid wall_to_plan_area_ratio")
        # Isotropic estimate for each of the eight wind sectors.
        params["teb_fai"] = [wall_area / np.pi] * 8
    midday = float(meta.get("average_albedo_at_midday", np.nan))
    if np.isnan(midday):
        warnings.warn(f"{site_file}: midday albedo is missing. Keeping the CAPITOUL albedos.", stacklevel=2)
    elif not 0 <= midday <= 1:
        raise ValueError(f"{site_file}: average_albedo_at_midday must be in [0, 1]")
    else:
        params.update(_surface_albedos(midday, roof, aspect))
    return site, parameters(opts={"teb_lgarden": garden > 0}, params=params)


def _capitole_archive_density(temperature, pressure):
    """Reconstruct the air density used to encode FR-Capitole v1 Qtau."""
    celsius = temperature - 273.15
    water = celsius > 0
    # The archive used Buck saturation pressure, with separate water and ice coefficients.
    a = np.where(water, 611.21, 611.15)
    b = np.where(water, 18.729, 23.036)
    c = np.where(water, 257.87, 279.82)
    d = np.where(water, 227.3, 333.7)
    enhancement = 1 + np.where(water, 0.00072, 0.00022) + (pressure / 100) * (
        np.where(water, 3.2e-6, 3.83e-6) + np.where(water, 5.9e-10, 6.4e-10) * celsius**2
    )
    saturation_pressure = a * np.exp((b - celsius / d) * celsius / (celsius + c)) * enhancement
    return pressure / (287.05 * temperature) + saturation_pressure / (461.52 * temperature)


def _tower_files(folder):
    folder = Path(folder)
    code = folder.name
    timeseries = folder / "timeseries"
    files = (folder / f"{code}_sitedata_v1.csv",
             timeseries / f"{code}_metforcing_v1.nc",
             timeseries / f"{code}_clean_observations_v1.nc")
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f"Extract this file from the Urban-PLUMBER v1 archive: {path}")
    return files


def tower_period(folder):
    """Return UTC timestamps (run start, evaluation start, end) for a site directory.

    Use all observation interval ends on the forcing grid and up to 14 days
    of available forcing before the first observation interval for spin-up.
    """
    _, weather_file, obs_file = _tower_files(folder)
    with xr.open_dataset(weather_file, engine="netcdf4") as ds:
        forcing_time = pd.DatetimeIndex(ds.time.values)
        step = pd.Timedelta(seconds=float(ds.attrs["timestep_interval_seconds"]))
    with xr.open_dataset(obs_file, engine="netcdf4") as ds:
        observed_ends = pd.DatetimeIndex(ds.time.values)
    common_ends = forcing_time[1:].intersection(observed_ends)
    if common_ends.empty:
        raise ValueError("No complete observation intervals on the Urban-PLUMBER forcing grid.")
    evaluation_start = common_ends[0] - step
    return max(forcing_time[0], evaluation_start - pd.Timedelta(days=14)), evaluation_start, common_ends[-1]


def tower_inputs(folder, start, end):
    """Prepare forcing and evaluation data for one Urban-PLUMBER tower.

    Parameters
    ----------
    folder : str or Path
        Site directory (e.g. `FR-Capitole`) holding `<SITE>_sitedata_v1.csv`,
        `timeseries/<SITE>_metforcing_v1.nc` and
        `timeseries/<SITE>_clean_observations_v1.nc`.
    start, end : str or pandas.Timestamp
        Inclusive UTC boundaries on the site's time grid, without a timezone
        suffix. At the archive end, use the last interval mean for the
        final forcing node. Interior nodes use both adjacent intervals.

    Returns
    -------
    weather : pandas.DataFrame
        Ten `Forc_*` fields on UTC nodes. Temperature is in K, specific
        humidity in kg/kg, pressure in Pa, wind speed in m/s and incoming
        radiation in W/m². Wind direction is in degrees clockwise from north
        (wind from). The minimum wind speed is 0.1 m/s. Exact calm nodes
        carry the previous nonzero wind direction, or the first available
        direction for leading calms. A completely calm series uses 180°.
        Rain and snow rates (kg m⁻² s⁻¹) apply to the following interval.
    obs : pandas.DataFrame
        Interval-end sensible (H_TOWN), latent (LE_TOWN) and net radiative
        (RN_TOWN) heat fluxes in W/m². Turbulent heat fluxes are positive
        upward and net radiation is positive downward. USTAR_TOWN is
        friction velocity in m/s, derived from Qtau and air density. Only
        measurements with QC flag 0 are used. Missing observations yield NaN.
    site : dict
        Tower location and forcing reference (`lat`, `lon`, `height`, `utc`),
        as returned by `site_namelist`.
    namelist : f90nml.Namelist
        Site settings to pass to `run_case` as `opts=namelist["tebopts"]`
        and `params=namelist["tebparams"]`.
    """
    from forcing_utils import shortwave_parts, to_forcing_nodes

    start, end = pd.Timestamp(start), pd.Timestamp(end)
    code = Path(folder).name
    site_file, weather_file, obs_file = _tower_files(folder)
    names = ["Tair", "Qair", "PSurf", "Rainf", "Snowf", "SWdown", "LWdown", "Wind_E", "Wind_N"]
    with xr.open_dataset(weather_file, engine="netcdf4") as ds:
        step = pd.Timedelta(seconds=float(ds.attrs["timestep_interval_seconds"]))
        site, namelist = site_namelist(site_file, ds.attrs["local_utc_offset_hours"])
        at_archive_end = end == pd.Timestamp(ds.time.values[-1])
        raw = ds[names].sel(time=slice(start, end + step))
        raw = raw.squeeze(drop=True).to_dataframe()
    direct, diffuse = shortwave_parts(raw.SWdown, raw.index - step / 2, site["lat"], site["lon"])
    means = pd.DataFrame(dict(Forc_TA=raw.Tair, Forc_QA=raw.Qair, Forc_PS=raw.PSurf,
                              Wind_E=raw.Wind_E, Wind_N=raw.Wind_N,
                              Forc_RAIN=raw.Rainf, Forc_SNOW=raw.Snowf, Forc_DIR_SW=direct,
                              Forc_SCA_SW=diffuse, Forc_LW=raw.LWdown))
    if at_archive_end:
        # Repeat the last interval so the terminal node takes its mean.
        means = pd.concat([means, means.loc[[end]].shift(freq=step)])
    weather = to_forcing_nodes(None, means, start, end, step=step, interval_label="end")
    # Centre the measured wind components before deriving the wind-from bearing.
    u, v = weather.pop("Wind_E"), weather.pop("Wind_N")
    speed = np.hypot(u, v)
    direction = (180 + np.degrees(np.arctan2(u, v))) % 360
    calm = speed.eq(0)
    if calm.any():
        direction = direction.mask(calm).ffill().bfill().fillna(180.0)
    # Wall exchange divides by canyon wind speed.
    min_speed = 0.1  # m/s
    below_min = speed.lt(min_speed)
    if below_min.any():
        warnings.warn(f"{code}: raised wind speed to {min_speed} m/s at {below_min.sum()} forcing nodes.",
                      stacklevel=2)
    weather["Forc_WIND"] = speed.clip(lower=min_speed)
    weather["Forc_DIR"] = direction
    weather = weather[FIELDS]
    check_forcing(weather)
    with xr.open_dataset(obs_file, engine="netcdf4") as ds:
        ds = ds.sel(time=slice(start, end)).squeeze(drop=True)
        obs = pd.DataFrame(index=pd.DatetimeIndex(ds.time.values, name="time"))
        for name in ("Qh", "Qle", "SWdown", "SWup", "LWdown", "LWup", "Qtau"):
            if name in ds and name + "_qc" in ds:
                obs[name] = ds[name].where(ds[name + "_qc"] == 0).to_series()
            else:
                obs[name] = np.nan
    obs["RN_TOWN"] = obs.SWdown - obs.SWup + obs.LWdown - obs.LWup
    stress = obs.pop("Qtau")
    stress = stress.where(stress >= 0)
    air = raw.reindex(obs.index)
    if code == "FR-Capitole":
        density = _capitole_archive_density(air.Tair, air.PSurf)
    else:
        gas_constant = 287.05 * (1 - air.Qair) + 461.52 * air.Qair
        density = air.PSurf / (gas_constant * air.Tair)
    # The two supplied v1 sites encoded Qtau as u*² / density. Other sites
    # use the documented stress units unless their processing says otherwise.
    if code in ("FR-Capitole", "MX-Escandon"):
        obs["USTAR_TOWN"] = np.sqrt(stress * density)
    else:
        obs["USTAR_TOWN"] = np.sqrt(stress / density)
    obs = obs.rename(columns={"Qh": "H_TOWN", "Qle": "LE_TOWN"})
    return weather, obs[["H_TOWN", "LE_TOWN", "RN_TOWN", "USTAR_TOWN"]], site, namelist
