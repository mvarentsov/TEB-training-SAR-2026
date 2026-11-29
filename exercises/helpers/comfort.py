"""Compare canyon heat exposure over matched local summer hours."""

import numpy as np
import pandas as pd

from .analysis import annual_energy


EXPOSURES = {
    "street": ("MRT_ROAD", "UTCI_ROAD"),
    "sun": ("MRT_ROAD_SUN", "UTCI_ROAD_SUN"),
    "shade": ("MRT_ROAD_SHADE", "UTCI_ROAD_SHADE"),
}
COMFORT_COLUMNS = [
    "HVAC_HEAT", "HVAC_COOL", "T_CANYON", "SUN_FRAC_PED",
    "MRT_ROAD", "MRT_ROAD_SUN", "MRT_ROAD_SHADE",
    "UTCI_ROAD", "UTCI_ROAD_SUN", "UTCI_ROAD_SHADE",
    "MRT_SW_WALL", "MRT_LW_WALL", "U_CAN_PED", "UTCI_WIND_10M",
]


def check_pedestrian_radiation(frame):
    """Check the revised class definitions and the street-mean radiative flux."""
    fraction = frame["SUN_FRAC_PED"]
    if not fraction.between(0, 1).all():
        raise ValueError("Sunlit pedestrian fraction outside [0, 1].")
    street = frame["MRT_ROAD"]
    sun = frame["MRT_ROAD_SUN"]
    shade = frame["MRT_ROAD_SHADE"]
    # Allow a small margin for rounding a near-unity fraction in the CSV.
    if (sun.isna() & (fraction > 1e-8)).any() or (shade.isna() & (fraction < 1 - 1e-8)).any():
        raise ValueError("Missing pedestrian MRT for an occupied exposure class.")
    if ((fraction == 0) & sun.notna()).any():
        raise ValueError("Sunlit MRT reported when the street has no sunlit width.")
    for mrt, utci in EXPOSURES.values():
        if (frame[mrt].isna() & frame[utci].notna()).any():
            raise ValueError(f"{utci} reported for a missing radiation class.")
    # An absent class contributes zero to the flux. Fill only for this identity.
    weighted = fraction * sun.fillna(street)**4 + (1 - fraction) * shade.fillna(street)**4
    if not np.allclose(weighted**0.25, street, rtol=0, atol=2e-4):
        raise ValueError("The sun/shade fluxes do not reconstruct street-width MRT.")


def compare_designs(runs, year, utc_offset):
    """Annual building energy and 95th percentiles on hours shared by all designs."""
    daytime = {}
    summary = {}
    for name, output in runs.items():
        check_pedestrian_radiation(output)
        local = output.index + pd.Timedelta(hours=utc_offset)
        window = ((local.year == year) & local.month.isin([12, 1, 2])
                  & (local.hour >= 10) & (local.hour < 16))
        daytime[name] = output.loc[window]
        summary[name] = annual_energy(output, year, year).loc[year].to_dict()
        summary[name]["daytime_samples"] = int(window.sum())

    for exposure, (mrt, utci) in EXPOSURES.items():
        available = pd.concat(
            {name: values[[mrt, utci]].notna().all(axis=1) for name, values in daytime.items()},
            axis=1, join="outer",
        ).fillna(False)
        common_times = available.index[available.all(axis=1)]
        if exposure == "street" and common_times.empty:
            raise ValueError("No valid summer daytime UTCI observations shared by all designs.")
        for name, values in daytime.items():
            shared = values.loc[common_times]
            row = summary[name]
            row[f"{exposure}_valid"] = int(available[name].sum())
            row[f"{exposure}_shared"] = len(shared)
            row[f"{exposure}_MRT_p95_C"] = shared[mrt].quantile(.95) - 273.15
            row[f"{exposure}_UTCI_p95_C"] = shared[utci].quantile(.95)
            if exposure == "street":
                row["wall_SW_Wm2"] = shared["MRT_SW_WALL"].mean()
                row["wall_LW_Wm2"] = shared["MRT_LW_WALL"].mean()
    return pd.DataFrame.from_dict(summary, orient="index")
