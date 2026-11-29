"""Diagnostics on UTC interval ends. Heat-flux and energy integrals use trapezoids."""

import numpy as np
import pandas as pd

HVAC = ["HVAC_HEAT", "HVAC_COOL"]
FLUXES = ["H_TOWN", "LE_TOWN", "RN_TOWN"]


def intervals(frame, start, end):
    """Select complete intervals ending in (start, end] from `frame`.

    `frame` is a Series or DataFrame on a regular UTC DatetimeIndex. `start`
    and `end` are grid boundaries given as strings or pandas Timestamps.
    Return the matching rows, raising ValueError if the window is incomplete.
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    step = frame.index[1] - frame.index[0]
    segment = frame.loc[(frame.index > start) & (frame.index <= end)]
    expected = pd.date_range(start + step, end, freq=step)
    if expected.empty or expected[-1] != end or not segment.index.equals(expected):
        raise ValueError(f"Incomplete interval: {start} .. {end}")
    return segment


def annual_energy(model, first_year, last_year):
    step = model.index[1] - model.index[0]
    avg = (model[HVAC] + model[HVAC].shift(1)) / 2
    rows = []
    for year in range(first_year, last_year + 1):
        start, end = pd.Timestamp(year, 1, 1), pd.Timestamp(year + 1, 1, 1)
        power = intervals(avg, start, end)
        if power.isna().any().any():
            raise ValueError("A sample on the left boundary is needed for integration.")
        rows.append(power.sum() * step.total_seconds() / 3_600_000)
    result = pd.DataFrame(rows, index=pd.Index(range(first_year, last_year + 1), name="year"))
    result["total"] = result.sum(axis=1)
    return result


def flux_metrics(model, obs, start, end):
    """Score tower fluxes over UTC intervals ending in (start, end].

    `model` contains TEB snapshots and `obs` contains measured interval
    means, both as DataFrames with H_TOWN, LE_TOWN and RN_TOWN in W/m².
    `start` and `end` are UTC grid boundaries (strings or pandas Timestamps).
    Adjacent snapshots are averaged before pairing with available observations.
    Return a DataFrame indexed by flux with pair count, coverage fraction,
    model-minus-observation bias, MAE and RMSE (the last three in W/m²).
    """
    # Observations are half-hour means labelled at interval end; model output is sampled.
    pred = intervals((model[FLUXES] + model[FLUXES].shift(1)) / 2, start, end)
    rows = {}
    for key in FLUXES:
        pairs = pd.concat([pred[key], obs[key].reindex(pred.index)], axis=1, keys=["teb", "obs"]).dropna()
        if len(pairs) < 2 and key in ("H_TOWN", "LE_TOWN"):
            raise ValueError(f"{key}: fewer than two observed pairs in the selected window")
        err = pairs.teb - pairs.obs
        rows[key] = dict(n=len(err), coverage=len(err) / len(pred), bias=err.mean(),
                         mae=err.abs().mean(), rmse=np.sqrt((err ** 2).mean()))
    return pd.DataFrame.from_dict(rows, orient="index")
