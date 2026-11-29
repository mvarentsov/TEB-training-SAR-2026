"""Read course city coordinates and determine the local standard time used by TEB."""

import csv
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def read_city(data, city):
    """Look up a folder ID or unique name in `data/cities.csv`.

    Return a dict with `site_id`, `city`, and floating-point `lat` and `lon`
    in degrees north and east, respectively.
    """
    path = Path(data) / "cities.csv"
    key = city.strip().casefold()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    matches = [row for row in rows if key in (row["site_id"].casefold(), row["city"].casefold())]
    if len(matches) != 1:
        ids = ", ".join(row["site_id"] for row in matches or rows)
        raise ValueError(f"Cannot identify a unique city for {city!r} in {path}. Use a site_id: {ids}.")
    row = matches[0]
    return {
        "site_id": row["site_id"],
        "city": row["city"],
        "lat": float(row["lat"]),
        "lon": float(row["lon"]),
    }


def era5_city_file(data, city):
    """Return the supplied hourly ERA5 NetCDF for the city name or folder ID."""
    record = read_city(data, city)
    return Path(data) / "ERA5" / record["site_id"] / f"{record['city']}_1980-2025.nc"


def site_from_city(data, city, height=10.0):
    """Return the model site dict for a catalogue name or folder ID.

    `height` is the forcing height in metres above the mean roof. The returned
    keys and units match `site_from_coordinates`.
    """
    record = read_city(data, city)
    return site_from_coordinates(record["lat"], record["lon"], height)


def site_from_coordinates(latitude, longitude, height=10.0):
    """Return `lat`, `lon`, `height` and `utc` as a model site dict.

    `latitude` and `longitude` are signed degrees north and east. `height` is
    in metres above the mean roof. `utc` is the IANA zone's standard offset on
    15 January 2026, in whole hours east of UTC, fixed throughout the run.
    """
    from tzfpy import get_tz

    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError("Use latitude within [-90, 90] and longitude within [-180, 180].")
    name = get_tz(longitude, latitude)
    if not name:
        raise ValueError(f"No time zone found at ({latitude}, {longitude}).")
    reference = datetime(2026, 1, 15, 12, tzinfo=ZoneInfo(name))
    seconds = (reference.utcoffset() - reference.dst()).total_seconds()
    if seconds % 3600:
        raise ValueError(f"{name} has standard offset UTC{seconds / 3600:+g} h. TEB requires whole hours.")
    return {"lat": latitude, "lon": longitude, "height": height, "utc": int(seconds // 3600)}
