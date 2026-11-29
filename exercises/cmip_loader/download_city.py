"""Download the course CMIP6 point series for a city through OPeNDAP.

Run this script as a subprocess from Jupyter or Colab when using multiple
workers. The dates are UTC, with an inclusive start and exclusive stop.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

if __package__:
    from . import forcing_CMIP6 as cmip
else:
    import forcing_CMIP6 as cmip

MODEL = 'MPI-ESM1-2-HR'
MEMBER = 'r1i1p1f1'
STEP = pd.Timedelta(hours=3)
MEANS = {'pr', 'rsds', 'rlds'}
TIME_FIELDS = ('year', 'month', 'day', 'hour', 'minute')


@dataclass(frozen=True)
class ArchiveSlice:
    variable: str
    url: str
    first: pd.Timestamp
    last: pd.Timestamp

    @property
    def times(self):
        return pd.date_range(self.first, self.last, freq=STEP)


def _plan_variable(variable, files, start, stop, scenario):
    """Assign each requested timestamp to the first archive that covers it."""
    phase = STEP / 2 if variable in MEANS else pd.Timedelta(0)
    ranges = []
    for entry in files:
        match = cmip._FILE_PERIOD.search(entry['filename'])
        first, last = (pd.Timestamp(datetime.strptime(stamp, '%Y%m%d%H%M'))
                       for stamp in match.groups())
        ranges.append((first, last, entry['url']))
    ranges.sort()

    cursor = start + phase
    end = stop - STEP + phase
    # The SSP series starts at 03:00 for instantaneous fields.
    if (scenario.startswith('ssp') and cursor == pd.Timestamp('2015-01-01')
            and ranges and ranges[0][0] == cursor + STEP):
        cursor += STEP

    plan = []
    for first, last, url in ranges:
        if last < cursor or first > end:
            continue
        if first > cursor:
            raise ValueError(f'{variable}: the archive is missing {cursor} before {first}')
        if ((first - cursor) % STEP or (last - cursor) % STEP):
            raise ValueError(f'{variable}: {url} does not match the 3-hour grid')
        last = min(last, end)
        plan.append(ArchiveSlice(variable, url, cursor, last))
        cursor = last + STEP
        if cursor > end:
            break
    if cursor <= end or not plan:
        raise ValueError(f'{variable}: the archive does not cover the requested period from {cursor}')
    return plan


def _archive_urls(url, node):
    ceda = cmip._thredds_root(cmip.DAP_ROOT, cmip.CEDA_NODE) + '/'
    nci = cmip._thredds_root(cmip.DAP_ROOT, cmip.NCI_NODE) + '/'
    if url.startswith(nci):
        return (url, ceda + url.removeprefix(nci))
    if url.startswith(ceda):
        mirror = nci + url.removeprefix(ceda)
        return (mirror, url) if node == 'nci' else (url, mirror)
    raise ValueError(f'cannot identify a CEDA or NCI archive URL: {url}')


def _recorded_sources(scenario):
    """Recover original archive URLs from the course file's metadata."""
    path = (Path(__file__).resolve().parents[2] / 'data' / 'CMIP' / 'RU-Moscow'
            / f'Moscow_{MODEL}_{scenario}.nc')
    if not path.is_file():
        return {}
    roots = tuple(cmip._thredds_root(cmip.DAP_ROOT, node) + '/'
                  for node in (cmip.CEDA_NODE, cmip.NCI_NODE))
    with xr.open_dataset(path, engine='netcdf4', decode_times=False) as dataset:
        if tuple(dataset.attrs.get(key) for key in ('model', 'experiment', 'ensemble')) != (
                MODEL, scenario, MEMBER):
            raise ValueError(f'Unexpected CMIP6 provenance in {path}')
        sources = {}
        for name in cmip.REQUIRED_VARIABLES:
            prefix = f'{name}_3hr_{MODEL}_{scenario}_{MEMBER}_gn_'
            urls = dataset[name].attrs.get('source', '').split()
            sources[name] = [
                {'url': url, 'filename': url.rsplit('/', 1)[-1]} for url in urls
                if url.startswith(roots) and url.rsplit('/', 1)[-1].startswith(prefix)
                and cmip._FILE_PERIOD.search(url)
            ]
    return sources


def _download_plan(scenario, start, stop, workers):
    discover = partial(cmip.discover_files, model=MODEL, experiment=scenario, ensemble=MEMBER)
    plans, unlisted = {}, {}
    with ThreadPoolExecutor(max_workers=min(workers, 4)) as pool:
        futures = {v: pool.submit(discover, v, node=cmip.CEDA_NODE) for v in cmip.REQUIRED_VARIABLES}
        for variable, future in futures.items():
            try:
                plans[variable] = _plan_variable(variable, future.result(), start, stop, scenario)
            except (LookupError, ValueError, cmip.CatalogUnavailable) as exc:
                unlisted[variable] = exc

    if unlisted:
        # Read this local NetCDF only after the HTTP catalogue threads exit.
        recorded = _recorded_sources(scenario)
        for variable, first_error in unlisted.items():
            if recorded.get(variable):
                try:
                    plans[variable] = _plan_variable(variable, recorded[variable], start, stop, scenario)
                    continue
                except ValueError:
                    pass
            try:
                remote = discover(variable, node=cmip.NCI_NODE)
                plans[variable] = _plan_variable(variable, remote, start, stop, scenario)
            except (LookupError, ValueError, cmip.CatalogUnavailable) as exc:
                raise LookupError(f'{variable}: no complete source list for {scenario} '
                                  f'from CEDA or NCI.\nCEDA: {first_error}\nNCI: {exc}') from exc
    return [item for name in cmip.REQUIRED_VARIABLES for item in plans[name]]


def _write_netcdf(dataset, path):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.nc.part', delete=False) as temporary:
        temp_path = Path(temporary.name)
    try:
        compression = {name: {'zlib': True, 'complevel': 1} for name in dataset.data_vars}
        dataset.to_netcdf(temp_path, engine='netcdf4', encoding=compression)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def _cache_metadata(path, job, key, urls):
    try:
        with xr.open_dataset(path, engine='netcdf4') as dataset:
            data = dataset[job.variable]
            if (dataset.attrs.get('request_key') == key
                    and data.attrs.get('source') in urls
                    and data.get_index('time').equals(job.times)
                    and np.isfinite(data.values).all()):
                return data.attrs['source']
    except (OSError, RuntimeError, ValueError, KeyError):
        pass
    return None


def _download_slice(job, cache, lat, lon, node, chunk_steps):
    started = time.time()
    urls = _archive_urls(job.url, node)
    key = hashlib.sha256(repr((job.url, job.first, job.last, lat, lon)).encode()).hexdigest()[:16]
    path = cache / f'{job.variable}_{job.first:%Y%m%d%H%M}_{job.last:%Y%m%d%H%M}_{key}.nc'
    cached_source = _cache_metadata(path, job, key, urls) if path.exists() else None
    io_stats = {'opens': 0, 'block_reads': 0}
    attempts = []

    if not cached_source:
        errors = []
        for url in urls:
            attempts.append(url)
            steps = chunk_steps
            if url != urls[0] and url.startswith(f'https://{cmip.CEDA_NODE}/'):
                steps = min(steps, cmip.CHUNK_STEPS)
            try:
                part = cmip.read_point(
                    url, job.variable, lat, lon, job.first, job.last, chunk_steps=steps,
                    retries=3, pause=2.0, verbose=False,
                    open_attempts=2, io_stats=io_stats,
                )
                stamps = pd.DatetimeIndex(pd.to_datetime({field: part[field] for field in TIME_FIELDS}))
                if not stamps.equals(job.times) or not np.isfinite(part['value']).all():
                    raise ValueError('remote timestamps or values do not cover the planned slice')
            except Exception as exc:
                errors.append(f'{url}: {exc}')
            else:
                data = xr.DataArray(
                    part['value'], dims=('time',), coords={'time': stamps}, name=job.variable,
                    attrs={field: part[field] for field in ('units', 'source', 'cell_lat', 'cell_lon')},
                )
                _write_netcdf(data.to_dataset().assign_attrs(request_key=key), path)
                break
        else:
            raise RuntimeError('\n'.join(errors))

    finished = time.time()
    return {
        'path': str(path), 'variable': job.variable, 'url': cached_source or url,
        'first': str(job.first), 'last': str(job.last), 'steps': len(job.times),
        'cached': bool(cached_source), 'pid': os.getpid(), 'seconds': finished - started,
        'started': started, 'finished': finished, 'attempted_urls': attempts, **io_stats,
    }


def _collect(worker, plan, workers, verbose):
    """Wait for all independent slices, leaving good checkpoints on failure."""
    completed, failures = [], []

    def record(job, result):
        try:
            item = result()
        except Exception as exc:
            failures.append(f'{job.variable} {job.first}..{job.last}: {exc}')
        else:
            completed.append(item)
            if verbose:
                status = 'cached' if item['cached'] else f'{item["seconds"]:.1f}s'
                print(f'{len(completed)}/{len(plan)} {job.variable} '
                      f'{job.first:%Y-%m-%d}..{job.last:%Y-%m-%d}: {item["steps"]} steps, {status}',
                      flush=True)

    if workers == 1:
        for job in plan:
            record(job, lambda: worker(job))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(plan)),
                                 mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = {pool.submit(worker, job): job for job in plan}
            for future in as_completed(futures):
                record(futures[future], future.result)
    if failures:
        raise RuntimeError('Incomplete download. Rerun to reuse the saved slices.\n'
                           + '\n'.join(failures))
    return sorted(completed, key=lambda item: (item['variable'], item['first']))


def _assemble(completed, city, lat, lon, scenario):
    arrays = []
    for variable in cmip.REQUIRED_VARIABLES:
        parts = []
        for item in completed:
            if item['variable'] == variable:
                with xr.open_dataset(item['path'], engine='netcdf4') as dataset:
                    parts.append(dataset[variable].load())
        consistent = ('units', 'cell_lat', 'cell_lon')
        if any(part.attrs[key] != parts[0].attrs[key] for part in parts for key in consistent):
            raise ValueError(f'{variable}: archive slices use different units or grid cells')
        data = xr.concat(parts, dim='time')
        times = data.get_index('time')
        if not times.equals(pd.date_range(times[0], times[-1], freq=STEP)):
            raise ValueError(f'{variable}: gap, overlap or out-of-order timestamps in downloaded data')
        data.attrs['source'] = ' '.join(part.attrs['source'] for part in parts)
        if variable in MEANS:
            data = data.rename({'time': 'time_mean'})
        arrays.append(data)
    return xr.merge(arrays, join='exact', combine_attrs='drop_conflicts').assign_attrs(
        city=city, model=MODEL, experiment=scenario, ensemble=MEMBER,
        calendar='proleptic_gregorian', requested_lat=lat, requested_lon=lon,
        title=f'{city} CMIP6 point series',
    )


def validate_download_request(city, lat, lon, start, end, scenario, *,
                              last_day_included=False, course=False):
    """Return a city, coordinates, UTC start and exclusive stop, and scenario.

    Dates must be timezone-naive midnights. Set `last_day_included` when `end`
    is the last day to download. `course` requires signed coordinates, one of
    the two course scenarios, and a period within 2015–2100.
    """
    city = city.strip()
    if not city:
        raise ValueError('Enter a city name')
    lat, lon = float(lat), float(lon)
    if not np.isfinite([lat, lon]).all() or not -90 <= lat <= 90:
        raise ValueError('Use a finite longitude and a latitude between -90 and 90')
    scenario = cmip.normalise_scenario(scenario)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if (pd.isna(start) or pd.isna(end) or start.tz is not None or end.tz is not None
            or start != start.normalize() or end != end.normalize()):
        raise ValueError('Use UTC dates without a time of day or timezone suffix')
    if course:
        if not -180 <= lon <= 180:
            raise ValueError('Use a longitude between -180 and 180')
        if scenario not in {'ssp126', 'ssp585'}:
            raise ValueError('Choose ssp126 or ssp585 for the course')
        latest_end = '2100-12-31' if last_day_included else '2101-01-01'
        if start < pd.Timestamp('2015-01-01') or end > pd.Timestamp(latest_end):
            raise ValueError('Choose a period between 2015-01-01 and 2100-12-31')
    stop = end + pd.Timedelta(days=1) if last_day_included else end
    if start >= stop:
        raise ValueError('Choose dates in chronological order with at least one day to download')
    return city, lat, lon, start, stop, scenario


def download_city(city, lat, lon, start, stop, output, scenario='ssp585', *,
                  node='nci', workers=2, chunk_steps=720, verbose=True):
    """Write the course-format NetCDF and return timings for the download.

    `start` is the first UTC day to include and `stop` the first to exclude.
    Archive slices are saved beside the output for restart. When called from an
    interactive notebook with multiple workers, use this module's CLI via
    subprocess so that spawned processes can import the main module.
    """
    city, lat, lon, start, stop, scenario = validate_download_request(
        city, lat, lon, start, stop, scenario,
    )
    if node not in ('nci', 'ceda') or workers < 1 or chunk_steps < 1:
        raise ValueError('Choose an NCI or CEDA node and positive workers and chunk steps')
    output = Path(output).resolve()
    if output.suffix.lower() != '.nc':
        raise ValueError('The output must be a .nc file')
    cache = output.with_suffix('.parts')
    cache.mkdir(parents=True, exist_ok=True)

    begin = time.perf_counter()
    plan = _download_plan(scenario, start, stop, workers)
    planned = time.perf_counter()
    if verbose:
        print(f'{city}: {len(plan)} archive slices, {workers} worker(s), '
              f'{start:%Y-%m-%d} to {stop:%Y-%m-%d} (exclusive)', flush=True)

    worker = partial(_download_slice, cache=cache, lat=lat, lon=lon,
                     node=node, chunk_steps=chunk_steps)
    completed = _collect(worker, plan, workers, verbose)
    downloaded = time.perf_counter()
    dataset = _assemble(completed, city, lat, lon, scenario)
    _write_netcdf(dataset, output)
    return {
        'city': city, 'output': str(output), 'workers': workers, 'chunk_steps': chunk_steps,
        'node': node, 'start': str(start), 'stop_exclusive': str(stop),
        'catalog_and_plan_seconds': planned - begin, 'download_seconds': downloaded - planned,
        'assembly_seconds': time.perf_counter() - downloaded,
        'total_seconds': time.perf_counter() - begin,
        'file_opens': sum(item['opens'] for item in completed),
        'block_reads': sum(item['block_reads'] for item in completed),
        'slices': completed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--city', required=True)
    parser.add_argument('--lat', required=True, type=float)
    parser.add_argument('--lon', required=True, type=float)
    parser.add_argument('--start', required=True, help='first date to include (YYYY-MM-DD, UTC)')
    parser.add_argument('--stop', required=True, help='first date to exclude (YYYY-MM-DD, UTC)')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--scenario', default='ssp585')
    parser.add_argument('--node', choices=('nci', 'ceda'), default='nci',
                        help='preferred data mirror when both are listed')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--chunk-steps', type=int, default=720)
    parser.add_argument('--report', type=Path, help='optional JSON timings and source details')
    args = parser.parse_args()
    report = download_city(args.city, args.lat, args.lon, args.start, args.stop, args.output,
                           scenario=args.scenario, node=args.node, workers=args.workers,
                           chunk_steps=args.chunk_steps)
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'{report["output"]} ({report["total_seconds"]:.1f}s)')


if __name__ == '__main__':
    main()
