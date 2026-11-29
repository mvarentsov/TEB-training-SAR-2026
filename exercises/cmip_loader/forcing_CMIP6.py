#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
forcing_CMIP6.py -- CMIP6 point forcing for the TEB-MSU offline model
=====================================================================

The CMIP6 twin of :mod:`forcing_ERA5`: it downloads **one grid point** of a
CMIP6 model (CEDA or NCI THREDDS, OPeNDAP), converts it into the ASCII forcing
(``Forc_*.txt``) the TEB-MSU offline driver reads, and writes the forcing
namelist.  Everything a run needs is created by one call::

    from exercises.cmip_loader import forcing_CMIP6 as fcm
    out = fcm.prepare_forcing(lat=69.35, lon=88.2,
                              start_date='2015-01-01', end_date='2015-01-31',
                              scenario='ssp585', model='HadGEM3-GC31-MM',
                              base_dir=r'E:\\CMIP_Norilsk')
    # -> out['namelist'] can be passed to the model: -forcing_nml <path>

For an existing point NetCDF, use ``read_point_netcdf()`` and
``point_forcing()``. This accepts three-hourly data and prepared daily means.

Directory layout (identical in spirit to ``forcing_ERA5`` -- one folder per
forcing case, so several scenarios/models of one site never overwrite each
other)::

    <base_dir>/forcing_CMIP6/
    └── <model>_<scenario>/                       e.g. HadGEM3-GC31-MM_ssp585
        ├── forcing_nc/                           raw point time series (NetCDF)
        │   ├── tas_2015-01-01_2015-12-31.nc
        │   ├── rsds_2015-01-01_2015-12-31.nc
        │   └── ...
        ├── forcing_txt/                          what the model reads
        │   ├── Forc_TA.txt  Forc_QA.txt  ...  Forc_SNOW.txt
        ├── <model>_<scenario>_forcing_<start>_<end>.csv
        ├── <model>_<scenario>_forcing_<start>_<end>.png
        ├── namelist_forcing.nml                  <- `-forcing_nml` of a run
        └── run_info.json                         provenance of the case

``case_paths()`` returns exactly these paths, so the sandbox notebook never
has to spell them out by hand (this is the part that must stay in sync).

Units of the produced forcing (what the model expects, see
``docs/TEB_MSU_variables_description.md``)::

    Forc_TA        K          Forc_PS        Pa
    Forc_QA        kg/kg      Forc_WIND      m/s      Forc_DIR    deg
    Forc_DIR_SW    W/m2       Forc_SCA_SW    W/m2     Forc_LW     W/m2
    Forc_RAIN      kg/m2/s    Forc_SNOW      kg/m2/s  RH2m        %

``Forc_RAIN``/``Forc_SNOW`` are rates (kg m-2 s-1 == mm/s). The offline
driver holds them over the interval starting at each node and multiplies
the rates by its internal step ``dt``.

Which model?
------------
``list_models()`` asks the ESGF catalogue which models actually publish the
3-hourly variables a TEB forcing needs, together with their scenarios and
ensemble members -- availability changes over time, so it is discovered and
never hard-coded::

    fcm.list_models(scenario='ssp585')                  # -> DataFrame
    fcm.check_availability('EC-Earth3', 'ssp585')       # per-variable report

``SUGGESTED_MODELS`` only carries the models known to provide the *full* set
(``rsdsdiff`` and ``prsn`` included, so no physical fallback is needed).

Downloading long periods in pieces
----------------------------------
The period is split into chunk files (``chunk_by='year'`` by default) and every
file is read over OPeNDAP in blocks of ``chunk_steps`` time steps, with
retries; a half-read block is resumed, an already written chunk file is
skipped.  A request for a few days therefore reads only those days, and an
interrupted multi-year request can simply be started again.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlencode, urlsplit

import numpy as np
import pandas as pd
import xarray as xr

__all__ = [
    'prepare_forcing', 'download', 'cmip2df', 'case_paths', 'case_tag',
    'list_models', 'show_model', 'discover_scenarios', 'check_availability',
    'discover_files', 'verify_chunks', 'to_standard_calendar', 'build_forcing',
    'estimate_diffuse', 'read_point_netcdf', 'point_forcing', 'SUGGESTED_MODELS', 'REQUIRED_VARIABLES',
]


# =============================================================================
# 1. Catalogue constants
# =============================================================================

#: Public CMIP6 collections served through THREDDS/OPeNDAP.
CEDA_NODE = 'dap.ceda.ac.uk'
NCI_NODE = 'esgf.nci.org.au'
NODE = CEDA_NODE
_OLD_CEDA_NODE = 'esgf.ceda.ac.uk'
_ESGF_COLLECTION = 'esg_cmip6/CMIP6'
_THREDDS_COLLECTIONS = {
    CEDA_NODE: 'badc/cmip6/data/CMIP6',
    NCI_NODE: 'esgcet/replica/CMIP6',
}
CATALOG_ROOT = 'https://{node}/thredds/catalog/{collection}'
DAP_ROOT = 'https://{node}/thredds/dodsC/{collection}'

#: CMIP6 activity (the directory above the institution) of every experiment.
EXPERIMENT_GROUP = {
    'historical': 'CMIP',
    'ssp126': 'ScenarioMIP',
    'ssp245': 'ScenarioMIP',
    'ssp370': 'ScenarioMIP',
    'ssp585': 'ScenarioMIP',
}

#: Accepted spellings of the scenarios (``126`` -> ``ssp126``).
SCENARIO_ALIASES = {
    '126': 'ssp126', '245': 'ssp245', '370': 'ssp370', '585': 'ssp585',
    'ssp1-2.6': 'ssp126', 'ssp2-4.5': 'ssp245', 'ssp3-7.0': 'ssp370',
    'ssp5-8.5': 'ssp585', 'hist': 'historical', 'historical': 'historical',
}

#: CMIP6 table of every variable used for the forcing.
VARIABLE_TABLE = {
    'tas': '3hr', 'huss': '3hr', 'ps': '3hr', 'uas': '3hr', 'vas': '3hr',
    'rsds': '3hr', 'rsdsdiff': '3hr', 'rlds': '3hr', 'pr': '3hr', 'prsn': '3hr',
}

#: Variables without which a forcing cannot be built.
REQUIRED_VARIABLES = ['tas', 'huss', 'ps', 'uas', 'vas', 'rsds', 'rlds', 'pr']
#: Variables that improve the forcing; when absent a fallback is used.
OPTIONAL_VARIABLES = ['rsdsdiff', 'prsn']

#: Models known to publish the **complete** 3-hourly set, i.e. all of
#: ``REQUIRED_VARIABLES`` plus ``rsdsdiff`` and ``prsn``, so that no fallback is
#: needed.  Checked against the CEDA catalogue, but the list is only a hint:
#: ``check_availability()`` confirms it at run time, and ``list_models()``
#: answers the same question for every model of a scenario.  Most other models
#: miss at least one variable of the 3-hourly table (e.g. ``rlds`` or ``huss``),
#: which is exactly why the availability is discovered and not hard-coded.
SUGGESTED_MODELS = {
    'HadGEM3-GC31-MM': {
        'institution': 'MOHC',
        'ensembles': ('r1i1p1f3',),
        'scenarios': ('ssp126', 'ssp585', 'historical'),
        'notes': '360-day calendar; rsdsdiff and prsn available; '
                 'uas/vas on a staggered grid (wind is averaged over two cells)',
    },
    'HadGEM3-GC31-LL': {
        'institution': 'MOHC',
        'ensembles': ('r1i1p1f3',),
        'scenarios': ('ssp126', 'ssp585', 'historical'),
        'notes': 'low-resolution sibling of HadGEM3-GC31-MM, same 3-hourly set',
    },
}

#: Default model and scenario of :func:`prepare_forcing`.
DEF_MODEL = 'HadGEM3-GC31-MM'
DEF_SCENARIO = 'ssp585'

#: Time steps of one OPeNDAP request (240 * 3h = 30 days).  CEDA breaks the
#: connection of a request that runs longer than ~50 s, so long series are read
#: block by block; a written block is not re-read after an interruption.
CHUNK_STEPS = 240
CHUNK_RETRIES = 6
CHUNK_PAUSE = 5.0

#: Requests to the catalogue: the pages are small, so a slow answer means a
#: problem, not a big transfer.  Few retries with a short timeout keep a full
#: ``list_models()`` scan from taking hours when the node throttles the client.
HTTP_TIMEOUT = 30
HTTP_RETRIES = 2
HTTP_PAUSE = 1.5

USER_AGENT = 'TEB-MSU-forcing-CMIP6/1.0 (python-urllib)'

#: Opening a remote file is retried: a loaded THREDDS node answers 502/503 with an
#: HTML page, which netCDF4 reports as "syntax error, unexpected WORD_WORD".
OPEN_ATTEMPTS = 5
OPEN_PAUSE = 8.0

#: ESGF search index used when a node does not list its catalogue directories.
#: It returns ready file URLs for any node, so a partially browsable node works.
INDEX_URL = 'https://esgf.nci.org.au/esg-search/search'

#: Models whose uas/vas sit on a C-grid shifted by half a cell.  For those the
#: wind is averaged over the two nodes around the point (as in data preparation
#: of the MOHC model); all other fields use the nearest cell for every model.
STAGGERED_WIND_MODELS = ('HadGEM3-GC31', 'UKESM1')

_HTTP_CACHE: dict = {}
_CATALOG_CACHE: dict = {}


# =============================================================================
# 2. ESGF catalogue: what is available
# =============================================================================

class CatalogMissing(RuntimeError):
    """The catalogue directory really does not exist (HTTP 404)."""


class CatalogUnavailable(RuntimeError):
    """The node did not answer (5xx/502/503/timeout) -- retry later, nothing is absent."""


def _http_get(url, timeout=None, retries=None, pause=None):
    """GET a catalogue page as text, with retries.

    Two failures are told apart, because they mean opposite things:

    * ``404`` -> :class:`CatalogMissing`: the directory is not there (the model
      has no such variable/table).  This may be cached as "empty".
    * ``5xx`` / timeout / proxy error -> :class:`CatalogUnavailable`: the node is
      overloaded or down.  **Must not** be cached as "empty", otherwise a single
      hiccup turns into "this variable does not exist" for the whole session --
      exactly the failure that made `huss, ps, uas, ...` fail with "no grid"
      while `tas` had already been downloaded.
    """
    timeout = HTTP_TIMEOUT if timeout is None else timeout
    retries = HTTP_RETRIES if retries is None else retries
    pause = HTTP_PAUSE if pause is None else pause

    if url in _HTTP_CACHE:
        return _HTTP_CACHE[url]
    last = None
    delay = pause
    for attempt in range(1, max(1, retries) + 1):
        try:
            request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                text = response.read().decode('utf-8', 'replace')
            _HTTP_CACHE[url] = text
            return text
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code == 404:
                raise CatalogMissing(f'404 for {url}') from exc
            if 400 <= exc.code < 500 and exc.code not in (408, 429):
                raise CatalogUnavailable(f'HTTP {exc.code} for {url}') from exc
            if attempt == retries:
                break
            time.sleep(delay)
            delay = min(delay * 2, 60)
        except Exception as exc:                     # noqa: BLE001
            last = exc
            if attempt == retries:
                break
            time.sleep(delay)
            delay = min(delay * 2, 60)
    raise CatalogUnavailable(f'{url} did not answer: {last}') from last


_RE_REF = re.compile(r'<catalogRef\b[^>]*?xlink:href="([^"]+)"[^>]*?xlink:title="([^"]+)"')
_RE_DATASET = re.compile(r'<dataset\s+name="([^"]+)"')


def _catalog_children(url):
    """Names of the sub-directories of a THREDDS catalogue.

    ``[]`` only when the directory really is absent (404, cached); a network
    failure raises :class:`CatalogUnavailable` and is **not** cached.
    """
    if url in _CATALOG_CACHE:
        return list(_CATALOG_CACHE[url])
    try:
        text = _http_get(url)
    except CatalogMissing:
        _CATALOG_CACHE[url] = []
        return []
    titles = [title for _, title in _RE_REF.findall(text)]
    _CATALOG_CACHE[url] = titles
    return list(titles)


def _catalog_datasets(url):
    """File (or dataset) names listed by a THREDDS catalogue."""
    return _RE_DATASET.findall(_http_get(url))


def normalise_scenario(scenario):
    """``585`` / ``'585'`` / ``'ssp5-8.5'`` -> ``'ssp585'``."""
    key = str(scenario).strip().lower().replace(' ', '').replace('_', '')
    key = SCENARIO_ALIASES.get(key, key)
    if key not in EXPERIMENT_GROUP:
        raise ValueError(f'unknown scenario {scenario!r}: use one of '
                         + ', '.join(sorted(EXPERIMENT_GROUP)))
    return key


def _group_of(experiment):
    if experiment not in EXPERIMENT_GROUP:
        raise ValueError(f'unknown experiment {experiment!r}')
    return EXPERIMENT_GROUP[experiment]


def _path_prefix(experiment):
    """Catalog/DAP path up to (and excluding) the institution."""
    return f'{_group_of(experiment)}'


#: Which institution directory holds a model.  Used as a hint: some nodes (NCI)
#: publish only leaf catalogues, so the institution/model levels cannot be
#: browsed at all and the hint is the only way to build a path.
INSTITUTIONS = {
    'MPI-ESM1-2-HR': 'DKRZ',
    'MPI-ESM1-2-LR': 'DKRZ',
    'HadGEM3-GC31-MM': 'MOHC',
    'HadGEM3-GC31-LL': 'MOHC',
    'UKESM1-0-LL': 'MOHC',
    'EC-Earth3': 'EC-Earth-Consortium',
    'CNRM-CM6-1': 'CNRM-CERFACS',
    'MRI-ESM2-0': 'MRI',
    'MIROC6': 'MIROC',
}


def _thredds_root(template, node):
    if node == _OLD_CEDA_NODE:
        node = CEDA_NODE
    return template.format(node=node, collection=_THREDDS_COLLECTIONS.get(node, _ESGF_COLLECTION))


def resolve_institution(model, experiment, node=NODE):
    """Institution (first directory level) that holds ``model``.

    The known models are answered from :data:`INSTITUTIONS` /
    ``SUGGESTED_MODELS`` **without touching the catalogue**: on a node that
    publishes only leaf catalogues the institution level answers 404, and
    browsing it would wrongly report "model is not on the node".  For an
    unknown model the institution catalogues are scanned.
    """
    hint = (SUGGESTED_MODELS.get(model, {}).get('institution')
            or INSTITUTIONS.get(model))
    if hint:
        return hint

    group = _group_of(experiment)
    root = f'{_thredds_root(CATALOG_ROOT, node)}/{group}'
    candidates = _catalog_children(root + '/catalog.xml')
    for institution in candidates:
        models = _catalog_children(f'{root}/{institution}/catalog.xml')
        if model in models:
            return institution
    raise LookupError(
        f'model {model!r} is not on {_catalog_host(node)} for {experiment!r}. '
        f'Institutions scanned: {", ".join(candidates) or "none"}. '
        f'Add it to forcing_CMIP6.INSTITUTIONS or use list_models({experiment!r}).')


def _catalog_host(node=NODE):
    """Host that is actually queried (the message must not name another node)."""
    return urlsplit(_thredds_root(CATALOG_ROOT, node)).hostname or node


def discover_ensembles(model, experiment, node=NODE):
    """Ensemble members (``r1i1p1f1`` ...) of ``model`` in ``experiment``."""
    institution = resolve_institution(model, experiment, node)
    url = (f'{_thredds_root(CATALOG_ROOT, node)}/{_group_of(experiment)}/'
           f'{institution}/{model}/{experiment}/catalog.xml')
    members = [m for m in _catalog_children(url) if re.match(r'^r\d+i\d+p\d+f\d+$', m)]
    if not members:
        raise LookupError(f'no ensemble members for {model} {experiment} ({url})')
    return sorted(members)


def discover_tables(model, experiment, ensemble, node=NODE):
    """CMIP6 tables (``3hr``, ``6hrPlev`` ...) available for the member."""
    institution = resolve_institution(model, experiment, node)
    url = (f'{_thredds_root(CATALOG_ROOT, node)}/{_group_of(experiment)}/'
           f'{institution}/{model}/{experiment}/{ensemble}/catalog.xml')
    return _catalog_children(url)


def discover_variables(model, experiment, ensemble, table='3hr', node=NODE):
    """Variables of one table that the member publishes."""
    institution = resolve_institution(model, experiment, node)
    url = (f'{_thredds_root(CATALOG_ROOT, node)}/{_group_of(experiment)}/'
           f'{institution}/{model}/{experiment}/{ensemble}/{table}/catalog.xml')
    return _catalog_children(url)


def _grid_of(model, experiment, ensemble, table, variable, node=NODE):
    """Grid label (``gn`` = native) of a variable.

    Nodes such as NCI publish only the **leaf** DatasetScan: the level
    ``.../3hr/<variable>/catalog.xml`` answers 404 while
    ``.../3hr/<variable>/gn/catalog.xml`` works.  So a missing listing is not an
    error here -- the native grid ``gn`` is assumed and the next request
    (``.../<variable>/gn/catalog.xml``) decides whether that is right.
    """
    institution = resolve_institution(model, experiment, node)
    url = (f'{_thredds_root(CATALOG_ROOT, node)}/{_group_of(experiment)}/'
           f'{institution}/{model}/{experiment}/{ensemble}/{table}/{variable}/catalog.xml')
    grids = _catalog_children(url)
    if not grids:
        return 'gn'
    return 'gn' if 'gn' in grids else grids[0]


def _versions_of(model, experiment, ensemble, table, variable, grid, node=NODE):
    institution = resolve_institution(model, experiment, node)
    url = (f'{_thredds_root(CATALOG_ROOT, node)}/{_group_of(experiment)}/'
           f'{institution}/{model}/{experiment}/{ensemble}/{table}/{variable}/{grid}/catalog.xml')
    versions = [v for v in _catalog_children(url) if re.match(r'^v\d{8}$', v)]
    if not versions:
        raise LookupError(f'{model}/{experiment}/{ensemble}/{variable}: no version directory')
    return sorted(versions)


def check_availability(model, scenario=DEF_SCENARIO, ensemble='auto',
                       variables=None, node=NODE, verbose=True):
    """Which of the forcing variables does ``model`` publish for ``scenario``?

    Returns a dict with the resolved ``institution``, ``ensemble`` and the
    sorted ``available``/``missing`` variables, and prints a short report.
    ``ensemble='auto'`` picks the member that provides the largest number of
    the requested variables (the first member wins a tie).
    """
    experiment = normalise_scenario(scenario)
    variables = list(variables or (REQUIRED_VARIABLES + OPTIONAL_VARIABLES))
    institution = resolve_institution(model, experiment, node)
    tables = sorted({VARIABLE_TABLE[v] for v in variables})

    def published(member):
        """Variables of ``member`` in the tables of the requested variables."""
        found = set()
        for table in tables:
            found |= set(discover_variables(model, experiment, member, table, node))
        return [v for v in variables if v in found]

    if ensemble in (None, 'auto'):
        best = (None, -1, [])
        for member in discover_ensembles(model, experiment, node):
            got = published(member)
            if len(got) > best[1]:
                best = (member, len(got), got)
        ensemble, _, available = best
        if ensemble is None:
            raise LookupError(f'no ensemble member of {model} {experiment}')
    else:
        available = published(ensemble)

    missing = [v for v in variables if v not in available]
    report = {
        'model': model,
        'scenario': experiment,
        'institution': institution,
        'ensemble': ensemble,
        'available': sorted(available),
        'missing': sorted(missing),
        'missing_required': sorted(v for v in missing if v in REQUIRED_VARIABLES),
        'node': _catalog_host(node),
    }
    if verbose:
        print(f'CMIP6 / {model} / {experiment} / {ensemble} ({institution} on {report["node"]})')
        print(f'  available: {", ".join(report["available"]) or "-"}')
        print(f'  missing  : {", ".join(report["missing"]) or "-"}')
        if report['missing_required']:
            print('  ⚠️  no forcing can be built without: '
                  + ', '.join(report['missing_required']))
        elif report['missing']:
            print('  ℹ️  optional variables are missing -> fallback in use: '
                  + ', '.join(report['missing']))
    return report


def discover_scenarios(model, node=NODE):
    """Experiments the model publishes: ``{activity: {institution, experiments}}``.

    CMIP6 keeps ``historical`` in the ``CMIP`` activity and the scenarios in
    ``ScenarioMIP``, so both are scanned; the result says which of them the model
    actually has on the node.
    """
    found = {}
    for activity in ('CMIP', 'ScenarioMIP'):
        root = f'{_thredds_root(CATALOG_ROOT, node)}/{activity}'
        for institution in _catalog_children(root + '/catalog.xml'):
            try:
                models = _catalog_children(f'{root}/{institution}/catalog.xml')
            except Exception:                        # noqa: BLE001
                continue
            if model not in models:
                continue
            experiments = [e for e in _catalog_children(f'{root}/{institution}/{model}/catalog.xml')
                           if e in EXPERIMENT_GROUP]
            found[activity] = {'institution': institution, 'experiments': experiments}
            break
    if not found:
        raise LookupError(f'model {model!r} is not on {node}')
    return found


def show_model(model, node=NODE, verbose=True):
    """Everything available for one model: scenarios, members, variables.

    Answers "which models are there and which scenarios do they have" for a
    single model; use ``list_models()`` for all models of one scenario.
    """
    scenarios = discover_scenarios(model, node)
    rows = []
    for activity, info in scenarios.items():
        for experiment in info['experiments']:
            try:
                members = discover_ensembles(model, experiment, node)
            except Exception:                        # noqa: BLE001
                continue
            for member in members:
                variables = discover_variables(model, experiment, member,
                                               VARIABLE_TABLE['tas'], node)
                rows.append({
                    'model': model,
                    'activity': activity,
                    'scenario': experiment,
                    'ensemble': member,
                    'n_3hr_variables': len(variables),
                    'forcing_set': bool(set(REQUIRED_VARIABLES) <= set(variables)),
                })
    frame = pd.DataFrame(rows)
    if verbose:
        print(f'{model} on {node}')
        for activity, info in scenarios.items():
            print(f'  {activity:12s} {info["institution"]:16s} '
                  f'{", ".join(info["experiments"]) or "-"}')
        if not frame.empty:
            print(frame.to_string(index=False))
    return {'scenarios': scenarios, 'table': frame}


def list_models(scenario=DEF_SCENARIO, variables=None, node=NODE, institutions=None,
                max_models=None, verbose=True):
    """DataFrame of the models that publish the 3-hourly forcing variables.

    **This is the expensive call of the module**: it walks the whole catalogue of
    the node (dozens of institutions, every model, every ensemble member), which
    is several hundred small HTTP requests.  On a local machine the first call
    takes a couple of minutes and is cached for the session; in Colab it can
    exhaust the session (a kernel that looks frozen and then dies), so

    * pass ``institutions=['MOHC']`` (or a few) to look at a subset,
    * or use ``check_availability(model, scenario)`` / ``show_model(model)`` for
      one model -- these take 1-2 s and answer the same question for the model
      you are going to use,
    * ``max_models`` stops the scan after that many models.

    ``variables`` defaults to the required set; pass e.g.
    ``REQUIRED_VARIABLES + OPTIONAL_VARIABLES`` to keep only the models that
    need no fallback at all.
    """
    experiment = normalise_scenario(scenario)
    variables = list(variables or REQUIRED_VARIABLES)
    group = _group_of(experiment)
    root = f'{_thredds_root(CATALOG_ROOT, node)}/{group}'

    institutions = institutions or _catalog_children(root + '/catalog.xml')
    rows = []
    for index, institution in enumerate(institutions, 1):
        try:
            models = _catalog_children(f'{root}/{institution}/catalog.xml')
        except Exception:                            # noqa: BLE001
            continue
        if verbose:
            print(f'  [{index}/{len(institutions)}] {institution}: '
                  f'{len(models)} model(s)', flush=True)
        for model in models:
            try:
                report = check_availability(model, experiment, 'auto',
                                            variables, node, verbose=False)
            except Exception:                        # noqa: BLE001
                continue
            rows.append({
                'model': model,
                'institution': institution,
                'ensemble': report['ensemble'],
                'complete': not report['missing'],
                'n_variables': len(report['available']),
                'missing': ', '.join(report['missing']),
                'scenario': experiment,
            })
            if max_models is not None and len(rows) >= max_models:
                break
        if max_models is not None and len(rows) >= max_models:
            break
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = (frame.sort_values(['complete', 'n_variables', 'model'],
                                   ascending=[False, False, True])
                 .reset_index(drop=True))
    if verbose:
        if frame.empty:
            print(f'no model on {node} publishes {variables} for {experiment}')
        else:
            print(frame.to_string(index=False))
            print(f'\n{len(frame)} model(s), scenario {experiment}, node {node}')
    return frame


# =============================================================================
# 3. Files of one variable
# =============================================================================

_FILE_PERIOD = re.compile(r'_(\d{12})-(\d{12})\.nc$')


def _files_from_index(variable, model, experiment, ensemble, node=NODE):
    """File list from the ESGF search index instead of the THREDDS catalogue.

    Some nodes (NCI) publish only *some* leaf catalogues: ``.../3hr/tas/gn/``
    answers 200 while ``.../3hr/ps/gn/`` answers 404, although both variables are
    served.  The ESGF index knows every file on every node, so it is the reliable
    source: it returns the exact OPeNDAP URL, from which the version and the years
    are read the same way as from a catalogue listing.
    """
    params = {
        'project': 'CMIP6',
        'source_id': model,
        'experiment_id': experiment,
        'member_id': ensemble,
        'table_id': VARIABLE_TABLE[variable],
        'variable_id': variable,
        'type': 'File',
        'latest': 'true',
        'limit': '1000',
        'fields': 'id,url',
        'format': 'application/solr+json',
    }
    dap_root = _thredds_root(DAP_ROOT, node)
    host = urlsplit(dap_root).hostname
    old_path = f'/thredds/dodsC/{_ESGF_COLLECTION}/'
    text = _http_get(INDEX_URL + '?' + urlencode(params))
    documents = json.loads(text).get('response', {}).get('docs', [])

    files = {}
    for document in documents:
        for entry in document.get('url', []):
            url = entry.split('|', 1)[0].strip().removesuffix('.html')
            parsed = urlsplit(url)
            if (host == CEDA_NODE and parsed.hostname == _OLD_CEDA_NODE
                    and parsed.path.startswith(old_path)):
                url = f'{dap_root}/{parsed.path.removeprefix(old_path)}'
                parsed = urlsplit(url)
            if parsed.hostname != host or '/dodsC/' not in parsed.path:
                continue
            name = parsed.path.rsplit('/', 1)[-1]
            match = _FILE_PERIOD.search(name)
            if not match:
                continue
            version = re.search(r'/(v\d{8})/', url)
            files[name] = {
                'year0': int(match.group(1)[:4]),
                'year1': int(match.group(2)[:4]),
                'filename': name,
                'version': version.group(1) if version else '?',
                'url': url,
            }
    ordered = sorted(files.values(), key=lambda item: (item['year0'], item['year1']))
    return ordered


def discover_files(variable, model, experiment, ensemble, node=NODE):
    """Files of one variable: ``[{year0, year1, filename, url, version}, ...]``.

    The catalogue is asked first (newest version directory, file names parsed for
    the years they cover).  When the node does not list that directory, the ESGF
    index is used instead -- it answers with ready file URLs, so a node that only
    publishes some leaf catalogues still works.
    """
    table = VARIABLE_TABLE[variable]
    try:
        institution = resolve_institution(model, experiment, node)
        grid = _grid_of(model, experiment, ensemble, table, variable, node)
        version = _versions_of(model, experiment, ensemble, table, variable, grid, node)[-1]
        catalog = (f'{_thredds_root(CATALOG_ROOT, node)}/{_group_of(experiment)}/'
                   f'{institution}/{model}/{experiment}/{ensemble}/{table}/{variable}/'
                   f'{grid}/{version}/catalog.xml')
        files = []
        for name in _catalog_datasets(catalog):
            match = _FILE_PERIOD.search(name)
            if not match:
                continue
            files.append({
                'year0': int(match.group(1)[:4]),
                'year1': int(match.group(2)[:4]),
                'filename': name,
                'version': version,
                'url': (f'{_thredds_root(DAP_ROOT, node)}/{_group_of(experiment)}/'
                        f'{institution}/{model}/{experiment}/{ensemble}/{table}/'
                        f'{variable}/{grid}/{version}/{name}'),
            })
        files.sort(key=lambda item: (item['year0'], item['year1']))
        if files:
            return files
    except (CatalogMissing, CatalogUnavailable, LookupError):
        pass

    files = _files_from_index(variable, model, experiment, ensemble, node)
    if not files:
        raise LookupError(f'{model} {experiment} {ensemble}: no files for {variable} '
                          f'(neither the catalogue nor {INDEX_URL} listed any)')
    return files


def _select_files(files, start, end, end_exclusive=False):
    """Files whose time range intersects the requested period in the native calendar."""
    first, last = _stamp_key(start), _stamp_key(end)
    selected = []
    for source in files:
        low, high = map(int, _FILE_PERIOD.search(source['filename']).groups())
        if high >= first and (low < last or (low == last and not end_exclusive)):
            selected.append(source)
    return selected


# =============================================================================
# 4. Calendar: CMIP6 360-day / no-leap -> the real calendar of the model
# =============================================================================

def _month_lengths(year, calendar):
    if calendar == '360_day':
        return [30] * 12
    if calendar in ('noleap', '365_day'):
        return [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    if calendar in ('all_leap', '366_day'):
        return [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    raise ValueError(f'unsupported calendar {calendar!r}')


def _is_leap(year):
    year = np.asarray(year)
    return ((year % 4 == 0) & (year % 100 != 0)) | (year % 400 == 0)


def _calendar_dates(year0, month0, day0, offsets_days, calendar):
    """(y, m, d) of ``offsets_days`` days after ``year0-month0-day0``.

    The arithmetic follows the month lengths of ``calendar`` (360-day or
    no-leap), so a date like ``2100-02-30`` never has to be parsed by pandas.
    """
    month_lengths0 = _month_lengths(year0, calendar)
    first_day = sum(month_lengths0[:month0 - 1]) + (day0 - 1)

    absolute = np.asarray(offsets_days, dtype='int64') + first_day
    if absolute.min() < 0:
        raise ValueError('negative time offset when decoding the calendar')

    cumulative = [0]
    year = year0
    while cumulative[-1] <= int(absolute.max()):
        cumulative.append(cumulative[-1] + sum(_month_lengths(year, calendar)))
        year += 1
    cumulative = np.asarray(cumulative, dtype='int64')

    year_index = np.searchsorted(cumulative, absolute, side='right') - 1
    years = year0 + year_index
    day_of_year = absolute - cumulative[year_index]

    months = np.empty(len(absolute), dtype='int64')
    days = np.empty(len(absolute), dtype='int64')
    for k in range(len(absolute)):
        lengths = _month_lengths(int(years[k]), calendar)
        remaining = int(day_of_year[k])
        month = 1
        while remaining >= lengths[month - 1]:
            remaining -= lengths[month - 1]
            month += 1
        months[k] = month
        days[k] = remaining + 1
    return years, months, days


_RE_TIME_UNITS = re.compile(
    r'^\s*(\w+)\s+since\s+(\d{4})-(\d{1,2})-(\d{1,2})'
    r'(?:[ T](\d{1,2}):(\d{2})(?::(\d{2}))?)?')

_TIME_SCALE = {'seconds': 1.0, 'second': 1.0, 'secs': 1.0,
               'minutes': 60.0, 'minute': 60.0,
               'hours': 3600.0, 'hour': 3600.0,
               'days': 86400.0, 'day': 86400.0}


def decode_time(values, units, calendar):
    """Time axis of a CMIP6 file -> ``(year, month, day, hour, minute)`` arrays.

    Works without ``cftime``: the offsets of the ``units`` attribute are added
    to the reference date with the arithmetic of the file's ``calendar``, so
    the result is a tuple of plain integers (``2100-02-30 03:00`` included).
    """
    values = np.asarray(values)
    calendar = str(calendar or 'standard').strip().lower().replace('-', '_')

    if np.issubdtype(values.dtype, np.datetime64):
        stamp = pd.DatetimeIndex(values)
        return (stamp.year.values, stamp.month.values, stamp.day.values,
                stamp.hour.values, stamp.minute.values)

    match = _RE_TIME_UNITS.match(str(units))
    if not match:
        raise ValueError(f'cannot decode the time units {units!r}')
    unit = match.group(1).lower()
    if unit not in _TIME_SCALE:
        raise ValueError(f'unsupported time unit {unit!r} (of {units!r})')
    year0, month0, day0 = int(match.group(2)), int(match.group(3)), int(match.group(4))
    hour0 = int(match.group(5) or 0)
    minute0 = int(match.group(6) or 0)
    second0 = int(match.group(7) or 0)

    total_seconds = values.astype('float64') * _TIME_SCALE[unit]

    if calendar in ('360_day', 'noleap', '365_day', 'all_leap', '366_day'):
        day_index = np.floor(total_seconds / 86400.0).astype('int64')
        remainder = total_seconds - day_index * 86400.0 + (hour0 * 3600 + minute0 * 60 + second0)
        extra = np.floor(remainder / 86400.0).astype('int64')
        day_index = day_index + extra
        remainder = remainder - extra * 86400.0
        hours = (remainder // 3600).astype('int64')
        minutes = ((remainder - hours * 3600) // 60).astype('int64')
        years, months, days = _calendar_dates(year0, month0, day0, day_index, calendar)
        return years, months, days, hours, minutes

    if calendar in ('julian',):
        calendar = 'gregorian'
    base = pd.Timestamp(year=year0, month=month0, day=day0,
                        hour=hour0, minute=minute0, second=second0)
    stamp = base + pd.to_timedelta(total_seconds, unit='s')
    return (stamp.year.values, stamp.month.values, stamp.day.values,
            stamp.hour.values, stamp.minute.values)


def _add_last_day_of_31_day_months(frame):
    """Fill day 31 of the 31-day months of a 360-day series by interpolation.

    A 360-day calendar has 30 days in every month, so day 31 of January, March,
    May, July, August, October and December is missing.  The value is taken as
    the mean of day 30 of that month and day 1 of the next month (the same
    convention as in the CMIP6 preparation script it replaces); at the end of
    the series, where the next month is not there, day 30 is copied.
    """
    months_31 = (1, 3, 5, 7, 8, 10, 12)
    day30 = frame[(frame['month'].isin(months_31)) & (frame['day'] == 30)]
    if day30.empty:
        return frame

    day1 = frame[frame['day'] == 1].copy()
    day1['previous_year'] = np.where(day1['month'] == 1, day1['year'] - 1, day1['year'])
    day1['previous_month'] = np.where(day1['month'] == 1, 12, day1['month'] - 1)

    left = day30[['year', 'month', 'hour', 'minute', 'value']].rename(columns={'value': 'v30'})
    right = day1[['previous_year', 'previous_month', 'hour', 'minute', 'value']].rename(
        columns={'value': 'v1'})
    merged = left.merge(right,
                        left_on=['year', 'month', 'hour', 'minute'],
                        right_on=['previous_year', 'previous_month', 'hour', 'minute'],
                        how='left')
    merged['value'] = (0.5 * (merged['v30'] + merged['v1'])).fillna(merged['v30'])
    merged['day'] = 31
    extra = merged[['year', 'month', 'day', 'hour', 'minute', 'value']]
    return pd.concat([frame, extra], ignore_index=True)


def to_standard_calendar(frame, calendar='standard'):
    """Point time series of a CMIP6 file -> ``Series`` on the real calendar.

    ``frame`` needs the columns ``year, month, day, hour, minute, value``.  The
    days that do not exist in the real calendar are dropped (30 February, and
    29 February of a non-leap year) and the days the real calendar has and the
    CMIP6 one does not are interpolated (31 January ...), so the result is a
    real-time series with gaps only where the two calendars disagree on month
    lengths.  The gaps are closed when the series is put on the forcing grid.
    """
    calendar = str(calendar or 'standard').strip().lower().replace('-', '_')
    data = frame.copy()

    if calendar == '360_day':
        leap = _is_leap(data['year'].to_numpy())
        drop = ((data['month'] == 2) & (data['day'] == 30))
        drop |= ((data['month'] == 2) & (data['day'] == 29) & ~leap)
        data = data[~drop]
        data = _add_last_day_of_31_day_months(data)
    elif calendar in ('all_leap', '366_day'):
        leap = _is_leap(data['year'].to_numpy())
        data = data[~((data['month'] == 2) & (data['day'] == 29) & ~leap)]

    stamp = pd.to_datetime({
        'year': data['year'].astype('int64'),
        'month': data['month'].astype('int64'),
        'day': data['day'].astype('int64'),
        'hour': data['hour'].astype('int64'),
        'minute': data['minute'].astype('int64'),
    })
    series = pd.Series(data['value'].to_numpy(dtype='float64'),
                       index=pd.DatetimeIndex(stamp), name='value')
    series = series[~series.index.isna()]
    series = series[~series.index.duplicated(keep='first')]
    return series.sort_index()


# =============================================================================
# 5. OPeNDAP reading of one point
# =============================================================================

def open_remote(url, decode_times=False, engine=None, attempts=None, pause=None):
    """Open a remote CMIP6 file, choosing the first xarray engine that works.

    A THREDDS node under load answers with an **HTML error page** (502/503)
    instead of the dataset; netCDF4 then reports
    ``syntax error, unexpected WORD_WORD, expecting SCAN_ATTR or SCAN_DATASET``,
    which looks like a damaged file but is a transient server answer.  Every
    attempt therefore walks the engine list again, with a growing pause between
    attempts.

    ``attempts``/``pause`` default to the module constants ``OPEN_ATTEMPTS`` /
    ``OPEN_PAUSE`` and are read **at call time**, so a long-running script can
    raise the patience (``fcm.OPEN_ATTEMPTS = 8``) after importing the module.
    """
    attempts = OPEN_ATTEMPTS if attempts is None else attempts
    pause = OPEN_PAUSE if pause is None else pause
    engines = [engine] if engine else ['netcdf4', None, 'pydap']
    errors = []
    for attempt in range(1, max(1, attempts) + 1):
        for name in engines:
            try:
                dataset = xr.open_dataset(url, engine=name, decode_times=decode_times)
                return dataset
            except Exception as exc:                 # noqa: BLE001
                errors.append(f'[{attempt}] {name or "default"}: '
                              f'{type(exc).__name__}: {str(exc)[:120]}')
        if attempt < attempts:
            time.sleep(pause * attempt)
    raise RuntimeError('cannot open ' + url + '\n    ' + '\n    '.join(errors[-6:])
                       + '\n    hint: the node is probably overloaded (502/503) — '
                         'retry later, or pip install pydap for a second client')


def pick_cell(dataset, lat, lon, variable, stagger=False):
    """Indices of the cell closest to ``(lat, lon)`` and the cell coordinates.

    ``stagger=True`` is for the wind of the MOHC models, whose ``uas``/``vas``
    sit on a C-grid shifted by half a cell: the two nodes around the point are
    averaged instead of taking the nearest one (the same correction as in the
    CMIP6 data preparation of this project).
    """
    lat_name = 'lat' if 'lat' in dataset.coords else ('latitude' if 'latitude' in dataset.coords else None)
    lon_name = 'lon' if 'lon' in dataset.coords else ('longitude' if 'longitude' in dataset.coords else None)
    if lat_name is None or lon_name is None:
        raise RuntimeError(f'no lat/lon coordinates in the file (have: {list(dataset.coords)})')

    lats = np.asarray(dataset[lat_name].values, dtype='float64').ravel()
    lons = np.asarray(dataset[lon_name].values, dtype='float64').ravel()
    if lats.size < 2 or lons.size < 2:
        raise RuntimeError('degenerate coordinate arrays')

    lat_index = int(np.abs(lats - lat).argmin())
    lon_distance = np.abs((lons - lon + 180) % 360 - 180)
    lon_index = int(lon_distance.argmin())

    dims = dataset[variable].dims
    indexers = {}
    averaged = []
    if lat_name in dims:
        indexers[lat_name] = lat_index
    if lon_name in dims:
        indexers[lon_name] = lon_index

    if stagger:
        # uas is shifted along the longitude, vas along the latitude
        axis = lon_name if variable == 'uas' else (lat_name if variable == 'vas' else None)
        size = lats.size if axis == lat_name else lons.size
        if axis is not None and axis in dims and size >= 2:
            coordinates = lats if axis == lat_name else lons
            target = lat if axis == lat_name else lon
            if np.all(np.diff(coordinates) > 0):
                # the two nodes the point lies between, not the nearest two
                start = int(np.searchsorted(coordinates, target, side='left')) - 1
            else:
                start = indexers[axis]
            start = max(0, min(start, size - 2))
            indexers[axis] = slice(start, start + 2)
            averaged.append(axis)
            if axis == lon_name:
                lon = float(np.mean(lons[start:start + 2]))
            else:
                lat = float(np.mean(lats[start:start + 2]))
        else:
            lat = float(lats[lat_index])
            lon = float(lons[lon_index])
    else:
        lat = float(lats[lat_index])
        lon = float(lons[lon_index])
    return indexers, averaged, lat, lon


def _time_axis(dataset):
    """``dict`` with the decoded calendar time of a CMIP6 file."""
    time_variable = dataset['time']
    units = time_variable.attrs.get('units', 'days since 1850-01-01')
    calendar = str(time_variable.attrs.get('calendar', 'standard'))
    years, months, days, hours, minutes = decode_time(time_variable.values, units, calendar)
    return {'calendar': calendar,
            'year': years, 'month': months, 'day': days,
            'hour': hours, 'minute': minutes}


def _read_block(dataset, variable, indexers, averaged, a, b):
    """Values of one block of time steps (one OPeNDAP request)."""
    point = dataset[variable].isel(time=slice(a, b), **indexers)
    for axis in averaged:
        if axis in point.dims:
            point = point.mean(dim=axis)
    values = np.asarray(point.values, dtype='float64').ravel()
    if values.size != b - a:
        raise RuntimeError(f'block {a}:{b} returned {values.size} values instead of {b - a}')
    return values


def read_point(url, variable, lat, lon, start=None, end=None, chunk_steps=CHUNK_STEPS,
               stagger=False, retries=CHUNK_RETRIES, pause=CHUNK_PAUSE, verbose=True,
               *, end_exclusive=False, open_attempts=None, io_stats=None):
    """One point of one variable of one file -> ``dict`` with time and values.

    The requested period is cut to the block(s) it covers before reading, so a
    ten-day request costs a fraction of the file over OPeNDAP.  Every block has
    its own retries (CEDA drops long requests). ``end_exclusive`` assigns the
    timestamp on a shared chunk boundary to the next chunk.
    """
    if chunk_steps <= 0:
        raise ValueError('chunk_steps must be positive')

    def open_dataset():
        if io_stats is not None:
            io_stats['opens'] = io_stats.get('opens', 0) + 1
        if open_attempts is None:
            return open_remote(url)
        return open_remote(url, attempts=open_attempts, pause=pause)

    dataset = open_dataset()
    try:
        cell, averaged, cell_lat, cell_lon = pick_cell(dataset, lat, lon, variable, stagger)
        axis = _time_axis(dataset)
        units = dataset[variable].attrs.get('units', '')

        keys = _axis_keys(axis)
        keep = np.ones(keys.size, dtype=bool)
        if start is not None:
            keep &= keys >= _stamp_key(start)
        if end is not None:
            limit = _stamp_key(end)
            keep &= (keys < limit) if end_exclusive else (keys <= limit)
        wanted = np.flatnonzero(keep)
        if wanted.size == 0:
            return {'year': np.array([], 'int64'), 'month': np.array([], 'int64'),
                    'day': np.array([], 'int64'), 'hour': np.array([], 'int64'),
                    'minute': np.array([], 'int64'), 'value': np.array([], 'float64'),
                    'calendar': axis['calendar'], 'units': units,
                    'cell_lat': cell_lat, 'cell_lon': cell_lon, 'source': url}

        first, last = int(wanted[0]), int(wanted[-1]) + 1
        values = np.full(last - first, np.nan)
        done = np.zeros(last - first, dtype=bool)
        n_blocks = (last - first + chunk_steps - 1) // chunk_steps
        for block in range(n_blocks):
            a = first + block * chunk_steps
            b = min(a + chunk_steps, last)
            if done[a - first:b - first].all():
                continue
            delay = pause
            for attempt in range(1, max(1, retries) + 1):
                try:
                    if io_stats is not None:
                        io_stats['block_reads'] = io_stats.get('block_reads', 0) + 1
                    values[a - first:b - first] = _read_block(dataset, variable, cell,
                                                              averaged, a, b)
                    done[a - first:b - first] = True
                    break
                except Exception as exc:             # noqa: BLE001
                    if attempt == retries:
                        raise RuntimeError(f'{variable}: block {block + 1}/{n_blocks} '
                                           f'of {url.split("/")[-1]} failed: {exc}') from exc
                    if verbose and attempt == 1:
                        print(f'    ↻ {variable} block {block + 1}/{n_blocks}: {exc}')
                    time.sleep(delay)
                    delay = min(delay * 2, 120)
                    try:
                        dataset.close()
                    except Exception:                # noqa: BLE001
                        pass
                    dataset = open_dataset()
            if verbose and n_blocks > 1:
                print(f'    [{variable}] block {block + 1}/{n_blocks}', flush=True)

        return {'year': axis['year'][first:last].astype('int64'),
                'month': axis['month'][first:last].astype('int64'),
                'day': axis['day'][first:last].astype('int64'),
                'hour': axis['hour'][first:last].astype('int64'),
                'minute': axis['minute'][first:last].astype('int64'),
                'value': values,
                'calendar': axis['calendar'], 'units': units,
                'cell_lat': cell_lat, 'cell_lon': cell_lon, 'source': url}
    finally:
        try:
            dataset.close()
        except Exception:                            # noqa: BLE001
            pass


def _axis_keys(axis):
    """Calendar dates of a time axis as one comparable integer.

    The keys are built in ``int64``: on Windows the year/month/day arrays of the
    standard-calendar path are ``int32``, and ``year * 10**8`` overflows it
    (2e11 > 2^31), which silently turned every comparison into a wrong answer --
    the date filter then matched nothing at all.
    """
    year = np.asarray(axis['year'], dtype='int64')
    month = np.asarray(axis['month'], dtype='int64')
    day = np.asarray(axis['day'], dtype='int64')
    hour = np.asarray(axis['hour'], dtype='int64')
    minute = np.asarray(axis['minute'], dtype='int64')
    return (((year * 100 + month) * 100 + day) * 10000) + hour * 100 + minute


def _stamp_key(stamp):
    return (((stamp.year * 10000 + stamp.month * 100 + stamp.day) * 10000)
            + stamp.hour * 100 + stamp.minute)


# =============================================================================
# 6. Download: chunk files of the point time series
# =============================================================================

def _chunk_ranges(start, end, chunk_by):
    """Yield (start, end, end_exclusive), with the final timestamp included."""
    if chunk_by in (None, 'none'):
        yield start, end, False
        return
    step = {'month': pd.offsets.MonthBegin(1), 'year': pd.offsets.YearBegin(1)}.get(chunk_by)
    if step is None:
        raise ValueError("chunk_by must be 'month', 'year' or None")
    first = start
    boundary = start.normalize() + step
    while boundary < end:
        yield first, boundary, True
        first = boundary
        boundary += step
    # Keep a final endpoint at a boundary in this chunk. Centred averages
    # have no 00:00 timestamp, so a one-timestamp chunk would be empty.
    yield first, end, False


def _chunk_file(netcdir, variable, first, last):
    return Path(netcdir) / f'{variable}_{first:%Y-%m-%d}_{last:%Y-%m-%d}.nc'


def _write_chunk(path, parts, attrs):
    """Write one point chunk to NetCDF (the raw cache of the forcing).

    The file is written to ``<name>.part`` and moved into place only when it is
    complete and can be read back: an interrupted run must never leave a
    truncated chunk file behind, because the next run would reuse it as if it
    were finished (`xarray` would then fail with "did not find a match in any of
    xarray's currently installed IO backends", which says nothing about the real
    problem).
    """
    frame = pd.concat([pd.DataFrame(p) for p in parts], ignore_index=True)
    frame = frame.dropna(subset=['value'])
    frame = frame.drop_duplicates(subset=['year', 'month', 'day', 'hour', 'minute'])
    frame = frame.sort_values(['year', 'month', 'day', 'hour', 'minute'])

    dataset = xr.Dataset(
        data_vars={
            'value': ('time', frame['value'].to_numpy(dtype='float64')),
            # int32: the calendar components are small and this keeps the file
            # writable by every backend (netCDF3 of the scipy engine has no int64)
            'year': ('time', frame['year'].to_numpy(dtype='int32')),
            'month': ('time', frame['month'].to_numpy(dtype='int32')),
            'day': ('time', frame['day'].to_numpy(dtype='int32')),
            'hour': ('time', frame['hour'].to_numpy(dtype='int32')),
            'minute': ('time', frame['minute'].to_numpy(dtype='int32')),
        },
        attrs={
            **attrs,
            'calendar': str(parts[0]['calendar']),
            'units': str(parts[0]['units']),
            'cell_lat': float(parts[0]['cell_lat']),
            'cell_lon': float(parts[0]['cell_lon']),
            'source': ' '.join(sorted({p['source'] for p in parts})),
            'created': pd.Timestamp.now().isoformat(timespec='seconds'),
        },
    )

    path = Path(path)
    temporary = path.with_name(path.name + '.part')
    try:
        _to_netcdf(dataset, temporary)
        if not _chunk_is_valid(temporary, attrs['variable'], attrs):
            raise RuntimeError(f'{temporary} was written but cannot be read back')
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass
    return path


def _to_netcdf(dataset, path):
    """``to_netcdf`` with the first engine that accepts the file."""
    errors = []
    for engine in ('netcdf4', None, 'h5netcdf', 'scipy'):
        try:
            dataset.to_netcdf(path, engine=engine)
            return path
        except Exception as exc:                     # noqa: BLE001
            errors.append(f'{engine or "default"}: {type(exc).__name__}: {str(exc)[:120]}')
    raise RuntimeError(f'cannot write {path}\n    ' + '\n    '.join(errors))


def _open_chunk(path):
    """Open a chunk file with the first xarray engine that recognises it."""
    errors = []
    for engine in ('netcdf4', 'h5netcdf', None, 'scipy'):
        try:
            return xr.open_dataset(path, engine=engine)
        except Exception as exc:                     # noqa: BLE001
            errors.append(f'{engine or "default"}: {type(exc).__name__}: {str(exc)[:100]}')
    size = Path(path).stat().st_size if Path(path).exists() else 0
    raise RuntimeError(
        f'{path} is not a readable NetCDF file ({size} bytes). '
        f'Most likely an interrupted download left a truncated file: delete it '
        f'and run again (or use force_reload=True).\n    ' + '\n    '.join(errors))


def _chunk_is_valid(path, variable, attrs=None, host=None):
    """Check readability and, for cache reuse, that the request metadata matches."""
    try:
        with _open_chunk(path) as dataset:
            if host is not None:
                sources = dataset.attrs.get('source', '').split()
                if not sources or any(urlsplit(url).hostname != host for url in sources):
                    return False
            return ((variable in dataset.variables or 'value' in dataset.variables)
                    and dataset.sizes.get('time', 0) > 0
                    and all(dataset.attrs.get(key) == value for key, value in (attrs or {}).items()))
    except Exception:                                # noqa: BLE001
        return False


def download_variable(variable, model, experiment, ensemble, start, end, netcdir,
                      lat, lon, chunk_by='year', chunk_steps=CHUNK_STEPS,
                      stagger=False, verbose=True, force_reload=False, node=NODE):
    """All chunk files of one variable; files already on disk are reused.

    Only the archive files that intersect a chunk are opened for it: the models
    split their output differently (HadGEM3-GC31-MM ssp585 gives ten-year files,
    the same model in ssp126 one-year files -- 86 of them), and opening every
    file for every chunk would multiply the requests by the length of the period.
    """
    host = urlsplit(_thredds_root(DAP_ROOT, node)).hostname
    files = None
    written = []
    for first, last, end_exclusive in _chunk_ranges(start, end, chunk_by):
        last_day = last - pd.Timedelta(days=1) if end_exclusive else last
        target = _chunk_file(netcdir, variable, first, last_day)
        # Date-only names cannot distinguish old truncated chunks, hours, or sites.
        attrs = {
            'variable': variable, 'model': model, 'experiment': experiment, 'ensemble': ensemble,
            'requested_lat': float(lat), 'requested_lon': float(lon), 'stagger': int(stagger),
            'start': first.isoformat(), 'end': last.isoformat(), 'end_exclusive': int(end_exclusive),
        }
        if target.exists() and not force_reload:
            if _chunk_is_valid(target, variable, attrs, host):
                if verbose:
                    print(f'    ⏭️  {variable}: {target.name} already there')
                written.append(target)
                continue
            if verbose:
                print(f'    ⚠️  {variable}: {target.name} is unreadable or from a different '
                      f'request -> reading it again')

        if files is None:
            files = discover_files(variable, model, experiment, ensemble, node)
        chunk_files = _select_files(files, first, last, end_exclusive)
        if not chunk_files:
            raise LookupError(f'{model} {experiment} {ensemble}: no archive file covers '
                              f'{first}..{last} for {variable}')

        parts, failed = [], []
        for source in chunk_files:
            try:
                part = read_point(source['url'], variable, lat, lon, first, last,
                                  chunk_steps=chunk_steps, stagger=stagger,
                                  verbose=verbose, end_exclusive=end_exclusive)
            except Exception as exc:                 # noqa: BLE001
                failed.append(source['filename'])
                print(f'    ❌ {variable} {source["filename"][-40:]}: '
                      f'{str(exc).splitlines()[0][:110]}', flush=True)
                continue
            if len(part['value']):
                parts.append(part)

        if failed:
            # a chunk with a hole is worse than no chunk: it would be skipped as
            # finished on the next run, and the gap would be interpolated away
            raise RuntimeError(
                f'{variable}: {len(failed)} of {len(chunk_files)} file(s) could not '
                f'be read ({", ".join(name[-30:] for name in failed)}); nothing '
                f'written, run again to retry')

        if not parts:
            raise RuntimeError(f'{variable}: no records for {first}..{last}')
        _write_chunk(target, parts, attrs)
        if verbose:
            print(f'    ✅ {variable}: {target.name} '
                  f'({sum(len(p["value"]) for p in parts)} steps)')
        written.append(target)
    return written


def download(lat, lon, start_date, end_date, scenario=DEF_SCENARIO, model=DEF_MODEL,
             ensemble='auto', variables=None, output_dir=None, chunk_by='year',
             chunk_steps=CHUNK_STEPS, max_workers=1, verbose=True,
             force_reload=False, node=NODE, stagger_wind='auto'):
    """Download the point time series of every forcing variable.

    Parameters
    ----------
    lat, lon : float
        Coordinates of the point (the nearest grid cell of the model is used).
    start_date, end_date : str
        ``'YYYY-MM-DD'`` (or any ``pandas.Timestamp`` compatible value).
    scenario : str or int
        ``'ssp585'`` (default), ``'ssp126'``, ... or simply ``585`` / ``126``.
    model : str
        CMIP6 model, e.g. ``'HadGEM3-GC31-MM'`` (see ``list_models()``).
    ensemble : str
        ``'auto'`` (default) picks the member with most variables.
    variables : list, optional
        Overrides the default set (``REQUIRED_VARIABLES + OPTIONAL_VARIABLES``).
    output_dir : str, optional
        Directory of the chunk files (``<case>/forcing_nc`` when called from
        ``prepare_forcing``).
    chunk_by : {'year', 'month', None}
        Granularity of the chunk files: one file per year (default) keeps a
        multi-decade request restartable. Internal boundaries are at midnight
        UTC and the requested final timestamp is included.
    node : str
        THREDDS host (default ``dap.ceda.ac.uk``, or ``esgf.nci.org.au``).
    max_workers : int
        Parallel variables (the server is the bottleneck; 2-4 is useful).
    stagger_wind : {'auto', True, False}
        Average ``uas``/``vas`` over the two nodes of the shifted C-grid of the
        MOHC models (``'auto'`` = only for those models).

    Returns
    -------
    list of str
        The written chunk files. A failed required variable raises an error.
    """
    experiment = normalise_scenario(scenario)
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    if start > end:
        raise ValueError('start_date must not be after end_date')
    if chunk_steps <= 0:
        raise ValueError('chunk_steps must be positive')

    variables = list(variables or (REQUIRED_VARIABLES + OPTIONAL_VARIABLES))
    if ensemble in (None, 'auto'):
        ensemble = check_availability(model, experiment, 'auto', variables,
                                      node, verbose=False)['ensemble']

    netcdir = Path(output_dir or '.')
    netcdir.mkdir(parents=True, exist_ok=True)

    if stagger_wind == 'auto':
        stagger_wind = any(model.startswith(m) for m in STAGGERED_WIND_MODELS)

    try:
        published = set()
        for table in sorted({VARIABLE_TABLE[v] for v in variables}):
            published |= set(discover_variables(model, experiment, ensemble, table, node))
        available = [v for v in variables if v in published]
    except CatalogUnavailable as exc:
        # the node is overloaded: "no answer" is not "no such variable", so try
        # every requested variable -- the per-variable errors are caught below
        if verbose:
            print(f'⚠️  каталог не ответил ({str(exc).splitlines()[0][:90]}); '
                  f'пробую скачать все запрошенные переменные')
        available = list(variables)

    # Some THREDDS nodes omit intermediate listings even when they serve the
    # files. Give required variables the same file/index fallback as a direct download.
    for variable in variables:
        if variable in REQUIRED_VARIABLES and variable not in available:
            try:
                discover_files(variable, model, experiment, ensemble, node)
            except LookupError:
                continue
            available.append(variable)

    absent = [v for v in variables if v not in available]
    missing_required = [v for v in absent if v in REQUIRED_VARIABLES]
    if missing_required:
        raise LookupError(f'no files on {_catalog_host(node)} for {model} {experiment} '
                          f'{ensemble}: {", ".join(missing_required)}')
    if absent and verbose:
        print(f'ℹ️  no optional files on {_catalog_host(node)} for {", ".join(absent)} '
              f'-> fallback will be used')

    if verbose:
        print(f'📥 {model} {experiment} {ensemble} ({lat:.3f}, {lon:.3f}) '
              f'{start:%Y-%m-%d}..{end:%Y-%m-%d}, {len(available)} variable(s)')

    def one(variable):
        return download_variable(
            variable, model, experiment, ensemble, start, end, netcdir, lat, lon,
            chunk_by=chunk_by, chunk_steps=chunk_steps,
            stagger=stagger_wind and variable in ('uas', 'vas'),
            verbose=verbose, force_reload=force_reload, node=node)

    written = []
    failed_variables = {}
    if max_workers <= 1 or len(available) == 1:
        for variable in available:
            try:
                written.extend(one(variable))
            except Exception as exc:                 # noqa: BLE001
                failed_variables[variable] = exc
                if verbose:
                    print(f'❌ {variable}: {str(exc).splitlines()[0][:140]}', flush=True)
    else:
        if verbose:
            print('⚠️  parallel variables requested: netCDF4/HDF5 is not thread-safe, '
                  'so a crashed kernel is possible (it does happen in Colab). '
                  'Use max_workers=1 if the session dies.')
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(one, v): v for v in available}
            for future in as_completed(futures):
                variable = futures[future]
                try:
                    written.extend(future.result())
                except Exception as exc:             # noqa: BLE001
                    failed_variables[variable] = exc
                    if verbose:
                        print(f'❌ {variable}: {str(exc).splitlines()[0][:140]}', flush=True)

    failed_required = [v for v in available if v in REQUIRED_VARIABLES and v in failed_variables]
    if failed_required:
        details = '\n'.join(f'  {v}: {failed_variables[v]}' for v in failed_required)
        raise RuntimeError(f'failed to download required variables from {_catalog_host(node)} '
                           f'for {start}..{end}. Rerun to reuse completed chunks.\n{details}')
    if failed_variables and verbose:
        print(f'\n⚠️  optional downloads failed: {", ".join(failed_variables)} '
              f'-> fallback will be used')
    return [str(p) for p in written]


# =============================================================================
# 7. NetCDF chunk files -> forcing table
# =============================================================================

def _read_chunk_file(path):
    """One chunk file -> ``(frame, attrs)``."""
    with _open_chunk(path) as dataset:
        frame = pd.DataFrame({
            'year': dataset['year'].values, 'month': dataset['month'].values,
            'day': dataset['day'].values, 'hour': dataset['hour'].values,
            'minute': dataset['minute'].values, 'value': dataset['value'].values,
        })
        attrs = dict(dataset.attrs)
    return frame, attrs


def load_variable(netcdir, variable, *, paths=None):
    """All chunk files of one variable -> ``(frame, attrs)`` merged."""
    if paths is None:
        paths = sorted(Path(netcdir).glob(f'{variable}_*.nc'))
    if not paths:
        raise FileNotFoundError(f'no chunk file {variable}_*.nc in {netcdir}')
    frames, attrs = [], {}
    for path in paths:
        try:
            frame, meta = _read_chunk_file(path)
        except RuntimeError as exc:
            raise RuntimeError(f'{variable}: chunk file {path.name} is broken -- delete it '
                               f'(or call prepare_forcing(..., force_reload=True))\n{exc}') from exc
        frames.append(frame)
        attrs = attrs or meta
    merged = pd.concat(frames, ignore_index=True)
    merged = merged.dropna(subset=['value'])
    merged = merged.drop_duplicates(subset=['year', 'month', 'day', 'hour', 'minute'],
                                    keep='first')
    return merged, attrs


def verify_chunks(netcdir, delete_broken=False, verbose=True):
    """Report the chunk files of a case that are not complete NetCDF files.

    A truncated chunk file is the one failure the cache cannot see by itself:
    the name looks finished, so the download step would skip it and the reading
    step would fail with an xarray message about IO backends.  Call this when a
    case stops working after an interrupted run; ``delete_broken=True`` removes
    the damaged files so that the next run downloads them again.
    """
    rows = []
    for path in sorted(Path(netcdir).glob('*.nc')):
        variable = path.name.split('_')[0]
        rows.append({'file': path.name,
                     'variable': variable,
                     'bytes': path.stat().st_size,
                     'readable': _chunk_is_valid(path, variable)})
    frame = pd.DataFrame(rows)
    if verbose and not frame.empty:
        print(frame.to_string(index=False))
        broken = frame[~frame['readable']]
        if broken.empty:
            print(f'{len(frame)} chunk file(s) in {netcdir} are readable')
        else:
            print(f'⚠️  {len(broken)} chunk file(s) are broken: '
                  + ', '.join(broken['file']))
    if delete_broken:
        for name in frame.loc[~frame['readable'], 'file'] if not frame.empty else []:
            (Path(netcdir) / name).unlink()
            if verbose:
                print(f'   removed {name}')
    return frame


def _phase_seconds(index, forc_step):
    """Typical time-of-day of a series, in seconds (its position on the grid)."""
    seconds = index.hour * 3600 + index.minute * 60 + index.second
    phase = pd.Series(seconds.to_numpy() % int(round(float(forc_step))))
    if phase.empty:
        return 0
    return int(phase.mode().iloc[0])


def _shift_phase(series, forc_step, phase):
    if phase > forc_step / 2:
        phase -= int(round(float(forc_step)))
    return series.set_axis(series.index - pd.Timedelta(seconds=phase)).sort_index()


def _put_on_grid(series, grid, forc_step, align='shift', verbose=True):
    """Align one series with the forcing grid and fill the gaps.

    ``align='shift'`` (default) moves the whole series by its own time-of-day
    phase, which is exact for both kinds of CMIP6 fields: instantaneous values
    sit on 00:00/03:00/..., while 3-hourly means are stamped in the middle of
    their interval (01:30/04:30/...) and belong to the interval that starts half
    a step earlier.  ``align='interpolate'`` instead interpolates the series
    linearly onto the grid.
    """
    phase = _phase_seconds(series.index, forc_step)
    if align == 'shift' and phase:
        series = _shift_phase(series, forc_step, phase)

    if align == 'interpolate' and phase:
        combined = series.reindex(series.index.union(grid)).interpolate(
            method='time', limit_direction='both')
        return combined.reindex(grid)

    series = series[~series.index.duplicated(keep='first')]
    return series.reindex(series.index.union(grid)).interpolate(
        method='time', limit_direction='both').reindex(grid)


def estimate_diffuse(global_radiation, times, lat, lon):
    """Diffuse part of the global radiation (Erbs et al., 1982) -- fallback.

    Used only when a model does not publish ``rsdsdiff`` (the CMIP6 3-hourly
    table does not always include it).  The clearness index is built against
    the extraterrestrial irradiance of the point and time, and the diffuse
    fraction follows the Erbs piecewise correlation; the result is clipped to
    ``[0, global]`` and is zero at night.
    """
    ghi = np.maximum(np.asarray(global_radiation, dtype='float64'), 0.0)
    g0 = _toa_irradiance(times, lat, lon)
    kt = np.where(g0 > 50.0, ghi / np.maximum(g0, 1e-9), 0.0)
    kt = np.clip(kt, 0.0, 1.5)

    fraction = np.ones_like(kt)
    low = kt <= 0.22
    mid = (kt > 0.22) & (kt <= 0.80)
    high = kt > 0.80
    fraction[low] = 1.0 - 0.09 * kt[low]
    fraction[mid] = (0.9511 - 0.1604 * kt[mid] + 4.388 * kt[mid] ** 2
                     - 16.638 * kt[mid] ** 3 + 12.336 * kt[mid] ** 4)
    fraction[high] = 0.165
    diffuse = fraction * ghi
    diffuse[g0 <= 1.0] = 0.0
    return np.clip(diffuse, 0.0, ghi)


def _toa_irradiance(times, lat, lon):
    """Extraterrestrial horizontal irradiance (W/m2) of the point and time."""
    stamp = pd.DatetimeIndex(times)
    day_of_year = stamp.dayofyear.to_numpy(dtype='float64')
    solar_time = stamp.hour.to_numpy(dtype='float64') + stamp.minute / 60.0 + lon / 15.0

    declination = np.radians(23.45) * np.sin(2 * np.pi * (284.0 + day_of_year) / 365.0)
    hour_angle = np.radians(15.0 * (solar_time - 12.0))
    latitude = np.radians(float(lat))
    cosine = (np.sin(latitude) * np.sin(declination)
              + np.cos(latitude) * np.cos(declination) * np.cos(hour_angle))
    return 1361.0 * (1.0 + 0.033 * np.cos(2 * np.pi * day_of_year / 365.0)) * np.maximum(cosine, 0.0)


def _relative_humidity(temperature_c, pressure, humidity):
    """RH (%) from specific humidity (kg/kg) and pressure (Pa)."""
    vapour = humidity * pressure / (0.622 + 0.378 * humidity)
    saturation = 611.2 * np.exp(17.67 * temperature_c / (temperature_c + 243.5))
    return np.clip(100.0 * vapour / saturation, 0.0, 100.0)


def _estimate_daily_diffuse(ghi, dates, lat):
    """Use the daily correlation of Erbs et al. (1982), Eq. 6, in W/m².

    Integrate the extraterrestrial horizontal flux over a full rotation
    with declination and Earth–Sun distance fixed for each date. The mean
    over 24 hours is independent of longitude. Treat any positive residual
    during polar night as diffuse.
    """
    global_sw = np.maximum(np.asarray(ghi, dtype=float), 0.0)
    day = dates.dayofyear.to_numpy(dtype=float)
    latitude = np.radians(lat)
    declination = np.radians(23.45) * np.sin(2 * np.pi * (284 + day) / 365)
    cos_sunset = -np.tan(latitude) * np.tan(declination)
    sunset = np.arccos(np.clip(cos_sunset, -1.0, 1.0))
    normal = 1361.0 * (1 + 0.033 * np.cos(2 * np.pi * day / 365))
    daily_toa = normal / np.pi * (
        sunset * np.sin(latitude) * np.sin(declination)
        + np.cos(latitude) * np.cos(declination) * np.sin(sunset)
    )
    # Both correlations are constant above Kt = 1.
    kt = np.divide(np.minimum(global_sw, daily_toa), daily_toa,
                   out=np.zeros_like(global_sw), where=daily_toa > 0.0)
    short_day = 1 - 0.2727 * kt + 2.4495 * kt**2 - 11.9514 * kt**3 + 9.3879 * kt**4
    long_day = 1 + 0.2832 * kt - 2.5557 * kt**2 + 0.8448 * kt**3
    fraction = np.where(sunset < 1.4208,
                        np.where(kt < 0.715, short_day, 0.143),
                        np.where(kt < 0.722, long_day, 0.175))
    return global_sw * np.clip(fraction, 0.0, 1.0)


def _point_grid(start, end, step):
    step = pd.Timedelta(step)
    if step not in (pd.Timedelta(hours=3), pd.Timedelta(days=1)):
        raise ValueError('Choose step="3h" or step="24h" to match the input NetCDF.')
    first, last = pd.Timestamp(start), pd.Timestamp(end)
    if (any(pd.isna(t) or t.tz is not None or t != t.floor(step) for t in (first, last))
            or last <= first):
        raise ValueError('Choose increasing timezone-naive UTC boundaries on the input grid.')
    # Three-hourly radiation needs the interval immediately before the first node.
    source_start = first - step if step == pd.Timedelta(hours=3) else first
    return pd.date_range(source_start, last, freq=step)


def _align_point_field(series, grid, max_gap_hours):
    step_seconds = (grid[1] - grid[0]).total_seconds()
    phase = _phase_seconds(series.index, step_seconds)
    aligned = _shift_phase(series, step_seconds, phase)
    if aligned.empty or aligned.index[0] > grid[0] or aligned.index[-1] < grid[-1]:
        raise ValueError(f'{series.name}: source does not cover {grid[0]} to {grid[-1]} UTC.')
    if not aligned.index.is_unique:
        raise ValueError(f'{series.name}: duplicate source timestamps.')

    missing = aligned.reindex(grid).isna().to_numpy()
    edges = np.flatnonzero(np.diff(np.r_[False, missing, False]))
    max_missing_steps = max(edges[1::2] - edges[::2], default=0)
    # Check the full gaps that overlap the window, including gaps with an anchor outside it.
    left = aligned.index.searchsorted(grid[0], side='right') - 1
    right = aligned.index.searchsorted(grid[-1], side='left')
    bracket = aligned.index[left:right + 1]
    longest_gap = max((bracket[1:] - bracket[:-1]).total_seconds() - step_seconds, default=0)
    hours = max(max_missing_steps * step_seconds, longest_gap) / 3600.0
    if hours > max_gap_hours:
        raise ValueError(f'{series.name}: gap of {hours:g} h exceeds {max_gap_hours:g} h.')
    full = aligned.reindex(aligned.index.union(grid))
    filled = full.interpolate(method='time', limit_area='inside').reindex(grid)
    if not np.isfinite(filled.to_numpy()).all():
        raise ValueError(f'{series.name}: incomplete forcing window.')
    return filled, {'missing_steps': int(missing.sum()), 'max_gap_hours': hours}


def read_point_netcdf(path, start, end, *, step='3h', max_gap_hours=48,
                      city=None, scenario=None, model=None, ensemble=None):
    """Read one CMIP6 point NetCDF and return (weather, gap report).

    Use inclusive UTC boundaries `start` and `end`. For `step='3h'`, `time`
    holds instants and `time_mean` can hold interval means stamped at the
    midpoint. Short internal gaps are filled linearly up to `max_gap_hours`.
    Weather includes the three-hour interval immediately before `start`.

    For `step='24h'`, supply a complete daily series on `time`, with each
    midnight labelling the mean over the following UTC day. Include the
    record at `end`. Daily gaps raise an error. This reader never aggregates
    observations. If specified, verify the four source identifiers against
    the NetCDF attributes (`scenario` is stored as `experiment`).

    The weather columns are `tas` (K), `huss` (kg/kg), `ps` (Pa), `uas` and
    `vas` (m/s), `rsds` and `rlds` (W/m²), and `pr` (kg m⁻² s⁻¹). The optional
    `rsdsdiff` and `prsn` use the same units as `rsds` and `pr`, respectively.
    The gap report gives `missing_steps` and `max_gap_hours` per variable.
    """
    grid = _point_grid(start, end, step)
    daily = pd.Timedelta(step) == pd.Timedelta(days=1)
    valid_axes = [('time',)] if daily else [('time',), ('time_mean',)]
    fields, gaps = {}, {}
    with xr.open_dataset(path, engine='netcdf4') as dataset:
        for key, expected in (('city', city), ('experiment', scenario),
                              ('model', model), ('ensemble', ensemble)):
            if expected is not None and dataset.attrs.get(key) != expected:
                raise ValueError(f'{path}: expected {key}={expected!r}.')
        missing = [key for key in REQUIRED_VARIABLES if key not in dataset.data_vars]
        if missing:
            raise ValueError(f'{path}: missing CMIP6 variables {missing}.')
        names = REQUIRED_VARIABLES + [key for key in OPTIONAL_VARIABLES if key in dataset.data_vars]
        for key in names:
            field = dataset[key]
            if field.dims not in valid_axes:
                raise ValueError(f'{key}: expected a single CMIP6 point series on {valid_axes}.')
            axis = field.dims[0]
            if daily:
                series = field.sel({axis: slice(grid[0], grid[-1])}).to_series()
                if not series.index.equals(grid) or not np.isfinite(series.to_numpy()).all():
                    raise ValueError(f'{key}: need complete daily means at 00:00 UTC through {grid[-1]}.')
                fields[key] = series
                gaps[key] = {'missing_steps': 0, 'max_gap_hours': 0.0}
            else:
                years = slice(str(grid[0].year), str(grid[-1].year))
                series = field.sel({axis: years}).to_series().dropna()
                if not isinstance(series.index, pd.DatetimeIndex):
                    raise ValueError(f'{key}: expected UTC timestamps on a standard calendar.')
                fields[key], gaps[key] = _align_point_field(series, grid, max_gap_hours)
    raw = pd.DataFrame(fields, index=grid)
    raw[['rsds', 'pr']] = raw[['rsds', 'pr']].clip(lower=0)
    return raw, pd.DataFrame(gaps).T


def point_forcing(raw, latitude, longitude, start, end, *, step='3h'):
    """Convert prepared CMIP6 weather to ten TEB fields on inclusive UTC nodes.

    `raw` is the weather from `read_point_netcdf`. Latitude and longitude are
    in signed degrees. `step='3h'` centres radiative fluxes on the nodes.
    `step='24h'` uses the supplied daily means at midnight, with one record
    per day. Rates are in model units and precipitation applies to the
    interval starting at each node.
    """
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError('Use signed latitude and longitude in degrees.')
    grid = _point_grid(start, end, step)
    daily = pd.Timedelta(step) == pd.Timedelta(days=1)
    columns = REQUIRED_VARIABLES + [key for key in OPTIONAL_VARIABLES if key in raw]
    weather = raw.loc[grid[0]:grid[-1], columns].copy()
    if not weather.index.equals(grid) or not np.isfinite(weather.to_numpy()).all():
        raise ValueError('Supply a complete, regular CMIP6 point series on the requested grid.')
    if 'rsdsdiff' not in weather:
        if daily:
            weather['rsdsdiff'] = _estimate_daily_diffuse(weather.rsds, grid, latitude)
        else:
            from forcing_utils import shortwave_parts

            midpoints = grid + pd.Timedelta(minutes=90)
            _, weather['rsdsdiff'] = shortwave_parts(weather.rsds, midpoints, latitude, longitude)

    frame = _forcing_values(weather, grid, latitude, longitude).drop(columns='RH2m')
    if daily:
        return frame
    from forcing_utils import to_forcing_nodes

    means = ['Forc_DIR_SW', 'Forc_SCA_SW', 'Forc_LW', 'Forc_RAIN', 'Forc_SNOW']
    result = to_forcing_nodes(frame.drop(columns=means), frame[means], start, end,
                              step=step, interval_label='start', index_name=frame.index.name)
    return result[frame.columns]


def build_forcing(series, lat, lon, start_date, end_date, forc_step=10800.0,
                  align='shift', diffuse_estimate=True, verbose=True):
    """Per-variable real-calendar series -> the TEB forcing table.

    Parameters
    ----------
    series : dict
        ``{variable: pandas.Series}`` on the real calendar (see
        ``to_standard_calendar``); ``Forc_*`` columns are derived from the
        CMIP6 variables (``tas``, ``huss``, ``ps``, ``uas``, ``vas``, ``rsds``,
        ``rlds``, ``pr`` and, when present, ``rsdsdiff``, ``prsn``).
    lat, lon : float
        Point (used by the diffuse fallback).
    start_date, end_date : str
        Boundaries of the forcing grid, both included: the model then
        integrates exactly ``end - start`` (``nsteps - 1`` forcing intervals).
    forc_step : float
        Seconds between two records (10800 for the CMIP6 3-hourly table).

    Returns
    -------
    pandas.DataFrame
        ``Forc_*`` columns plus ``RH2m``, indexed by ``valid_time``.
    """
    step = pd.Timedelta(seconds=float(forc_step))
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)

    missing = [v for v in ['tas', 'huss', 'ps', 'uas', 'vas', 'rsds', 'rlds', 'pr']
               if v not in series or series[v].empty]
    if missing:
        raise KeyError(f'no data for {missing}: cannot build the forcing')

    grid = pd.date_range(start, end, freq=step)
    if grid.empty or grid[-1] != end:
        if verbose:
            print(f'⚠️  {end} is not on the {int(forc_step)} s grid: '
                  f'the forcing ends at {grid[-1]}')
        end = grid[-1]

    aligned = {}
    for variable, values in series.items():
        aligned[variable] = _put_on_grid(values, grid, forc_step, align, verbose)

    # The model needs a whole set of steps: clip the grid to the period every
    # required variable covers.
    required = ['tas', 'huss', 'ps', 'uas', 'vas', 'rsds', 'rlds', 'pr']
    covered = {v: (aligned[v].first_valid_index(), aligned[v].last_valid_index())
               for v in required}
    empty = [v for v, (first, _) in covered.items() if first is None]
    if empty:
        raise ValueError(f'no valid data for {empty} in the requested period')
    available_from = max(first for first, _ in covered.values())
    available_to = min(last for _, last in covered.values())
    keep = (grid >= available_from) & (grid <= available_to)
    if not keep.all():
        if verbose:
            print(f'⚠️  the data covers {available_from} .. {available_to}: '
                  f'{int((~keep).sum())} step(s) of the requested period are dropped')
        grid = grid[keep]
        if grid.empty:
            raise ValueError('the data does not cover the requested period')
    aligned = {v: s.loc[grid] for v, s in aligned.items()}

    for variable, values in aligned.items():
        if values.isna().any():
            raise ValueError(f'{variable}: {int(values.isna().sum())} step(s) could not '
                             f'be filled inside {grid[0]} .. {grid[-1]}')

    return _forcing_values(aligned, grid, lat, lon, diffuse_estimate=diffuse_estimate, verbose=verbose)


def _forcing_values(aligned, grid, lat, lon, *, diffuse_estimate=True, verbose=False):
    """Convert already aligned weather to model units and derive TEB fields."""
    temperature = aligned['tas'].to_numpy(dtype='float64')
    if float(np.nanmedian(temperature)) < 150.0:      # safety net for degC data
        if verbose:
            print('ℹ️  tas looks like degrees Celsius -> converted to K')
        temperature = temperature + 273.15
    temperature_c = temperature - 273.15

    pressure = aligned['ps'].to_numpy(dtype='float64')
    if float(np.nanmedian(pressure)) < 2000.0:        # safety net for hPa data
        if verbose:
            print('ℹ️  ps looks like hPa -> converted to Pa')
        pressure = pressure * 100.0

    humidity = aligned['huss'].to_numpy(dtype='float64')
    if float(np.nanmedian(humidity)) > 0.1:           # safety net for g/kg data
        if verbose:
            print('ℹ️  huss looks like g/kg -> converted to kg/kg')
        humidity = humidity / 1000.0

    u_wind = aligned['uas'].to_numpy(dtype='float64')
    v_wind = aligned['vas'].to_numpy(dtype='float64')
    wind = np.sqrt(u_wind ** 2 + v_wind ** 2)
    direction = np.mod(180.0 + (180.0 / np.pi) * np.arctan2(u_wind, v_wind), 360.0)

    global_sw = np.maximum(aligned['rsds'].to_numpy(dtype='float64'), 0.0)
    if 'rsdsdiff' in aligned and not aligned['rsdsdiff'].isna().all():
        diffuse = np.clip(aligned['rsdsdiff'].to_numpy(dtype='float64'), 0.0, global_sw)
    elif diffuse_estimate:
        if verbose:
            print('ℹ️  rsdsdiff is not available -> diffuse radiation is estimated '
                  '(Erbs 1982) from rsds and the solar position')
        diffuse = estimate_diffuse(global_sw, grid, lat, lon)
    else:
        raise KeyError('rsdsdiff is not available and diffuse_estimate=False')
    direct = np.maximum(global_sw - diffuse, 0.0)

    precipitation = np.maximum(aligned['pr'].to_numpy(dtype='float64'), 0.0)
    if 'prsn' in aligned and not aligned['prsn'].isna().all():
        snow = np.clip(aligned['prsn'].to_numpy(dtype='float64'), 0.0, precipitation)
        rain = precipitation - snow
    else:
        if verbose:
            print('ℹ️  prsn is not available -> rain/snow split by 2 m temperature')
        rain = np.where(temperature_c > 0.0, precipitation, 0.0)
        snow = np.where(temperature_c <= 0.0, precipitation, 0.0)

    forcing = pd.DataFrame({
        'Forc_TA': temperature,
        'Forc_QA': humidity,
        'Forc_WIND': wind,
        'Forc_DIR': direction,
        'Forc_DIR_SW': direct,
        'Forc_SCA_SW': diffuse,
        'Forc_LW': aligned['rlds'].to_numpy(dtype='float64'),
        'Forc_PS': pressure,
        'Forc_RAIN': rain,
        'Forc_SNOW': snow,
        'RH2m': _relative_humidity(temperature_c, pressure, humidity),
    }, index=pd.DatetimeIndex(grid, name='valid_time'))
    return forcing


def cmip2df(input_path, lat=None, lon=None, start_date=None, end_date=None,
            forc_step=10800.0, output_file=None, align='shift',
            diffuse_estimate=True, verbose=True, *, chunk_files=None):
    """``forcing_nc/`` of a case -> the TEB forcing DataFrame (and a CSV).

    The calendar of the CMIP6 files is converted to the real one, the
    variables are put on the forcing grid and the ``Forc_*`` columns are
    derived.  ``start_date``/``end_date`` default to the period the files
    cover. ``chunk_files`` can restrict the conversion to the files returned by
    one download when the directory also contains other cached periods.
    """
    netcdir = Path(input_path)
    if not netcdir.is_dir():
        raise FileNotFoundError(f'{netcdir} is not a directory of chunk files')

    variables = {}
    paths = netcdir.glob('*.nc') if chunk_files is None else map(Path, chunk_files)
    for path in sorted(paths):
        variable = path.name.split('_', 1)[0]
        variables.setdefault(variable, []).append(path)
    if not variables:
        raise FileNotFoundError(f'no chunk file in {netcdir}')

    series, meta = {}, {}
    for variable, paths in sorted(variables.items()):
        frame, attrs = load_variable(netcdir, variable, paths=paths)
        calendar = attrs.get('calendar', 'standard')
        series[variable] = to_standard_calendar(frame, calendar)
        meta[variable] = attrs
        if verbose:
            print(f'  {variable}: {len(frame)} records, calendar {calendar}, '
                  f'cell ({attrs.get("cell_lat")}, {attrs.get("cell_lon")}), '
                  f'units {attrs.get("units")}')

    if lat is None or lon is None:
        first = next(iter(meta.values()))
        lat = float(first.get('requested_lat', first.get('cell_lat', 0.0)))
        lon = float(first.get('requested_lon', first.get('cell_lon', 0.0)))

    reference = series.get('tas')
    if reference is None or reference.empty:
        raise KeyError('tas is missing: it defines the forcing grid')
    start = pd.Timestamp(start_date) if start_date is not None else reference.index[0]
    end = pd.Timestamp(end_date) if end_date is not None else reference.index[-1]

    forcing = build_forcing(series, lat, lon, start, end, forc_step=forc_step,
                            align=align, diffuse_estimate=diffuse_estimate,
                            verbose=verbose)

    if output_file:
        forcing.to_csv(output_file, float_format='%.6f')
        if verbose:
            print(f'💾 forcing table saved to {output_file}')
    return forcing


# =============================================================================
# 8. Paths: the one place that defines the layout
# =============================================================================

def case_tag(model, scenario):
    """Folder name of one case: ``<model>_<scenario>`` (e.g. ``..._ssp585``)."""
    model = re.sub(r'[^0-9A-Za-z._+-]+', '_', str(model)).strip('_')
    return f'{model}_{normalise_scenario(scenario)}'


def case_paths(base_dir, model=DEF_MODEL, scenario=DEF_SCENARIO, start_date=None,
               end_date=None, forc_step=10800.0):
    """Every path of one CMIP6 case -- use this instead of spelling them out.

    ``base_dir`` is the folder that holds ``forcing_CMIP6/`` (the same role as
    for the ERA5 module), so a site keeps the two forcings side by side::

        forcing_CMIP6/HadGEM3-GC31-MM_ssp585/...

    The ``csv``/``png`` names need the period, so they are returned only when
    ``start_date``/``end_date`` are given.
    """
    tag = case_tag(model, scenario)
    case = Path(base_dir) / 'forcing_CMIP6' / tag
    paths = {
        'case_dir': case,
        'tag': tag,
        'netcdf_dir': case / 'forcing_nc',
        'forcing_dir': case / 'forcing_txt',
        'namelist': case / 'namelist_forcing.nml',
        'run_info': case / 'run_info.json',
    }
    if start_date is not None and end_date is not None:
        first = pd.Timestamp(start_date).strftime('%Y-%m-%d')
        last = pd.Timestamp(end_date).strftime('%Y-%m-%d')
        paths['csv'] = case / f'{tag}_forcing_{first}_{last}.csv'
        paths['png'] = case / f'{tag}_forcing_{first}_{last}.png'
        paths['period'] = (first, last)
    return paths


# =============================================================================
# 9. Master function
# =============================================================================

def _write_teb_inputs(forcing, paths, lat, lon, hlev, forc_step):
    import f90nml

    for name in forcing.columns:
        if name.startswith('Forc_'):
            np.savetxt(paths['forcing_dir'] / f'{name}.txt', forcing[name].to_numpy(), fmt='%.10f')

    start = forcing.index[0]
    namelist = {
        'forcing_path': paths['forcing_dir'].resolve().as_posix() + '/',
        'lon_teb': float(lon), 'lat_teb': float(lat), 'hlev_teb': float(hlev),
        'teb_year': start.year, 'teb_month': start.month, 'teb_day': start.day,
        'teb_hour': start.hour, 'teb_min': start.minute,
        'nsteps': len(forcing), 'forc_step': float(forc_step),
    }
    f90nml.write({'tebforcing': namelist}, paths['namelist'], force=True)


def _plot_forcing(forcing, title, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots((len(forcing.columns) + 1) // 2, 2, sharex=True,
                             figsize=(14, 10), layout='constrained')
    try:
        for ax, (name, values) in zip(axes.flat, forcing.items()):
            ax.plot(forcing.index, values)
            ax.set_ylabel(name)
        for ax in axes.flat[len(forcing.columns):]:
            ax.set_visible(False)
        fig.suptitle(title)
        fig.savefig(path, dpi=120)
    finally:
        plt.close(fig)


def prepare_forcing(lat, lon, start_date, end_date, base_dir,
                    scenario=DEF_SCENARIO, model=DEF_MODEL, ensemble='auto',
                    forc_step=10800.0, variables=None, chunk_by='year',
                    chunk_steps=CHUNK_STEPS, max_workers=1, hlev=10.0,
                    save_plot=True, plot_title=None, align='shift',
                    diffuse_estimate=True, verbose=True, force_reload=False,
                    node=NODE, stagger_wind='auto'):
    """Download a CMIP6 point, build the TEB-MSU forcing and write everything.

    This is the CMIP6 counterpart of ``forcing_ERA5.prepare_forcing``: it
    creates the case directory, downloads the point time series of every
    variable, converts them to the ASCII forcing, writes the forcing table,
    a quick-look figure and the forcing namelist.

    Parameters
    ----------
    lat, lon : float
        Coordinates of the point.
    start_date, end_date : str
        ``'YYYY-MM-DD'`` boundaries, both included: the model integrates
        ``end_date - start_date`` (the forcing has ``nsteps`` records and the
        run covers ``nsteps - 1`` intervals).
    base_dir : str
        Folder that holds ``forcing_CMIP6/`` -- the case is created below it
        (see ``case_paths``).  Note that ``Forc_*.txt`` and the namelist are
        written with **absolute** paths, so the run does not depend on its
        working directory.
    scenario : str or int
        ``'ssp585'`` (default), ``'ssp126'``, ``245``, ``370``, ``'historical'``.
    model : str
        CMIP6 model, e.g. ``'HadGEM3-GC31-MM'``; see ``list_models()``.
    ensemble : str
        ``'auto'`` (default): the member that provides the most variables.
    forc_step : float
        Seconds between two forcing records.  The 3-hourly CMIP6 table gives
        10800; the model needs ``forc_step`` to be a multiple of its ``dt``
        (1800 s by default), which 10800 is.
    variables : list, optional
        Overrides the default variable set; keep the required ones in it
        (``REQUIRED_VARIABLES``), the optional ones only add precision.
    chunk_by : {'year', 'month', None}
        Granularity of the downloaded chunk files (restartability).
    chunk_steps : int
        Time steps per OPeNDAP request.
    max_workers : int
        Parallel variables.
    hlev : float
        Height (m) of the forcing in the namelist (``hlev_teb``).
    save_plot : bool
        Write a quick-look figure of the forcing.
    align : {'shift', 'interpolate'}
        How a field with a time-of-day offset (the 3-hourly means are centred)
        is put on the grid; ``'shift'`` (default) is exact.
    diffuse_estimate : bool
        Estimate the diffuse part with Erbs (1982) when the model has no
        ``rsdsdiff``.
    force_reload : bool
        Re-download chunk files that already exist.
    node : str
        THREDDS host (default ``dap.ceda.ac.uk``, or ``esgf.nci.org.au``).
    stagger_wind : {'auto', True, False}
        C-grid wind correction for the MOHC models.

    Returns
    -------
    dict
        ``{'case_dir', 'netcdf_dir', 'forcing_dir', 'csv', 'png', 'namelist',
        'run_info', 'ensemble', 'model', 'scenario', 'start', 'end', 'nsteps',
        'forc_step', 'df'}`` -- ready to be used by the sandbox notebook, e.g.
        ``FORCING_NML_PATH = out['namelist']``.
    """
    experiment = normalise_scenario(scenario)
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)

    variables = list(variables or (REQUIRED_VARIABLES + OPTIONAL_VARIABLES))
    paths = case_paths(base_dir, model, experiment, start, end)
    paths['netcdf_dir'].mkdir(parents=True, exist_ok=True)
    paths['forcing_dir'].mkdir(parents=True, exist_ok=True)

    if verbose:
        print('=' * 72)
        print(f'CMIP6 forcing: {model} / {experiment}, point ({lat}, {lon}), '
              f'{start:%Y-%m-%d}..{end:%Y-%m-%d}')
        print(f'case directory: {paths["case_dir"]}')
        print('=' * 72)

    # ---- 1. Which variables does the model publish? -------------------------
    try:
        report = check_availability(model, experiment, ensemble, variables, node,
                                    verbose=verbose)
        ensemble = report['ensemble']
    except CatalogUnavailable as exc:
        # the node is down/overloaded: this says nothing about the variables, so
        # carry on and let the download (with its retries) decide
        if verbose:
            print(f'⚠️  каталог {node} не отвечает ({str(exc).splitlines()[0][:90]})')
            print('    проверку доступности пропускаю, пробую скачать как есть')
        report = {'institution': '?', 'node': _catalog_host(node)}

    # ---- 2. Download the point time series ---------------------------------
    if verbose:
        print('📥 reading the point time series ...')
    files = download(lat, lon, start, end, scenario=experiment, model=model,
                     ensemble=ensemble, variables=variables,
                     output_dir=paths['netcdf_dir'], chunk_by=chunk_by,
                     chunk_steps=chunk_steps, max_workers=max_workers, verbose=verbose,
                     force_reload=force_reload, node=node, stagger_wind=stagger_wind)

    # ---- 3. Convert to the TEB forcing -------------------------------------
    if verbose:
        print('📊 building the forcing table ...')
    forcing = cmip2df(paths['netcdf_dir'], lat=lat, lon=lon,
                      start_date=start, end_date=end, forc_step=forc_step,
                      output_file=str(paths['csv']), align=align,
                      diffuse_estimate=diffuse_estimate, verbose=verbose, chunk_files=files)

    # ---- 4. ASCII forcing and namelist the model reads ----------------------
    _write_teb_inputs(forcing, paths, lat, lon, hlev, forc_step)
    if verbose:
        print(f'💾 ASCII forcing written to {paths["forcing_dir"]}')
        print(f'📝 namelist: {paths["namelist"]}')

    # ---- 5. Quick-look figure ----------------------------------------------
    plot_path = None
    if save_plot:
        if plot_title is None:
            plot_title = (f'CMIP6 {model} {experiment} ({ensemble}): '
                          f'({lat:.2f}, {lon:.2f})  {start:%Y-%m-%d} to {end:%Y-%m-%d}')
        try:
            _plot_forcing(forcing, plot_title, paths['png'])
            plot_path = str(paths['png'])
        except Exception as exc:                     # noqa: BLE001
            print(f'⚠️  the figure was not drawn ({exc})')

    # ---- 6. Provenance ------------------------------------------------------
    downloaded = {Path(path).name.split('_', 1)[0] for path in files}
    missing = set(variables) - downloaded
    info = {
        'model': model,
        'scenario': experiment,
        'ensemble': ensemble,
        'institution': report['institution'],
        'node': report['node'],
        'point': {'lat': float(lat), 'lon': float(lon)},
        'period': {'start': str(start), 'end': str(end)},
        'forc_step': float(forc_step),
        'nsteps': int(len(forcing)),
        'variables': sorted(downloaded),
        'variables_missing': sorted(missing),
        'fallbacks': {
            'diffuse_estimate': 'rsdsdiff' not in downloaded and diffuse_estimate,
            'rain_snow_split_by_temperature': 'prsn' not in downloaded,
        },
        'align': align,
        'created': pd.Timestamp.now().isoformat(timespec='seconds'),
        'files': {
            'forcing_nc': str(paths['netcdf_dir']),
            'forcing_txt': str(paths['forcing_dir']),
            'csv': str(paths['csv']),
            'png': plot_path,
            'namelist': str(paths['namelist']),
        },
    }
    with open(paths['run_info'], 'w', encoding='utf-8') as handle:
        json.dump(info, handle, ensure_ascii=False, indent=2)

    if verbose:
        print('=' * 72)
        print(f'✅ ready: {len(forcing)} forcing records '
              f'({forcing.index[0]} .. {forcing.index[-1]}), '
              f'{len(forcing) - 1} model intervals')
        print(f'   forcing_txt : {paths["forcing_dir"]}')
        print(f'   namelist    : {paths["namelist"]}')
        print(f'   run info    : {paths["run_info"]}')
        print('=' * 72)

    result = dict(paths)
    result.update({'df': forcing, 'ensemble': ensemble, 'model': model,
                   'scenario': experiment, 'start': start, 'end': end,
                   'nsteps': int(len(forcing)), 'forc_step': float(forc_step),
                   'run_info': paths['run_info']})
    return result


# =============================================================================
# 10. Command line
# =============================================================================

def _parse_args(argv=None):
    import argparse
    parser = argparse.ArgumentParser(
        description='CMIP6 point forcing for TEB-MSU (download + convert + namelist)',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--lat', type=float, default=69.35, help='latitude of the point')
    parser.add_argument('--lon', type=float, default=88.2, help='longitude of the point')
    parser.add_argument('--start', default='2015-01-01', help='first day (YYYY-MM-DD)')
    parser.add_argument('--end', default='2015-01-10', help='last day (YYYY-MM-DD)')
    parser.add_argument('--scenario', default=DEF_SCENARIO,
                        help='ssp126 / ssp585 / 245 / historical')
    parser.add_argument('--model', default=DEF_MODEL, help='CMIP6 model')
    parser.add_argument('--ensemble', default='auto', help="member or 'auto'")
    parser.add_argument('--node', default=NODE, help=f'THREDDS host, e.g. {NCI_NODE}')
    parser.add_argument('--base-dir', default='.', help='folder that holds forcing_CMIP6/')
    parser.add_argument('--chunk-by', default='year', choices=['year', 'month', 'none'])
    parser.add_argument('--chunk-steps', type=int, default=CHUNK_STEPS)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--no-plot', action='store_true')
    parser.add_argument('--force', action='store_true', help='re-download the chunk files')
    parser.add_argument('--list-models', action='store_true',
                        help='print the models that publish the 3-hourly variables')
    parser.add_argument('--show-model', default=None, metavar='MODEL',
                        help='print the scenarios, members and variables of one model')
    parser.add_argument('--check', action='store_true',
                        help='only report which variables the model has')
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    if args.list_models:
        list_models(args.scenario, node=args.node)
        return 0
    if args.show_model:
        show_model(args.show_model, node=args.node)
        return 0
    if args.check:
        report = check_availability(args.model, args.scenario, args.ensemble, node=args.node)
        return 0 if not report['missing_required'] else 2
    prepare_forcing(args.lat, args.lon, args.start, args.end, args.base_dir,
                    scenario=args.scenario, model=args.model,
                    ensemble=args.ensemble, chunk_by=None if args.chunk_by == 'none'
                    else args.chunk_by, chunk_steps=args.chunk_steps,
                    max_workers=args.workers, save_plot=not args.no_plot,
                    force_reload=args.force, node=args.node)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
