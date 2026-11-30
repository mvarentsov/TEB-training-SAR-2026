# Urban climate with TEB-MSU

Four hands-on exercises for the South African land-surface modelling school. Exercise 3 has separate parts for historical and future climate. Start with a district you know. Use the same urban canopy and building model to test your assumptions against tower measurements, historical weather and future climates.

[Exercise guide with datasets, namelist settings, experiments and reading](EXERCISES.md)

| Notebook | What you will do |
| --- | --- |
| [1. Getting started with TEB-MSU](exercises/Ex01_Getting_started.ipynb) | Describe a district, set its namelist parameters and test three changes. Request ERA5 weather for your own district from CDS or use a supplied city NetCDF. |
| [2. Model evaluation](exercises/Ex02_Model_evaluation.ipynb) | Compare two canyon wind schemes with measured sensible and latent heat fluxes at the CAPITOUL tower in Toulouse over a common period. |
| [3a. Buildings and historical climate](exercises/Ex03a_Buildings_and_historical_climate.ipynb) | Estimate how a fixed building responds to five years or 44 years of historical weather. |
| [3b. Buildings and future climate](exercises/Ex03b_Buildings_and_future_climate.ipynb) | Compare SSP1-2.6 and SSP5-8.5 with three-hourly weather. For an independent extension, prepare daily NetCDF forcing and compare model temperatures at 00 UTC. |
| [4. Adaptation](exercises/Ex04_Adaptation.ipynb) | Test adaptations against annual energy use, mean radiant temperature and UTCI in the street, in sun and in shade. |

For Exercise 3b in another city, open [Download CMIP6 weather for your city](exercises/Ex03b_Download_CMIP6.ipynb). This optional notebook runs with the course Python packages and an internet connection.

## Run the notebooks

**Google Colab.** Open any notebook above and click **Open In Colab** at the top. Select a CPU runtime and run the cells in order. In a fresh runtime the first code cell downloads the public course repository, including the example datasets. It also recognises a course folder already at `/content/TEB-training-SAR-2026/` or on a mounted Drive at `MyDrive/TEB-training-SAR-2026/`. Save results from `/content/teb-work/` to Drive before the session ends.

**Local Jupyter.** Install Python 3.10+ and Git. For the modelling notebooks, install GNU Fortran, GNU Make and a POSIX shell. On Windows the build uses MSYS2 UCRT64 at `C:/msys64` (or set `MSYS2_ROOT`). Use a course path without spaces. From the course folder run

```sh
python -m pip install jupyterlab ipykernel
python -m jupyter lab exercises
```

In both environments the setup cell checks the [course requirements](requirements.txt) and uses [TEB-MSU’s Python installer](https://github.com/mkolennikova/TEB-MSU/blob/main/python/install_utils.py) to prepare the active kernel before the notebook imports its scientific libraries. If setup updates a package that the kernel has already imported, restart the kernel and rerun the first code cell. The five modelling notebooks then prepare the executable. The optional CMIP6 downloader runs with Python alone.

By default, each modelling exercise checks [TEB-MSU `main`](https://github.com/mkolennikova/TEB-MSU/tree/main) for the latest published commit whenever you run the setup cell. Setup downloads updates if needed and prints the commit SHA. Save that SHA with your results. To repeat the run with the same model code, set `TEB_MODEL_REF` to the full SHA before running setup. You can also select a tag.

To use a local checkout as it stands, set `TEB_MODEL_ROOT` to its path. Setup uses it offline. If you also set `TEB_MODEL_REF`, setup checks that the checkout matches that revision. Set `TEB_EXE` to the path to an existing model executable to use it.

Each run shows progress in the notebook and saves the complete log, forcing, both namelists and output CSV in its run directory. Pass `quiet=True` to `run_case` to save the outputs without live progress. Local results go under `work/`. Set `TEB_SCHOOL_WORK` to choose another output location.

## Inputs

The ERA5 and CMIP6 exercises share a catalogue of city names, data folder IDs and target coordinates. Set `CITY` to a name such as `"Moscow"` or its folder ID, `"RU-Moscow"`. The helpers look up the IANA time zone from the coordinates and use its standard UTC offset on 15 January 2026 for the whole run, excluding daylight saving time. [City catalogue](data/cities.csv)

- **ERA5.** Each city folder contains one hourly NetCDF for 1980–2025, for example `data/ERA5/RU-Moscow/Moscow_1980-2025.nc`. Select the exercise dates in the notebook. A fresh download requires a personal CDS token. These files contain Copernicus Climate Change Service information (2026) produced by ECMWF. The European Commission and ECMWF assume no responsibility for its use. [Copernicus ERA5 point time series](https://doi.org/10.24381/1cf1ad76) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **CMIP6.** Each city folder contains one NetCDF per scenario, for example `data/CMIP/ZA-Johannesburg/Johannesburg_MPI-ESM1-2-HR_ssp585.nc`. The files are point extracts of eight atmospheric variables from DKRZ's MPI-ESM1-2-HR ensemble member `r1i1p1f1`. [SSP1-2.6](https://doi.org/10.22033/ESGF/CMIP6.4397) · [SSP5-8.5](https://doi.org/10.22033/ESGF/CMIP6.4403) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Urban-PLUMBER.** Each tower uses its original v1 archive layout. The site CSV lists tower height, neighbourhood geometry and surface fractions. The adjacent `timeseries/` directory contains the `metforcing` NetCDF for driving the model and the `clean_observations` NetCDF for evaluating the fluxes. Exercise 2 reads the tower’s UTC offset from the `local_utc_offset_hours` attribute in `metforcing` and explains how to use another site. [Toulouse site data (CSV)](data/Urban-PLUMBER/FR-Capitole/FR-Capitole_sitedata_v1.csv) · [Toulouse time series](data/Urban-PLUMBER/FR-Capitole/timeseries/) · [Alternative site in Mexico City](data/Urban-PLUMBER/MX-Escandon/)

The Urban-PLUMBER site data are distributed under CC BY 4.0. The harmonised forcing incorporates modified Copernicus ERA5 information. [Urban-PLUMBER v1](https://zenodo.org/records/7104984) · [Lipson et al., 2022](https://doi.org/10.5194/essd-14-5157-2022) · [Masson et al., 2008](https://doi.org/10.1007/s00703-008-0289-4) · [Goret et al., 2019](https://doi.org/10.1016/j.aeaoa.2019.100042) · [Velasco et al., 2011](https://doi.org/10.1007/s00704-010-0314-7) · [Velasco et al., 2014](https://doi.org/10.1016/j.atmosenv.2014.08.018)

**From NetCDF to a model run.** Run the input cells in your notebook to select the period and convert the source variables to TEB units. The model-run cell writes the ten `Forc_*.txt` time series into the run's `input/` folder, writes `forcing.nml` and `params.nml`, and starts TEB-MSU. The notebook prints the run directory so you can inspect those files.

All modelling exercises start from the [CAPITOUL namelist](https://github.com/mkolennikova/TEB-MSU/blob/main/tests/CAPITOUL/namelist/namelist.nml) shipped with the selected TEB-MSU revision. Adapt it to your district in Exercise 1. Exercise 2 reads its own tower geometry from Urban-PLUMBER. The [notebook helpers](exercises/helpers/) prepare inputs, run TEB-MSU and analyse its output. The [CMIP6 tools](exercises/cmip_loader/) download climate-model data and support their conversion to TEB forcing.

## Authors

- Mikhail Varentsov (TEB-MSU model development)
- Maria Tarasova (TEB-MSU model development)
- Anastasia Kuznetsova (Urban Plumber pipeline development)
- Namil Nazmutdinov (CMIP pipeline development)
