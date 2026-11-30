"""Build and run the same offline host locally and in Colab."""

from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
REPOSITORY = "https://github.com/mkolennikova/TEB-MSU.git"
_model_python_checkout = None
FIELDS = ["Forc_" + v for v in
          ("TA", "QA", "PS", "WIND", "DIR", "DIR_SW", "SCA_SW", "LW", "RAIN", "SNOW")]
DIAGNOSTICS = ["T_CANYON", "U_CANYON", "H_TOWN", "LE_TOWN", "RN_TOWN", "HVAC_COOL",
               "HVAC_HEAT", "MRT_ROAD", "Z0_TOWN", "ZD_TOWN"]


# Positive XUNDEF is meaningful when an exposure has no area or UTCI is out of range.
CONDITIONAL = {"MRT_ROAD_SUN", "MRT_ROAD_SHADE", "MRT_ROOF", "UTCI_ROAD",
               "UTCI_ROAD_SUN", "UTCI_ROAD_SHADE", "UTCI_WIND_10M"}


def compiler_env():
    """Return a copy of the environment with the Windows MSYS2 tools on PATH when applicable."""
    env = os.environ.copy()
    if os.name == "nt":
        msys = Path(env.get("MSYS2_ROOT", "C:/msys64"))
        env["PATH"] = os.pathsep.join([str(msys / "ucrt64/bin"), str(msys / "usr/bin"), env["PATH"]])
    return env


def _remote_revision(ref):
    if ref and re.fullmatch(r"[0-9a-fA-F]{40}", ref):
        return ref.lower()
    name = f"refs/tags/{ref}" if ref else "refs/heads/main"
    peeled = f"{name}^{{}}"
    output = subprocess.check_output(["git", "ls-remote", REPOSITORY, name, peeled], text=True)
    refs = {key: sha for sha, key in (line.split("\t") for line in output.splitlines())}
    if name not in refs:
        raise ValueError(f"TEB-MSU has no published ref {name}. Use a full commit SHA or a published tag.")
    return refs.get(peeled, refs[name])


def _course_checkout(work, revision):
    repo = work / f"TEB-MSU-{revision[:12]}"
    if not repo.is_dir():
        with tempfile.TemporaryDirectory(dir=work) as temp:
            clone = Path(temp) / "model"
            subprocess.run(["git", "init", "--quiet", str(clone)], check=True)
            subprocess.run(["git", "-C", str(clone), "fetch", "--quiet", "--depth", "1",
                            REPOSITORY, revision], check=True)
            subprocess.run(["git", "-C", str(clone), "checkout", "--quiet", "--detach", revision], check=True)
            try:
                clone.rename(repo)
            except OSError:
                if not repo.is_dir():
                    raise
    return repo


def _use_model_python(repo, revision):
    global _model_python_checkout
    source = repo / "python"
    checkout = (source, revision)
    # A repeated setup cell may select a newer checkout in the same kernel.
    if _model_python_checkout is not None and _model_python_checkout != checkout:
        previous_source, _ = _model_python_checkout
        for name, module in list(sys.modules.items()):
            cached = getattr(module, "__file__", None)
            if cached and Path(cached).parent == previous_source:
                sys.modules.pop(name)
        if str(previous_source) in sys.path:
            sys.path.remove(str(previous_source))
    if str(source) in sys.path:
        sys.path.remove(str(source))
    sys.path.insert(0, str(source))
    _model_python_checkout = checkout


def _install_dependencies():
    """Check the course requirements before importing the modelling libraries."""
    from install_utils import import_extrernal_modules

    try:
        from packaging.requirements import Requirement
    except ImportError:
        import_extrernal_modules(["packaging"])
        from packaging.requirements import Requirement

    manifest = ROOT / "requirements.txt"
    requirements = [Requirement(line) for line in manifest.read_text().splitlines()
                    if line.strip() and not line.lstrip().startswith("#")]
    incompatible = []
    for package in requirements:
        try:
            installed = version(package.name)
        except PackageNotFoundError:
            continue  # install_utils installs absent modules below.
        if installed not in package.specifier:
            incompatible.append(package.name)
    if incompatible:
        # install_utils only detects absent modules. Repair out-of-range versions first.
        loaded = [name for name in incompatible if name in sys.modules]
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(manifest)], check=True)
        if loaded:
            raise RuntimeError(f"Updated packages already loaded in this kernel: {', '.join(loaded)}. "
                               "Restart the kernel and run the setup cell again.")

    # Upstream installs missing modules by name. Apply the course bounds to those pip calls.
    previous = os.environ.get("PIP_CONSTRAINT")
    os.environ["PIP_CONSTRAINT"] = "\n".join(filter(None, (previous, manifest.as_uri())))
    try:
        import_extrernal_modules([package.name for package in requirements])
    finally:
        if previous is None:
            os.environ.pop("PIP_CONSTRAINT", None)
        else:
            os.environ["PIP_CONSTRAINT"] = previous


def setup(work=None, repo=None, executable=None, *, ref=None, build=True):
    """Prepare TEB-MSU and Python dependencies and return (work directory, executable).

    `work` is the build and run directory (defaults to TEB_SCHOOL_WORK or the
    notebook's local/Colab workspace). `ref` defaults to TEB_MODEL_REF, or
    the latest published `main` if unset. Use a full SHA or a tag for a fixed
    revision. `repo` or TEB_MODEL_ROOT uses an existing checkout as-is, with
    a revision check when `ref` is set. `executable` or TEB_EXE selects a
    prebuilt driver. Otherwise build the selected revision. Set `build=False`
    to prepare only the Python environment and return (work directory, None).
    """
    default_work = Path("/content/teb-work") if "google.colab" in sys.modules else ROOT / "work"
    work = Path(work or os.environ.get("TEB_SCHOOL_WORK", default_work)).resolve()
    work.mkdir(parents=True, exist_ok=True)
    ref = (ref or os.environ.get("TEB_MODEL_REF", "")).strip() or None
    repo = repo or os.environ.get("TEB_MODEL_ROOT")
    if repo:
        repo = Path(repo).resolve()
        expected = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"],
            text=True).strip() if ref else None
    else:
        expected = _remote_revision(ref)
        repo = _course_checkout(work, expected)
    head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if expected and head != expected:
        raise ValueError(f"Select TEB-MSU revision {expected} (found {head} in {repo}).")
    if not (repo / "src_dev/Makefile").is_file():
        raise FileNotFoundError(f"TEB_MODEL_ROOT: {repo}/src_dev/Makefile")
    if work == repo or repo in work.parents:
        raise ValueError("Place the build and model runs outside the model checkout.")
    _use_model_python(repo, head)
    print(f"TEB-MSU revision {head}")
    _install_dependencies()
    if not build:
        return work, None
    executable = executable or os.environ.get("TEB_EXE")
    if executable:
        exe = Path(executable).resolve()
    else:
        env = compiler_env()
        if "google.colab" in sys.modules and not all(
                shutil.which(tool, path=env["PATH"]) for tool in ("make", "gfortran")):
            subprocess.run(["apt-get", "-qq", "update"], check=True)
            subprocess.run(["apt-get", "-qq", "install", "-y", "make", "gfortran"], check=True)
        make = shutil.which("make", path=env["PATH"])
        if make is None:
            raise FileNotFoundError("GNU Make was not found in the configured toolchain PATH.")
        build_dir = work / f"build-{head[:12]}"
        build_dir.mkdir(exist_ok=True)
        exe = build_dir / "bin/TEB_offline_dev.exe"
        cmd = [str(Path(make).resolve()), "-j4", "offline", "FC=gfortran", "LD=gfortran",
               f"BUILD_ROOT={build_dir.as_posix()}"]
        if os.name == "nt":
            shell = Path(os.environ.get("MSYS2_ROOT", "C:/msys64")) / "usr/bin/sh.exe"
            cmd.append(f"SHELL={shell.as_posix()}")
        log = build_dir / "make.log"
        with log.open("w", encoding="utf8") as stream:
            proc = subprocess.run(cmd, cwd=repo / "src_dev", env=env,
                                  stdout=stream, stderr=subprocess.STDOUT)
        if proc.returncode or re.search(r"fatal error|error:|error \d+ \(ignored\)",
                                       log.read_text(errors="replace"), re.I):
            raise RuntimeError(f"Build failed: {log}")
    if not exe.is_file():
        raise FileNotFoundError(exe)
    return work, exe


def parameters(opts=None, params=None, *, template=None):
    """Read the CAPITOUL parameter namelist from the checkout selected by `setup`.

    `opts` and `params` are optional mappings of overrides for `&tebopts`
    and `&tebparams`, respectively. Pass a previous run's `params.nml` as
    `template` (str or Path) to reuse its district. Return a fresh f90nml.Namelist.
    """
    import f90nml

    if template is None:
        if _model_python_checkout is None:
            raise RuntimeError("Run setup() first to select the TEB-MSU checkout.")
        model_python, _ = _model_python_checkout
        template = model_python.parent / "tests/CAPITOUL/namelist/namelist.nml"
    nml = f90nml.read(template)
    nml["tebopts"].update(opts or {})
    nml["tebparams"].update(params or {})
    return nml


def check_forcing(frame):
    """Validate the ten TEB forcing columns in the pandas DataFrame `frame`.

    The index must contain at least two regularly spaced, increasing UTC nodes
    without a timezone suffix. Return the node spacing as a pandas Timedelta.
    """
    import pandas as pd

    idx = frame.index
    if not isinstance(idx, pd.DatetimeIndex) or idx.tz is not None or len(idx) < 2:
        raise ValueError("Expected at least two UTC timestamps without a timezone suffix.")
    step = idx[1] - idx[0]
    if step <= pd.Timedelta(0) or not idx.equals(pd.date_range(idx[0], periods=len(idx), freq=step)):
        raise ValueError("Irregular, reversed or duplicate forcing timestamps.")
    bounds = [(180, 350), (0, .06), (45000, 112000), (0, 100), (0, 360),
              (0, 1600), (0, 1600), (0, 800), (0, .5), (0, .5)]
    for key, (lo, hi) in zip(FIELDS, bounds):
        if not frame[key].between(lo, hi).all():
            raise ValueError(f"{key}: missing or outside {lo} .. {hi}")
    return step


def run_case(work, exe, name, forcing, site, opts=None, params=None, columns=DIAGNOSTICS,
             *, quiet=False, runs_dir=None):
    """Run the offline driver and read the requested diagnostics.

    Parameters
    ----------
    work, exe : str or Path
        Workspace and driver executable returned by `setup`.
    name : str
        Run label using letters, digits, hyphens or underscores.
    forcing : pandas.DataFrame
        Ten TEB forcing fields on regularly spaced UTC nodes, including both
        run boundaries (e.g. `weather` from `tower_inputs`).
    site : dict
        `lat` and `lon` in degrees north and east, `height` in metres above
        the mean roof, and `utc` in whole hours (local standard time minus UTC).
    opts, params : mapping, optional
        Namelist overrides for `&tebopts` and `&tebparams`, respectively.
        The forcing site's `utc` always sets `teb_utc_hour`.
    columns : sequence of str, optional
        Output fields to return. Defaults to `DIAGNOSTICS`.
    quiet : bool, optional
        Save the full run log without displaying progress or a summary.
    runs_dir : str or Path, optional
        Parent directory for named cases. The first run uses `runs_dir/name`.
        If that path already exists, append a unique suffix. The default
        creates a unique case directory under `work/runs` for every run.

    Returns
    -------
    pandas.DataFrame
        Selected model snapshots indexed by UTC interval end. The run
        directory containing both namelists, forcing and output is in
        `result.attrs["case"]`.
    """
    import numpy as np

    step = check_forcing(forcing)
    nml = parameters(opts, params)
    nml["tebparams"]["teb_utc_hour"] = site["utc"]
    if step.total_seconds() % nml["tebopts"]["dt"] or site["height"] <= 0:
        raise ValueError("Check dt, forc_step and height above roof.")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("Use letters, digits, hyphens and underscores in the run name.")
    runs = Path(work) / "runs" if runs_dir is None else Path(runs_dir)
    runs.mkdir(parents=True, exist_ok=True)
    case = None
    if runs_dir is not None:
        case = runs / name
        try:
            case.mkdir()
        except FileExistsError:
            case = None
    if case is None:
        case = Path(tempfile.mkdtemp(prefix=name + "-", dir=runs))
    inputs, output = case / "input", case / "output"
    inputs.mkdir()
    output.mkdir()
    from forcing_utils import prepare_namelist, write_forcing
    from output_utils import read_output
    from run_utils import run_model

    write_forcing(forcing[FIELDS], inputs, fmt="%.10f", quiet=quiet)
    nml.write(case / "params.nml")
    prepare_namelist(lon=site["lon"], lat=site["lat"], hlev=site["height"], df=forcing,
                     forcing_path="input/", output_dir=case, filename="forcing.nml")
    args = ["-forcing_nml", "forcing.nml", "-param_nml", "params.nml", "-output", "output/"]
    log = case / "run.log"
    env = compiler_env()
    if not quiet:
        env.setdefault("GFORTRAN_UNBUFFERED_PRECONNECTED", "y")
    return_code = run_model(exe, log, cwd=case, args=args, env=env, quiet=quiet)
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 4096))
        tail = stream.read()
    if return_code or b"TEB PROGRAM ENDS CORRECTLY" not in tail or not (output / "completed.txt").is_file():
        raise RuntimeError(f"TEB failed: {log}\n{tail[-1200:].decode(errors='replace')}")
    csv = output / "TEB_output_b1_c1.csv"
    temperature_limits = {"T_ROAD1": (150, 395), "T_CANYON": (170, 345), "MRT_ROAD": (145, 390)}
    echoes = {"Forc_TA": "Forc_TA", "Forc_PS": "Forc_PS", "Forc_QA": "Forc_QV",
              "Forc_LW": "Forc_LW", "Forc_SCA_SW": "Forc_SCA_SW", "Forc_DIR_SW": "Forc_DIR_SW",
              "Forc_RAIN": "Forc_RAIN", "Forc_SNOW": "Forc_SNOW"}
    requested = list(dict.fromkeys([*columns, *temperature_limits, *echoes.values(), "Forc_U", "Forc_V"]))
    data = read_output(csv, fmt="csv", columns=requested)
    if not data.index.equals(forcing.index[1:]):
        raise ValueError(f"Output time axis differs from forcing intervals: {csv}")
    conditional = data.columns.intersection(CONDITIONAL)
    missing = data[conditional].eq(1e20)
    invalid = ~np.isfinite(data) | data.abs().ge(1e19)
    invalid[conditional] &= ~missing
    if invalid.any().any():
        raise ValueError(f"Non-finite or XUNDEF among requested diagnostics: {csv}")
    data[conditional] = data[conditional].mask(missing)
    # Forc_* echoes the final substep (UTC output time minus dt). Rain/snow are held.
    frac = 1 - nml["tebopts"]["dt"] / step.total_seconds()
    def check_echo(values, field, weight=frac):
        values = np.asarray(values, dtype=float)
        expected = (1 - weight) * values[:-1] + weight * values[1:]
        if not np.allclose(data[field], expected, rtol=2e-7, atol=1e-8):
            raise ValueError(f"Model-read {field} differs from source forcing: {csv}")
    for key, field in echoes.items():
        check_echo(forcing[key], field, 0 if key in ("Forc_RAIN", "Forc_SNOW") else frac)
    direction = np.radians(forcing.Forc_DIR.to_numpy(dtype=float))
    speed = forcing.Forc_WIND.to_numpy(dtype=float)
    # Forc_DIR is the bearing the wind blows from. U and V point east and north.
    check_echo(-speed * np.sin(direction), "Forc_U")
    check_echo(-speed * np.cos(direction), "Forc_V")
    for key, (lo, hi) in temperature_limits.items():
        outside = ~data[key].between(lo, hi)
        if outside.any():
            raise ValueError(f"{key} outside the teaching-case range at {outside.idxmax()}: {csv}")
    data = data.loc[:, columns]
    data.attrs["case"] = str(case)
    if not quiet:
        print(f"{name}: {len(data):,} -> {case}")
    return data
