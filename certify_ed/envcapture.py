"""Deterministic environment capture (roadmap H-06) and the package hash (roadmap B-09).

`capture_environment()` is the record `environment.capture` of every certificate (schema
`certify-ed/environment/1.0`): the versions of the interpreter and of the libraries, the BLAS and LAPACK libraries
(the build configuration NumPy and SciPy report, and the run-time thread pools when threadpoolctl is installed), the
CPU features NumPy detected, the floating-point probe (`fp.probe_float_environment`), the CPU model, the memory cap
of the process and its mechanism (`cost.process_memory_cap`: a job object on Windows, RLIMIT_AS on POSIX), the
operating system, the environment variables that set thread counts or CPU features, and the package record. It
holds no clock reading, no memory in use and no file path, and its keys are sorted when it is written;
`capture_sha256` is the SHA-256 of its canonical JSON without that key.

What "the same environment gives the same record" covers: two captures with the same interpreter, the same
installed libraries and package files, the same CPU, operating system, memory cap and environment variables give
equal records, in one process or in two, whatever was imported before or between them, with one exception. The
run-time BLAS pools (`blas.runtime`) are read after importing numpy and scipy.linalg, so the BLAS libraries of NumPy
and SciPy are always loaded, and only those are kept there (the pools whose library lies in the numpy or scipy
package or its `.libs` folder; when none lies there, as with a shared BLAS of a conda environment, every BLAS pool
counts as theirs, and a second BLAS loaded by another library would then show there). Every other pool (the OpenMP
runtimes that QuSpin's dependencies load, a BLAS of another library, SciPy's Matrix Market controller) depends on
what the process imported, so it is recorded apart, in `blas.other_runtime` keyed by `user_api:prefix`, and this is
the exception: a process that loaded such a library has pools there that another has not. `compare_environments`
counts a pool present in one record only as a difference that does not change results, and a changed entry of a
pool present in both as one that may. A thread count changed at run time (threadpoolctl's limits) is part of the
environment and shows. Values of threadpoolctl's entries that are not JSON scalars are recorded as null
(`json_scalar`).

`package_record()` says how the running code was installed and gives its hash. Installed from a distribution (a
wheel, or an sdist built into one): the SHA-256 of the archive when the installer recorded it (`direct_url.json`,
written for installs from a file or a URL), and in any case the content hash, the SHA-256 over the sorted lines
`<path>,sha256=<digest>` of the package files the distribution's RECORD lists, with the digest of each file as it is
on disk (`content_sha256_from_files`; `content_sha256_of_wheel` gives the same number for a wheel file, so an
installed package can be matched with a released wheel). Run from a checkout or an editable install: the
computational source fingerprint (`provenance.source_fingerprint`). `package_hash()` picks the archive hash when the
installed files match the archive's RECORD, else the content hash (the files on disk: an install whose files were
changed after the installer wrote them, or one without an archive hash), else the source hash.

`compare_environments(recorded, current)` lists the differences of two capture records and classifies each as one
that may change results (a bound, a status or a count) or one that does not; `check_environment(document)` compares
the record of a certificate, a run manifest or a bare capture with this process. `certify-ed env --check FILE`
prints the report. Nothing in this module computes a bound or a status (listed in provenance.NON_COMPUTATIONAL).
"""
from __future__ import annotations

import base64
import csv
import functools
import hashlib
import io
import json
import math
import os
import platform
import sys
import zipfile
from typing import Any, Dict, Iterable, List, Optional, Tuple

ENV_SCHEMA = "certify-ed/environment/1.0"
DISTRIBUTION = "certify-ed"
PACKAGE_DIR = "certify_ed"

# distribution name -> key in the record; the version is read from the installed metadata, the module is not imported
LIBRARIES = (("numpy", "numpy"), ("scipy", "scipy"), ("python-flint", "python_flint"), ("mpmath", "mpmath"),
             ("quspin", "quspin"), ("h5py", "h5py"), ("matplotlib", "matplotlib"), ("jsonschema", "jsonschema"),
             ("threadpoolctl", "threadpoolctl"))
# environment variables that set thread counts or CPU features of BLAS, OpenMP and NumPy (value or None when unset)
THREAD_VARIABLES = ("GOTO_NUM_THREADS", "KMP_DETERMINISTIC_REDUCTION", "MKL_CBWR", "MKL_DYNAMIC",
                    "MKL_ENABLE_INSTRUCTIONS", "MKL_NUM_THREADS", "NPY_DISABLE_CPU_FEATURES", "NPY_ENABLE_CPU_FEATURES",
                    "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_CORETYPE", "OPENBLAS_NUM_THREADS",
                    "OPENBLAS_VERBOSE", "VECLIB_MAXIMUM_THREADS")
HASH_KINDS = ("archive_sha256", "content_sha256", "source_hash")
INSTALLED_AS = ("checkout", "editable", "distribution", "unknown")
MAY_CHANGE = "may change results"
NO_CHANGE = "does not change results"


# ----------------------------------------------------------------------------------------------- the pieces
def _library_version(dist: str) -> Optional[str]:
    """Installed version of a distribution (None when it is not installed). A numerical library already imported
    reports its own __version__ (the code that runs, also when PYTHONPATH shadows an installed copy)."""
    mod = {"python-flint": "flint"}.get(dist, dist)
    m = sys.modules.get(mod) if dist in ("numpy", "scipy", "python-flint", "mpmath") else None
    v = getattr(m, "__version__", None) if m is not None else None
    if isinstance(v, str):
        return v
    return _metadata_version(dist)


@functools.lru_cache(maxsize=None)
def _metadata_version(dist: str) -> Optional[str]:
    """The version in the installed metadata (read once per process)."""
    try:
        from importlib import metadata
        return metadata.version(dist)
    except Exception:
        return None


def _flint_c_library() -> Optional[str]:
    """Version of the FLINT C library behind python-flint (None when python-flint is not installed)."""
    try:
        import flint
    except Exception:
        return None
    for attr in ("__FLINT_VERSION__", "flint_version", "FLINT_VERSION"):
        v = getattr(flint, attr, None)
        if v:
            return str(v)
    return "unknown"


def cpu_model() -> Optional[str]:
    """The CPU model string the operating system reports (Windows registry, /proc/cpuinfo, sysctl), or None."""
    try:
        if sys.platform == "win32":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return " ".join(str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).split()) or None
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as f:
                fields = {}
                for line in f:
                    if ":" in line:
                        key, val = line.split(":", 1)
                        fields.setdefault(key.strip(), " ".join(val.split()))
            for key in ("model name", "Model", "cpu model", "Processor"):
                if fields.get(key):
                    return fields[key]
            parts = [f"{k} {fields[k]}" for k in ("CPU implementer", "CPU part") if k in fields]
            return ", ".join(parts) or None
        if sys.platform == "darwin":
            import subprocess
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                 timeout=10).stdout
            return " ".join(out.split()) or None
    except Exception:
        pass
    return platform.processor() or None


def _numpy_cpu_features() -> Optional[List[str]]:
    """The CPU features NumPy detected at run time (they select its SIMD loops), sorted; None when unavailable."""
    for name in ("numpy._core._multiarray_umath", "numpy.core._multiarray_umath"):
        try:
            mod = __import__(name, fromlist=["__cpu_features__"])
            feats = mod.__cpu_features__
            return sorted(k for k, v in feats.items() if v)
        except Exception:
            continue
    return None


_BUILD_KEYS = ("name", "version", "openblas configuration", "detection method")


def _build_blas(module) -> Dict[str, Any]:
    """The BLAS and LAPACK libraries a NumPy or SciPy build reports (show_config, no paths)."""
    out: Dict[str, Any] = {}
    try:
        cfg = module.show_config(mode="dicts")
        deps = cfg.get("Build Dependencies", {})
        for lib in ("blas", "lapack"):
            d = deps.get(lib) or {}
            out[lib] = {k.replace(" ", "_"): str(d[k]) for k in _BUILD_KEYS if d.get(k) is not None}
    except Exception:
        out = {"blas": None, "lapack": None}
    return out


_POOL_KEYS = ("user_api", "internal_api", "prefix", "version", "threading_layer", "architecture", "num_threads")


def json_scalar(v: Any) -> Any:
    """v when it is a JSON scalar (str, bool, int, finite float, None), else None: threadpoolctl's entries can hold
    other objects (SciPy's Matrix Market controller reports a function as its version), which are neither called nor
    written as repr (that holds an address)."""
    if v is None or isinstance(v, (str, bool, int)):
        return v
    if isinstance(v, float) and math.isfinite(v):
        return v
    return None


def sort_pools(pools: List[dict]) -> List[dict]:
    """threadpoolctl entries in a fixed order (by their canonical JSON): threadpool_info lists the pools in the order
    the libraries were loaded, which differs between processes (NumPy's and SciPy's own OpenBLAS on Linux)."""
    return sorted(pools, key=lambda r: json.dumps(r, sort_keys=True))


def _package_dirs() -> List[str]:
    """Folders of the numpy and scipy packages and of their bundled libraries (`numpy.libs`, `scipy.libs`)."""
    import numpy as np
    import scipy
    out = []
    for mod in (np, scipy):
        d = os.path.dirname(os.path.abspath(mod.__file__))
        out += [os.path.normcase(d), os.path.normcase(d + ".libs")]
    return out


def _runtime_pools(info: List[dict], dirs: List[str]) -> Tuple[List[dict], Dict[str, dict]]:
    """(BLAS pools of NumPy and SciPy, the other pools keyed by 'user_api:prefix') from threadpool_info() entries.
    The file paths decide which BLAS pools belong to NumPy and SciPy and are not recorded; when no BLAS pool lies in
    those packages (a shared BLAS, as in a conda environment) every BLAS pool counts as theirs."""
    blas, other = [], []
    for d in info:
        rec = {k: json_scalar(d.get(k)) for k in _POOL_KEYS}
        if d.get("user_api") == "blas":
            path = os.path.normcase(os.path.abspath(str(d.get("filepath") or "")))
            blas.append((any(path.startswith(p + os.sep) for p in dirs), rec))
        else:
            other.append(rec)
    own = [r for mine, r in blas if mine]
    if own:
        other += [r for mine, r in blas if not mine]
    else:
        own = [r for _, r in blas]
    keyed: Dict[str, dict] = {}
    for rec in sort_pools(other):
        name = f"{rec.get('user_api')}:{rec.get('prefix') or rec.get('internal_api')}".replace(".", "_")
        key, i = name, 1
        while key in keyed:
            i += 1
            key = f"{name}_{i}"
        keyed[key] = rec
    return sort_pools(own), keyed


def _blas_record() -> Dict[str, Any]:
    """Build configuration of NumPy's and SciPy's BLAS and LAPACK, and the run-time thread pools (threadpoolctl:
    library, version, threading layer, architecture and number of threads) when threadpoolctl is installed: the BLAS
    pools of NumPy and SciPy in `runtime`, every other pool (OpenMP, another BLAS, other controllers) in
    `other_runtime` (module docstring)."""
    import numpy as np
    import scipy
    import scipy.linalg  # noqa: F401  (loads SciPy's BLAS and LAPACK whatever the caller imported)
    rec: Dict[str, Any] = {"numpy_build": _build_blas(np), "scipy_build": _build_blas(scipy), "runtime": None,
                           "other_runtime": None}
    try:
        from threadpoolctl import threadpool_info
        info = threadpool_info()
    except Exception:
        return rec
    rec["runtime"], rec["other_runtime"] = _runtime_pools(info, _package_dirs())
    return rec


def _memory_cap_record() -> Dict[str, Any]:
    """The memory cap of this process (cost.process_memory_cap) without the memory in use: the mechanism the
    platform offers, whether a cap is set, its mechanism and its size in MiB."""
    from .cost import process_memory_cap
    cap = process_memory_cap()
    return {"platform_mechanism": "job object" if sys.platform == "win32" else "RLIMIT_AS",
            "active": cap is not None,
            "mechanism": None if cap is None else str(cap["mechanism"]),
            "cap_mb": None if cap is None else float(cap["cap_mb"])}


def _os_record() -> Dict[str, Any]:
    libc = platform.libc_ver()
    return {"system": platform.system(), "release": platform.release(), "version": platform.version(),
            "machine": platform.machine(), "byteorder": sys.byteorder,
            "libc": " ".join(x for x in libc if x) or None}


def _python_record() -> Dict[str, Any]:
    return {"version": platform.python_version(), "implementation": platform.python_implementation(),
            "compiler": platform.python_compiler(), "build": " ".join(platform.python_build())}


# ----------------------------------------------------------------------------------------------- package hash
def _b64_digest(data: bytes) -> str:
    """sha256 digest in the RECORD notation of wheels: urlsafe base64 without padding (PEP 376 / 427)."""
    return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")


def _is_package_file(path: str) -> bool:
    p = path.replace("\\", "/")
    return p.startswith(PACKAGE_DIR + "/") and "/__pycache__/" not in p and not p.endswith((".pyc", ".pyo"))


def content_sha256_from_files(items: Iterable[Tuple[str, bytes]]) -> Dict[str, Any]:
    """The content hash of a set of package files given as (path relative to the install root, bytes): SHA-256 over
    the sorted lines '<path>,sha256=<digest>' (digest as in a wheel's RECORD), with the number of files."""
    lines = sorted(f"{p.replace(chr(92), '/')},sha256={_b64_digest(b)}" for p, b in items if _is_package_file(p))
    return {"content_sha256": hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest(), "files": len(lines)}


def _record_rows(text: str) -> List[Tuple[str, Optional[str]]]:
    rows = []
    for row in csv.reader(io.StringIO(text)):
        if row and _is_package_file(row[0]):
            rows.append((row[0].replace("\\", "/"), row[1] if len(row) > 1 and row[1] else None))
    return rows


def content_sha256_of_wheel(path: str) -> Dict[str, Any]:
    """Content hash of a wheel file (the files of the package its RECORD lists, with the digests of the bytes in the
    archive), the number of files, and the files whose RECORD digest differs from their bytes (an invalid wheel).
    Equal to package_record()['content_sha256'] of an unmodified install of the same wheel."""
    with zipfile.ZipFile(path) as z:
        rec = [n for n in z.namelist() if n.endswith(".dist-info/RECORD")]
        if len(rec) != 1:
            raise ValueError(f"{path}: expected one .dist-info/RECORD, found {len(rec)}")
        rows = _record_rows(z.read(rec[0]).decode("utf-8"))
        items, bad = [], []
        for p, declared in rows:
            data = z.read(p)
            items.append((p, data))
            if declared != "sha256=" + _b64_digest(data):
                bad.append(p)
    out = content_sha256_from_files(items)
    out["record_mismatches"] = sorted(bad)
    return out


def _direct_url(dist) -> Optional[dict]:
    try:
        text = dist.read_text("direct_url.json")
        return json.loads(text) if text else None
    except Exception:
        return None


def _running_distribution():
    """The installed distribution whose files hold the running certify_ed/__init__.py, or None."""
    try:
        from importlib import metadata
    except Exception:
        return None
    here = os.path.normcase(os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "__init__.py")))
    try:
        dists = list(metadata.distributions(name=DISTRIBUTION))
    except TypeError:                                   # Python 3.9: no name filter
        dists = [d for d in metadata.distributions() if (d.metadata.get("Name") or "").lower() == DISTRIBUTION]
    except Exception:
        return None
    for d in dists:
        for f in d.files or []:
            if str(f).replace("\\", "/") == PACKAGE_DIR + "/__init__.py":
                try:
                    if os.path.normcase(os.path.realpath(str(d.locate_file(f)))) == here:
                        return d
                except Exception:
                    continue
    return None


@functools.lru_cache(maxsize=1)
def _editable_distribution() -> bool:
    """Whether an editable install of certify-ed is registered (read once per process)."""
    try:
        from importlib import metadata
        for d in metadata.distributions():
            if (d.metadata.get("Name") or "").lower() == DISTRIBUTION:
                du = _direct_url(d)
                if du and (du.get("dir_info") or {}).get("editable"):
                    return True
    except Exception:
        pass
    return False


def package_record(source: Optional[dict] = None) -> Dict[str, Any]:
    """How the running certify_ed was installed and its hash (module docstring). `source` is a
    provenance.source_fingerprint() result to reuse (it is computed when None and the code runs from a checkout)."""
    from . import __version__
    from .provenance import repo_root
    rec: Dict[str, Any] = {"name": DISTRIBUTION, "version": __version__, "installed_as": "unknown",
                           "hash_kind": None, "hash": None, "archive": None, "archive_sha256": None,
                           "content_sha256": None, "content_files": None, "content_mismatches": None,
                           "source_hash": None, "source_dirty": None}
    if repo_root() is not None:
        if source is None:
            from .provenance import source_fingerprint
            source = source_fingerprint()
        rec["installed_as"] = "editable" if _editable_distribution() else "checkout"
        rec["source_hash"] = source.get("source_hash")
        rec["source_dirty"] = source.get("source_dirty")
        if rec["source_hash"] is not None:
            rec["hash_kind"], rec["hash"] = "source_hash", rec["source_hash"]
        return rec
    rec.update(_distribution_part())
    return rec


@functools.lru_cache(maxsize=1)
def _distribution_part() -> Dict[str, Any]:
    """The fields of package_record for code installed from a distribution (read and hashed once per process)."""
    rec: Dict[str, Any] = {}
    dist = _running_distribution()
    if dist is None:
        return rec
    rec["installed_as"] = "distribution"
    du = _direct_url(dist) or {}
    info = du.get("archive_info") or {}
    sha = (info.get("hashes") or {}).get("sha256")
    if sha is None and str(info.get("hash", "")).startswith("sha256="):
        sha = str(info["hash"])[len("sha256="):]
    if du.get("url") and "archive_info" in du:
        rec["archive"] = du["url"].replace("\\", "/").rstrip("/").rsplit("/", 1)[-1] or None
    rec["archive_sha256"] = sha.lower() if isinstance(sha, str) else None
    try:
        rows = _record_rows(dist.read_text("RECORD") or "")
    except Exception:
        rows = []
    items, bad = [], 0
    for p, declared in rows:
        try:
            with open(str(dist.locate_file(p)), "rb") as f:
                data = f.read()
        except OSError:
            bad += 1
            continue
        items.append((p, data))
        if declared != "sha256=" + _b64_digest(data):
            bad += 1
    if rows:
        c = content_sha256_from_files(items)
        rec["content_sha256"], rec["content_files"], rec["content_mismatches"] = c["content_sha256"], c["files"], bad
    if rec["archive_sha256"] is not None and not rec.get("content_mismatches"):
        rec["hash_kind"], rec["hash"] = "archive_sha256", rec["archive_sha256"]
    elif rec.get("content_sha256") is not None:      # files on disk differ from the archive's RECORD, or no archive
        rec["hash_kind"], rec["hash"] = "content_sha256", rec["content_sha256"]
    elif rec["archive_sha256"] is not None:
        rec["hash_kind"], rec["hash"] = "archive_sha256", rec["archive_sha256"]
    return rec


def package_hash(record: Optional[dict] = None) -> Dict[str, Any]:
    """{'kind', 'value'} of the package: archive_sha256 when the installed files match its RECORD, else
    content_sha256 (the files on disk), else source_hash (None, None when none of them is known)."""
    r = record if record is not None else package_record()
    return {"kind": r.get("hash_kind"), "value": r.get("hash")}


# ----------------------------------------------------------------------------------------------- the record
def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def capture_sha256(record: dict) -> str:
    """SHA-256 of the canonical JSON of a capture record without its 'capture_sha256' key."""
    return hashlib.sha256(canonical({k: v for k, v in record.items() if k != "capture_sha256"}).encode()).hexdigest()


@functools.lru_cache(maxsize=1)
def _static_parts() -> Dict[str, Any]:
    """The parts that cannot change within a process: interpreter, operating system and CPU."""
    return {"python": _python_record(), "os": _os_record(),
            "cpu": {"model": cpu_model(), "machine": platform.machine(), "logical_cpus": os.cpu_count()}}


def capture_environment(probe: Optional[dict] = None, source: Optional[dict] = None) -> Dict[str, Any]:
    """The deterministic environment record (module docstring). `probe` is a fp.probe_float_environment() result to
    reuse (run here when None); `source` a provenance.source_fingerprint() result to reuse. The static parts (the
    interpreter, operating system and CPU, the library versions, a distribution's package hash) are read once per
    process; the thread pools, the BLAS build configuration, the CPU features, the memory cap and the thread
    variables on every call (a few milliseconds with threadpoolctl, about one without, on the release workstation)."""
    from . import __version__
    if probe is None:
        from .fp import probe_float_environment
        probe = probe_float_environment()
    st = _static_parts()
    libs: Dict[str, Optional[str]] = {key: _library_version(dist) for dist, key in LIBRARIES}
    libs["certify_ed"] = __version__
    libs["flint_c_library"] = _flint_c_library() if libs["python_flint"] is not None else None
    rec = {
        "schema": ENV_SCHEMA,
        "python": dict(st["python"]),
        "libraries": libs,
        "blas": _blas_record(),
        "numpy_cpu_features": _numpy_cpu_features(),
        "float_probe": {"standard_model_hypotheses_hold": bool(probe["standard_model_hypotheses_hold"]),
                        "checks": {k: bool(v) for k, v in sorted(probe.get("checks", {}).items())}},
        "cpu": dict(st["cpu"]),
        "memory_cap": _memory_cap_record(),
        "os": dict(st["os"]),
        "thread_settings": {v: os.environ.get(v) for v in THREAD_VARIABLES},
        "package": package_record(source),
    }
    rec = json.loads(canonical(rec))                    # sorted keys, JSON types only
    rec["capture_sha256"] = capture_sha256(rec)
    return rec


# ----------------------------------------------------------------------------------------------- comparison
# (path prefix, effect, reason); the first matching prefix decides; an unlisted path may change results
RULES = (
    ("schema", NO_CHANGE, "the version of the record format"),
    ("capture_sha256", NO_CHANGE, "summary hash of the record"),
    ("libraries.certify_ed", MAY_CHANGE, "the version of the certifying code"),
    ("libraries.numpy", MAY_CHANGE, "numerical library of the bounds, products and factorizations"),
    ("libraries.scipy", MAY_CHANGE, "numerical library of the bounds, products and factorizations"),
    ("libraries.python_flint", MAY_CHANGE, "exact and ball arithmetic (S6, exact counts, Arb references)"),
    ("libraries.flint_c_library", MAY_CHANGE, "exact and ball arithmetic (S6, exact counts, Arb references)"),
    ("libraries.mpmath", MAY_CHANGE, "multiprecision references"),
    ("libraries.quspin", MAY_CHANGE, "model construction on the QuSpin path"),
    ("libraries.h5py", NO_CHANGE, "file input and output only"),
    ("libraries.matplotlib", NO_CHANGE, "plots only"),
    ("libraries.jsonschema", NO_CHANGE, "schema validation only"),
    ("libraries.threadpoolctl", NO_CHANGE, "thread inspection only"),
    ("python.build", NO_CHANGE, "build stamp of the interpreter (version and compiler are compared)"),
    ("python.", MAY_CHANGE, "float operations and the math library of the interpreter"),
    ("blas.", MAY_CHANGE, "BLAS and LAPACK kernels, their summation order and thread count"),
    ("numpy_cpu_features", MAY_CHANGE, "the SIMD loops NumPy selects"),
    ("float_probe.", MAY_CHANGE, "the floating-point hypotheses of the bounds (a failed probe makes statements "
                                 "INCONCLUSIVE)"),
    ("cpu.logical_cpus", MAY_CHANGE, "core count: the default thread count of BLAS and OpenMP follows it, and the thread "
                                     "count fixes the summation order of products and dots"),
    ("cpu.", MAY_CHANGE, "kernel selection of BLAS and NumPy"),
    ("memory_cap.", MAY_CHANGE, "the memory gates decide which statements are NOT_CHECKED"),
    ("os.", MAY_CHANGE, "system math library and the memory-cap mechanism"),
    ("thread_settings.", MAY_CHANGE, "thread counts and CPU-feature switches of BLAS, OpenMP and NumPy"),
    ("package.hash", MAY_CHANGE, "the code that ran"),
    ("package.content_sha256", MAY_CHANGE, "the installed files of the package"),
    ("package.content_mismatches", MAY_CHANGE, "installed files that differ from the package's RECORD"),
    ("package.", NO_CHANGE, "how the code was installed (the package hash is compared)"),
)


def classify(path: str) -> Tuple[str, str]:
    """(effect, reason) of a difference at `path`: the first rule of RULES whose prefix matches (a prefix ending in
    '.' matches every path below it, any other prefix the key itself and what lies below it)."""
    for prefix, effect, why in RULES:
        if prefix.endswith("."):
            hit = path.startswith(prefix)
        else:
            hit = path == prefix or path.startswith(prefix + ".") or path.startswith(prefix + "[")
        if hit:
            return effect, why
    return MAY_CHANGE, "not classified (treated as one that may change results)"


def _flatten(x: Any, path: str = "", out: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    out = {} if out is None else out
    if isinstance(x, dict):
        for k in sorted(x):
            _flatten(x[k], f"{path}.{k}" if path else str(k), out)
    elif isinstance(x, list) and not all(isinstance(v, str) for v in x):
        for i, v in enumerate(x):
            _flatten(v, f"{path}[{i}]", out)
        if not x:
            out[path] = []
    else:
        out[path] = x
    return out


_ABSENT = "<absent>"


def _other_pool_in_one(path: str, a: dict, b: dict) -> bool:
    """Whether the pool named in `path` (blas.other_runtime.<pool>...) is in one of the two records only."""
    pool = path[len("blas.other_runtime."):].split(".")[0]

    def has(r):
        pools = (r.get("blas") or {}).get("other_runtime") if isinstance(r, dict) else None
        return isinstance(pools, dict) and pool in pools
    return has(a) != has(b)


def _thread_counts(record: dict) -> bool:
    """Whether a record carries the run-time thread count of every BLAS pool of NumPy and SciPy (threadpoolctl)."""
    pools = (record.get("blas") or {}).get("runtime") if isinstance(record, dict) else None
    return bool(pools) and all(isinstance(p, dict) and p.get("num_threads") is not None for p in pools)


def compare_environments(recorded: dict, current: dict, only_recorded: bool = False) -> List[Dict[str, Any]]:
    """Differences between two capture records: [{'path', 'recorded', 'current', 'effect', 'why'}] sorted by path.
    Lists of strings (CPU features) compare as sets and report the added and removed items. The package is compared
    by its hash: hashes of different kinds give one difference saying the code cannot be compared, and two archives
    whose installed package content is equal (content_sha256, the files of RECORD) differ harmlessly. A checkout with
    uncommitted changes in either record (package.source_dirty) may change results. With
    only_recorded, paths that the recorded document lacks are not reported (an older record)."""
    a, b = _flatten(recorded), _flatten(current)
    diffs: List[Dict[str, Any]] = []
    ka, kb = a.get("package.hash_kind"), b.get("package.hash_kind")
    same_content = a.get("package.content_sha256") is not None and \
        a.get("package.content_sha256") == b.get("package.content_sha256")
    for path in sorted(set(a) | set(b)):
        if path in ("capture_sha256", "package.hash_kind"):
            continue
        va, vb = a.get(path, _ABSENT), b.get(path, _ABSENT)
        if only_recorded and va is _ABSENT:
            continue
        if va == vb:
            continue
        effect, why = classify(path)
        if path == "package.hash" and ka != kb:
            why = (f"the code that ran: recorded as {ka}, here {kb}; hashes of different kinds cannot be compared")
        if path == "package.hash" and same_content:
            effect, why = NO_CHANGE, "another archive of the same package content (content_sha256 equal)"
        if path.startswith("blas.other_runtime.") and _other_pool_in_one(path, recorded, current):
            effect, why = NO_CHANGE, "a pool loaded in one process only (by another library, such as QuSpin's OpenMP)"
        if path == "blas.other_runtime" and (va is None or vb is None):
            effect, why = NO_CHANGE, "no thread inspection (threadpoolctl) in one record: its other pools are not known"
        if path == "cpu.logical_cpus" and _thread_counts(recorded) and _thread_counts(current):
            effect, why = NO_CHANGE, "core count (both records carry the thread counts of the BLAS pools, compared " \
                                     "under blas.runtime)"
        if isinstance(va, list) and isinstance(vb, list):
            added, removed = sorted(set(vb) - set(va)), sorted(set(va) - set(vb))
            if not added and not removed:
                continue
            why = f"{why} (added {added}, removed {removed})"
        diffs.append({"path": path, "recorded": va, "current": vb, "effect": effect, "why": why})
    da, db = a.get("package.source_dirty", _ABSENT), b.get("package.source_dirty", _ABSENT)
    if da is True or db is True:              # the source hash is that of the git index, not of the files that ran
        diffs = [d for d in diffs if d["path"] != "package.source_dirty"]
        diffs.append({"path": "package.source_dirty", "recorded": da, "current": db, "effect": MAY_CHANGE,
                      "why": "a checkout with uncommitted changes in computational files: the source hash is that of "
                             "the git index, so the code that ran cannot be compared"})
        diffs.sort(key=lambda d: d["path"])
    return diffs


def _legacy_capture(env: dict) -> Dict[str, Any]:
    """The fields of a pre-3.4 environment block mapped to capture paths (only those it records)."""
    rec: Dict[str, Any] = {}
    if "python" in env:
        rec.setdefault("python", {})["version"] = env["python"]
    libs = {k: env[k] for k in ("numpy", "scipy", "python_flint", "flint_c_library", "certify_ed") if k in env}
    if libs:
        rec["libraries"] = libs
    if "machine" in env:
        rec.setdefault("cpu", {})["machine"] = env["machine"]
        rec.setdefault("os", {})["machine"] = env["machine"]
    if env.get("source_hash"):
        rec["package"] = {"hash_kind": "source_hash", "hash": env["source_hash"]}
    return rec


def find_capture(document: dict) -> Tuple[Optional[dict], str]:
    """The capture record in a certificate body, a run manifest, an environment.json or a bare capture:
    (record, how it was found). A pre-3.4 environment block gives the fields it records ('legacy')."""
    if not isinstance(document, dict):
        return None, "not a JSON object"
    if document.get("schema") == ENV_SCHEMA:
        return document, "capture record"
    for env in (document.get("environment"), document.get("body", {}).get("environment")
                if isinstance(document.get("body"), dict) else None, document):
        if isinstance(env, dict) and isinstance(env.get("capture"), dict):
            return env["capture"], "environment.capture"
    env = document.get("environment") if isinstance(document.get("environment"), dict) else None
    if env is None and {"numpy", "scipy", "python"} <= set(document):
        env = document
    if env is not None:
        rec = _legacy_capture(env)
        failed = "capture" in env and env.get("capture") is None and env.get("capture_error") is not None
        if rec:
            return rec, ("capture failed" if failed else "legacy")
    return None, "no environment record"


def _capture_error(document: dict) -> Optional[str]:
    """capture_error of the environment block of a certificate body or a run manifest, if any."""
    if not isinstance(document, dict):
        return None
    env = document.get("environment") if isinstance(document.get("environment"), dict) else document
    return env.get("capture_error")


def check_environment(document: dict, current: Optional[dict] = None) -> Dict[str, Any]:
    """Compare the environment recorded in `document` (find_capture) with `current` (this process when None):
    {'found', 'recorded_sha256', 'current_sha256', 'differences', 'may_change', 'no_change', 'same'}."""
    rec, how = find_capture(document)
    cur = current if current is not None else capture_environment()
    if rec is None:
        return {"found": how, "recorded_sha256": None, "current_sha256": cur.get("capture_sha256"),
                "differences": [], "may_change": None, "no_change": None, "same": None}
    diffs = compare_environments(rec, cur, only_recorded=(how in ("legacy", "capture failed")))
    may = sum(1 for d in diffs if d["effect"] == MAY_CHANGE)
    out = {"found": how, "recorded_sha256": rec.get("capture_sha256"), "current_sha256": cur.get("capture_sha256"),
           "differences": diffs, "may_change": may, "no_change": len(diffs) - may, "same": not diffs}
    if how == "capture failed":
        out["capture_error"] = _capture_error(document)
    return out


def format_check_report(report: dict, source: str = "") -> str:
    """Text of check_environment's report, one difference per line, grouped by effect."""
    lines = [f"environment check{(' of ' + source) if source else ''}: recorded record {report['found']}"]
    if report["same"] is None:
        lines.append("result: nothing to compare (the file records no environment)")
        return "\n".join(lines)
    if report["found"] == "legacy":
        lines.append("  the file records no environment capture (written before 3.4.0); only the fields it records "
                     "are compared")
    if report["found"] == "capture failed":
        lines.append(f"  the capture failed when the file was written (capture_error: {report.get('capture_error')}); "
                     "only the mapped fields are compared")
    for effect in (MAY_CHANGE, NO_CHANGE):
        ds = [d for d in report["differences"] if d["effect"] == effect]
        if ds:
            lines.append(f"  {effect}:")
            for d in ds:
                lines.append(f"    {d['path']}: {json.dumps(d['recorded'])} -> {json.dumps(d['current'])} ({d['why']})")
    if report["same"]:
        lines.append("result: same environment" + (f" (capture sha256 {report['current_sha256']})"
                                                   if report["found"] not in ("legacy", "capture failed") else
                                                   " on the mapped fields"))
    else:
        lines.append(f"result: {report['may_change']} difference(s) that may change results, "
                     f"{report['no_change']} that do not")
    return "\n".join(lines)
