"""A pytest plugin that writes the records returned by the label, commutator and moment functions during a test run,
one JSON line per call: the test, the function, the call index and the leaves of the record (hashes, vectors and
times left out). With experiments/record_changes/compare_records.py it measures how records change between two
revisions (the changelog part of fix/numerics-3.4: main 8a60887 against 238c4aa, 21 test files).

Run from the root of each revision, with this directory on the path:

    CAPTURE_OUT=capture_main.jsonl PYTHONPATH=.:experiments/record_changes python -m pytest -q -p no:cacheprovider \
        -p capture_plugin tests/test_certify.py ...

The 21 files of the measurement: TEST_FILES below (round 16 added four files that exercise S1, EXTRA_FILES, and the
targets _builder_shift and check_model_fidelity).
"""
import json
import os
import pkgutil
import importlib
import sys

TEST_FILES = ["tests/test_apps_applications_next.py", "tests/test_certify.py", "tests/test_cluster_square.py",
              "tests/test_davis_kahan.py", "tests/test_duplicate_entries.py", "tests/test_e6_pins.py",
              "tests/test_input_unchanged.py", "tests/test_modulus_up.py", "tests/test_moments.py",
              "tests/test_nonfinite_bounds.py", "tests/test_nonfinite_followups.py", "tests/test_nonfinite_moduli.py",
              "tests/test_s4_quantum_numbers_fp.py", "tests/test_single_precision.py", "tests/test_small_followups.py",
              "tests/test_spectral_bounds.py", "tests/test_spectral_entry_checks.py", "tests/test_total_spin.py",
              "tests/test_underflow_observations.py", "tests/test_c12_labels_fp.py", "tests/test_exact_dot_range.py"]
EXTRA_FILES = ["tests/test_backlog_proofs.py", "tests/test_fix_3_1_1.py", "tests/test_matrixfree.py",
               "tests/test_gaps_from_mutation_2.py"]
TARGETS = [("certify_ed.eigenspace", "certify_quantum_numbers"),
           ("certify_ed.davis_kahan", "approximate_symmetry_label"),
           ("certify_ed.davis_kahan", "commutator_bound"),
           ("certify_ed.moments", "certified_moments"),
           ("certify_ed.moments", "moments_from_certificate"),
           ("certify_ed.spectral_bounds", "certified_chebyshev_moments"),
           ("certify_ed.spectral_bounds", "spectral_bounds_from_certificate"),
           # round 16 of the review (the model shift in any range): the builder shift and the S1 statement
           ("certify_ed.certify", "_builder_shift"),
           ("certify_ed.certify", "check_model_fidelity")]
SKIP_KEYS = ("sha256", "hash", "vectors", "seconds", "elapsed", "time")
_OUT = None
_COUNT = {}


def _leaves(obj, path, out, depth=0):
    if depth > 12:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if any(s in str(k) for s in SKIP_KEYS):
                continue
            _leaves(v, f"{path}/{k}", out, depth + 1)
    elif isinstance(obj, (list, tuple)):
        if len(obj) > 400:
            out[path] = f"<list {len(obj)}>"
            return
        for i, v in enumerate(obj):
            _leaves(v, f"{path}[{i}]", out, depth + 1)
    elif isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        out[path] = obj if not isinstance(obj, str) else obj[:300]
    elif isinstance(obj, float):
        out[path] = repr(obj)
    else:
        try:
            import numpy as np
            if isinstance(obj, np.generic):
                out[path] = repr(obj.item())
            elif isinstance(obj, np.ndarray):
                out[path] = f"<array {obj.shape}>" if obj.size > 400 else [repr(x) for x in obj.ravel().tolist()]
            else:
                out[path] = f"<{type(obj).__name__}>"
        except Exception:
            out[path] = f"<{type(obj).__name__}>"


def _wrap(name, fn):
    def wrapper(*a, **k):
        res = fn(*a, **k)
        try:
            test = os.environ.get("PYTEST_CURRENT_TEST", "?").rsplit(" ", 1)[0]
            key = (test, name)
            _COUNT[key] = _COUNT.get(key, 0) + 1
            leaves = {}
            _leaves(res, "", leaves)
            _OUT.write(json.dumps({"test": test, "func": name, "i": _COUNT[key], "leaves": leaves}) + "\n")
            _OUT.flush()
        except Exception as ex:                                          # never change the behaviour
            _OUT.write(json.dumps({"test": "?", "func": name, "error": repr(ex)}) + "\n")
        return res
    wrapper.__wrapped__ = fn
    wrapper.__name__ = fn.__name__
    wrapper.__doc__ = fn.__doc__
    return wrapper


def pytest_configure(config):
    global _OUT
    _OUT = open(os.environ["CAPTURE_OUT"], "w", encoding="utf-8")
    import certify_ed
    for m in pkgutil.walk_packages(certify_ed.__path__, "certify_ed."):
        try:
            importlib.import_module(m.name)
        except Exception:
            pass
    for modname, fname in TARGETS:
        mod = importlib.import_module(modname)
        orig = getattr(mod, fname)
        w = _wrap(fname, orig)
        for mname, mm in list(sys.modules.items()):
            if not mname.startswith("certify_ed") or mm is None:
                continue
            for attr, val in list(vars(mm).items()):
                if val is orig:
                    setattr(mm, attr, w)
