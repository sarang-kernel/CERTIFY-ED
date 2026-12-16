"""Environment capture in every certificate and `certify-ed env --check` (roadmap H-06), and the package hash in the
certificate record (roadmap B-09): certify_ed/envcapture.py."""
import base64
import copy
import hashlib
import json
import os
import subprocess
import sys
import zipfile

import numpy as np
import pytest
import scipy.linalg as la

import certify_ed as ce
from certify_ed import envcapture as E
from certify_ed.certificate_v2 import Certificate
from certify_ed.cli import main

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module", autouse=True)
def _clean_checkout():
    """The source fingerprint of this checkout as if its working tree were clean: the tests compare records of the same
    checkout, and a mutation run leaves a file changed while they run (package.source_dirty may change results;
    test_a_dirty_checkout_may_change_results covers that rule)."""
    from certify_ed import cli, provenance
    real = provenance.source_fingerprint

    def clean(root=None):
        fp = dict(real(root))
        if fp.get("source_dirty") is not None:
            fp["source_dirty"] = False
        return fp
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(provenance, "source_fingerprint", clean)
        mp.setattr(cli, "source_fingerprint", clean)
        yield


@pytest.fixture(scope="module")
def cert():
    spec = ce.heisenberg_chain(6)
    H = ce.build_bitwise(spec)
    w, V = la.eigh(H.toarray())
    return ce.certify(ce.Claim(w[:2], V[:, :2], operator=H, kind="lowest"), spec)


def _saved(cert, tmp_path, name="c", edit=None):
    """Save a copy of the certificate, after edit(body) when given (the body hash is recomputed by save)."""
    body = copy.deepcopy(cert.body)
    body.pop("integrity", None)
    if edit is not None:
        edit(body)
    return Certificate(body, dict(cert.arrays)).save(str(tmp_path / name))


# ---------------------------------------------------------------------------------------- the record
def test_capture_is_deterministic_and_hashed():
    a, b = E.capture_environment(), E.capture_environment()
    assert a == b
    assert a["schema"] == E.ENV_SCHEMA
    assert a["capture_sha256"] == E.capture_sha256(a)
    assert E.capture_sha256({**a, "capture_sha256": "x"}) == a["capture_sha256"]     # the key itself is left out
    assert json.loads(E.canonical(a)) == a                                            # JSON types only
    changed = copy.deepcopy(a)
    changed["libraries"]["numpy"] = "0.0"
    assert E.capture_sha256(changed) != a["capture_sha256"]                           # negative control


def test_capture_holds_no_clock_memory_in_use_or_path():
    a = E.capture_environment()
    flat = E._flatten(a)
    for path, v in flat.items():
        last = path.split(".")[-1]
        assert not any(t in last for t in ("utc", "seconds", "in_use", "headroom", "filepath", "date")), path
        if isinstance(v, str):
            assert ROOT not in v and os.getcwd() not in v and os.path.expanduser("~") not in v, (path, v)
    assert set(a["memory_cap"]) == {"platform_mechanism", "active", "mechanism", "cap_mb"}
    assert a["memory_cap"]["platform_mechanism"] == ("job object" if sys.platform == "win32" else "RLIMIT_AS")
    assert set(a["thread_settings"]) == set(E.THREAD_VARIABLES)
    assert a["libraries"]["certify_ed"] == ce.__version__
    assert a["libraries"]["numpy"] == np.__version__
    assert a["float_probe"]["standard_model_hypotheses_hold"] is True


def test_thread_variables_and_memory_cap_are_read_each_time(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    assert E.capture_environment()["thread_settings"]["OMP_NUM_THREADS"] == "7"
    import certify_ed.cost as cost
    monkeypatch.setattr(cost, "process_memory_cap", lambda: {"mechanism": "RLIMIT_AS", "cap_mb": 512.0,
                                                             "in_use_mb": 100.0, "headroom_mb": 412.0})
    cap = E.capture_environment()["memory_cap"]
    assert cap["active"] is True and cap["cap_mb"] == 512.0 and cap["mechanism"] == "RLIMIT_AS"


def test_certificate_carries_capture_and_package_hash(cert):
    env = cert.body["environment"]
    cap = env["capture"]
    assert cap["schema"] == E.ENV_SCHEMA and cap["capture_sha256"] == E.capture_sha256(cap)
    probe = cert.body["arithmetic"]["runtime_probe"]
    assert cap["float_probe"]["checks"] == probe["checks"]                       # the certification's own probe
    # run from this checkout: the package hash is the computational source hash; a copy of the files without git (the
    # copies of the E6 mutation run) has no source hash, and then no package hash is claimed
    assert cap["package"]["installed_as"] in ("checkout", "editable")
    if env["source_hash"] is None:
        assert env["package_hash"] == {"kind": None, "value": None}
    else:
        assert env["package_hash"] == {"kind": "source_hash", "value": env["source_hash"]}
    assert env["distribution_sha256"] is None
    cur = E.capture_environment()
    diffs = E.compare_environments(cap, cur)
    assert [d for d in diffs if d["effect"] == E.MAY_CHANGE] == []


def test_certificate_with_capture_conforms_to_the_schema(cert, tmp_path):
    pytest.importorskip("jsonschema")
    from certify_ed.schema import SchemaValidationError, validate_certificate_body
    path = _saved(cert, tmp_path)
    body = json.load(open(path))
    validate_certificate_body(body, require=True)
    for bad in ({"package_hash": {"kind": "md5", "value": "x"}},
                {"capture": {**body["environment"]["capture"], "schema": "certify-ed/environment/0.9"}},
                {"capture": {**body["environment"]["capture"],
                             "memory_cap": {"platform_mechanism": "cgroup", "active": False, "mechanism": None,
                                            "cap_mb": None}}},
                {"capture": {k: v for k, v in body["environment"]["capture"].items() if k != "package"}}):
        b = copy.deepcopy(body)
        b["environment"].update(bad)
        with pytest.raises(SchemaValidationError):
            validate_certificate_body(b, require=True)
    b = copy.deepcopy(body)                       # a capture that failed: null plus the error text
    b["environment"]["capture"] = None
    b["environment"]["capture_error"] = "RuntimeError: x"
    validate_certificate_body(b, require=True)


def test_schema_names_are_the_writers():
    from certify_ed import schema
    assert schema.ENV_SCHEMA_ID == E.ENV_SCHEMA
    assert schema.PACKAGE_HASH_KINDS == E.HASH_KINDS and schema.PACKAGE_INSTALLED_AS == E.INSTALLED_AS
    req = schema.ENVIRONMENT_CAPTURE["required"]
    assert sorted(req) == sorted(E.capture_environment())                 # every key of the record is required


def test_a_failing_capture_leaves_a_valid_certificate(monkeypatch):
    def boom(**kw):
        raise RuntimeError("no capture here")
    monkeypatch.setattr(E, "capture_environment", boom)
    from certify_ed.certificate_v2 import environment_record
    env = environment_record()
    assert env["capture"] is None and env["capture_error"] == "RuntimeError"         # the type, not the message
    assert env["package_hash"]["value"] == env["source_hash"]


# ---------------------------------------------------------------------------------------- comparison
@pytest.mark.parametrize("path,value,effect", [
    ("libraries.numpy", "9.9.9", E.MAY_CHANGE),
    ("libraries.scipy", "0.1", E.MAY_CHANGE),
    ("libraries.python_flint", None, E.MAY_CHANGE),
    ("libraries.h5py", "0.0", E.NO_CHANGE),
    ("libraries.matplotlib", None, E.NO_CHANGE),
    ("libraries.somelib", "1.0", E.MAY_CHANGE),                     # an unlisted library may change results
    ("package.content_sha256", "f" * 64, E.MAY_CHANGE),
    ("package.content_mismatches", 3, E.MAY_CHANGE),
    ("python.version", "3.99.0", E.MAY_CHANGE),
    ("python.build", "other build", E.NO_CHANGE),
    ("cpu.model", "another CPU", E.MAY_CHANGE),
    ("memory_cap.cap_mb", 1.0, E.MAY_CHANGE),
    ("memory_cap.mechanism", "RLIMIT_AS", E.MAY_CHANGE),
    ("os.release", "0", E.MAY_CHANGE),
    ("thread_settings.OMP_NUM_THREADS", "64", E.MAY_CHANGE),
    ("float_probe.checks.ties_to_even", False, E.MAY_CHANGE),
    ("package.hash", "0" * 16, E.MAY_CHANGE),
    ("package.installed_as", "unknown", E.NO_CHANGE),
    ("blas.numpy_build.blas.version", "0.0.1", E.MAY_CHANGE),
])
def test_each_difference_is_classified(path, value, effect):
    a = E.capture_environment()
    b = copy.deepcopy(a)
    keys = path.split(".")
    d = b
    for k in keys[:-1]:
        d = d.get(k) if isinstance(d, dict) else None
        if d is None:                                # e.g. no build configuration in NumPy < 1.25
            pytest.skip(f"{path} is not part of the record here")
    if d.get(keys[-1]) == value:                     # a library that is absent here: install one instead
        value = "9.9.9"
    d[keys[-1]] = value
    diffs = E.compare_environments(a, b)
    assert [(x["path"], x["effect"]) for x in diffs] == [(path, effect)], diffs
    assert E.compare_environments(a, copy.deepcopy(a)) == []


def test_cpu_features_compare_as_sets_and_unknown_paths_may_change():
    a = {"numpy_cpu_features": ["AVX", "AVX2", "SSE2"], "new_section": {"x": 1}}
    b = {"numpy_cpu_features": ["SSE2", "AVX"], "new_section": {"x": 2}}
    diffs = {d["path"]: d for d in E.compare_environments(a, b)}
    assert "removed ['AVX2']" in diffs["numpy_cpu_features"]["why"]
    assert diffs["numpy_cpu_features"]["effect"] == E.MAY_CHANGE
    assert diffs["new_section.x"]["effect"] == E.MAY_CHANGE and "not classified" in diffs["new_section.x"]["why"]
    assert E.compare_environments({"numpy_cpu_features": ["A", "B"]}, {"numpy_cpu_features": ["B", "A"]}) == []


def test_package_hashes_of_different_kinds_are_not_compared_as_equal():
    a = {"package": {"hash_kind": "source_hash", "hash": "abc", "installed_as": "checkout"}}
    b = {"package": {"hash_kind": "content_sha256", "hash": "abc", "installed_as": "distribution"}}
    diffs = {d["path"]: d for d in E.compare_environments(a, b)}
    assert "package.hash" not in diffs or diffs["package.hash"]["effect"] == E.MAY_CHANGE
    b["package"]["hash"] = "def"
    diffs = {d["path"]: d for d in E.compare_environments(a, b)}
    assert diffs["package.hash"]["effect"] == E.MAY_CHANGE and "different kinds" in diffs["package.hash"]["why"]
    assert diffs["package.installed_as"]["effect"] == E.NO_CHANGE


def test_find_capture_in_documents():
    cap = E.capture_environment()
    assert E.find_capture(cap) == (cap, "capture record")
    assert E.find_capture({"environment": {"capture": cap}})[1] == "environment.capture"
    assert E.find_capture({"capture": cap, "numpy": "x"})[1] == "environment.capture"      # a run manifest's env
    rec, how = E.find_capture({"environment": {"python": "3.11.0", "numpy": "2.4.4", "scipy": "1.17.1",
                                               "source_hash": "abc"}})
    assert how == "legacy" and rec["libraries"] == {"numpy": "2.4.4", "scipy": "1.17.1"}
    assert rec["package"] == {"hash_kind": "source_hash", "hash": "abc"}
    assert E.find_capture({"statements": []}) == (None, "no environment record")


# ---------------------------------------------------------------------------------------- the command
def test_env_check_same_environment(cert, tmp_path, capsys):
    path = _saved(cert, tmp_path)
    assert main(["env", "--check", path]) == 0
    out = capsys.readouterr().out
    assert "certificate body hash: ok" in out and "may change results:" not in out


def test_env_check_reports_a_difference_that_may_change_results(cert, tmp_path, capsys):
    def edit(body):
        body["environment"]["capture"]["libraries"]["numpy"] = "1.0.0"
        body["environment"]["capture"]["libraries"]["h5py"] = "0.1"
    path = _saved(cert, tmp_path, edit=edit)
    assert main(["env", "--check", path]) == 1
    out = capsys.readouterr().out
    assert "libraries.numpy: \"1.0.0\" ->" in out and "may change results:" in out
    assert "libraries.h5py" in out and "does not change results:" in out
    assert main(["env", "--check", path, "--json"]) == 1
    rep = json.loads(capsys.readouterr().out)
    assert rep["may_change"] == 1 and rep["no_change"] == 1 and rep["body_hash_ok"] is True


def test_env_check_only_harmless_differences_exits_zero(cert, tmp_path, capsys):
    def edit(body):
        body["environment"]["capture"]["python"]["build"] = "another build"
    path = _saved(cert, tmp_path, edit=edit)
    assert main(["env", "--check", path]) == 0
    assert "python.build" in capsys.readouterr().out


def test_env_check_refuses_a_tampered_or_empty_file(cert, tmp_path, capsys):
    path = _saved(cert, tmp_path)
    body = json.load(open(path))
    body["environment"]["capture"]["libraries"]["numpy"] = "1.0.0"           # changed without a new body hash
    with open(path, "w") as f:
        json.dump(body, f)
    assert main(["env", "--check", path]) == 2
    assert "MISMATCH" in capsys.readouterr().out
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"statements": []}))
    assert main(["env", "--check", str(empty)]) == 2
    assert main(["env", "--check", str(tmp_path / "missing.json")]) == 2


def test_env_check_of_a_certificate_without_capture(cert, tmp_path, capsys):
    def legacy(body):
        for k in ("capture", "package_hash"):
            body["environment"].pop(k)
    path = _saved(cert, tmp_path, "old", edit=legacy)
    assert main(["env", "--check", path]) == 0
    assert "written before 3.4.0" in capsys.readouterr().out

    def legacy_other_numpy(body):
        legacy(body)
        body["environment"]["numpy"] = "1.0.0"
    path = _saved(cert, tmp_path, "old2", edit=legacy_other_numpy)
    assert main(["env", "--check", path]) == 1


def test_env_record_and_manifest(tmp_path, capsys):
    assert main(["env", "--record"]) == 0
    rec = json.loads(capsys.readouterr().out)
    assert rec["schema"] == E.ENV_SCHEMA and rec["capture_sha256"] == E.capture_sha256(rec)
    (tmp_path / "cap.json").write_text(json.dumps(rec))
    assert main(["env", "--check", str(tmp_path / "cap.json")]) == 0
    from certify_ed.cli import environment
    man = {"environment": environment(), "steps": {}}
    (tmp_path / "manifest.json").write_text(json.dumps(man, default=str))
    assert main(["env", "--check", str(tmp_path / "manifest.json")]) == 0


# ---------------------------------------------------------------------------------------- package hash (B-09)
def _b64(data):
    return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def _package_files():
    pkg = os.path.join(ROOT, "certify_ed")
    out = []
    for d, dirs, files in os.walk(pkg):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        for f in sorted(files):
            if f.endswith(".py"):
                full = os.path.join(d, f)
                with open(full, "rb") as fh:
                    out.append((os.path.relpath(full, ROOT).replace(os.sep, "/"), fh.read()))
    return out


def _wheel(tmp_path, files, bad_digest=None):
    """A wheel built the way a backend lays it out: the package files, METADATA, WHEEL and a RECORD of digests."""
    di = f"certify_ed-{ce.__version__}.dist-info"
    meta = f"Metadata-Version: 2.1\nName: certify-ed\nVersion: {ce.__version__}\n".encode()
    wheel = b"Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    items = files + [(f"{di}/METADATA", meta), (f"{di}/WHEEL", wheel)]
    rows = [f"{p},sha256={_b64(b) if p != bad_digest else _b64(b'other')},{len(b)}" for p, b in items]
    rows.append(f"{di}/RECORD,,")
    path = tmp_path / f"certify_ed-{ce.__version__}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as z:
        for p, b in items:
            z.writestr(p, b)
        z.writestr(f"{di}/RECORD", "\n".join(rows) + "\n")
    return str(path), di


def test_content_hash_of_a_wheel_and_a_bad_record(tmp_path):
    files = _package_files()
    path, _ = _wheel(tmp_path, files)
    w = E.content_sha256_of_wheel(path)
    assert w["files"] == len(files) and w["record_mismatches"] == []
    assert w["content_sha256"] == E.content_sha256_from_files(files)["content_sha256"]
    one = sorted(files)[0][0]
    (tmp_path / "b").mkdir()
    bad, _ = _wheel(tmp_path / "b", files, bad_digest=one)
    assert E.content_sha256_of_wheel(bad)["record_mismatches"] == [one]
    changed = [(p, b + b"\n" if p == one else b) for p, b in files]
    assert E.content_sha256_from_files(changed)["content_sha256"] != w["content_sha256"]
    pyc = files + [("certify_ed/__pycache__/x.cpython-311.pyc", b"\0")]
    assert E.content_sha256_from_files(pyc) == E.content_sha256_from_files(files)      # byte code is not content


_PROBE = """
import json, certify_ed as ce, scipy.linalg as la
from certify_ed import envcapture as E
spec = ce.heisenberg_chain(4); H = ce.build_bitwise(spec); w, V = la.eigh(H.toarray())
c = ce.certify(ce.Claim(w[:1], V[:, :1], operator=H, kind="lowest"), spec)
env = c.body["environment"]
print(json.dumps({"record": E.package_record(), "cert_hash": env["package_hash"],
                  "cert_dist": env["distribution_sha256"], "file": ce.__file__}))
"""


def _run_installed(site):
    env = dict(os.environ, PYTHONPATH=str(site), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    p = subprocess.run([sys.executable, "-c", _PROBE], cwd=str(site), env=env, capture_output=True, text=True,
                       timeout=600)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


def test_installed_distribution_records_archive_and_content_hash(tmp_path):
    files = _package_files()
    whl, di = _wheel(tmp_path, files)
    with open(whl, "rb") as f:
        wsha = hashlib.sha256(f.read()).hexdigest()
    site = tmp_path / "site"
    with zipfile.ZipFile(whl) as z:                      # what an installer does with a wheel
        z.extractall(site)
    (site / di / "direct_url.json").write_text(json.dumps(
        {"url": "file:///somewhere/" + os.path.basename(whl), "archive_info": {"hashes": {"sha256": wsha}}}))
    r = _run_installed(site)
    rec = r["record"]
    assert os.path.realpath(os.path.dirname(r["file"])) == os.path.realpath(site / "certify_ed")
    assert rec["installed_as"] == "distribution" and rec["archive"] == os.path.basename(whl)
    assert rec["archive_sha256"] == wsha and rec["hash_kind"] == "archive_sha256" and rec["hash"] == wsha
    assert rec["content_sha256"] == E.content_sha256_of_wheel(whl)["content_sha256"]
    assert rec["content_files"] == len(files) and rec["content_mismatches"] == 0
    assert r["cert_hash"] == {"kind": "archive_sha256", "value": wsha} and r["cert_dist"] == wsha
    # a file changed after the install: the hash names the files on disk, the archive stays recorded
    target = site / "certify_ed" / "presets.py"
    target.write_bytes(target.read_bytes() + b"\n# changed\n")
    r = _run_installed(site)
    rec = r["record"]
    assert rec["hash_kind"] == "content_sha256" and rec["hash"] == rec["content_sha256"] != wsha
    assert rec["archive_sha256"] == wsha and rec["content_mismatches"] == 1
    assert r["cert_hash"]["kind"] == "content_sha256" and r["cert_dist"] == wsha
    # installed from an index (no direct_url.json): the content hash
    os.remove(site / di / "direct_url.json")
    rec = _run_installed(site)["record"]
    assert rec["hash_kind"] == "content_sha256" and rec["archive_sha256"] is None
    assert rec["content_mismatches"] == 1
    assert rec["content_sha256"] != E.content_sha256_of_wheel(whl)["content_sha256"]


def test_two_archives_of_the_same_content_are_the_same_code():
    """A wheel rebuilt from the sdist has another archive hash but the same installed files (B-09)."""
    base = {"package": {"hash_kind": "archive_sha256", "hash": "a" * 64, "archive_sha256": "a" * 64,
                        "content_sha256": "c" * 64}}
    other = copy.deepcopy(base)
    other["package"].update(hash="b" * 64, archive_sha256="b" * 64)
    d = {x["path"]: x["effect"] for x in E.compare_environments(base, other)}
    assert d == {"package.hash": E.NO_CHANGE, "package.archive_sha256": E.NO_CHANGE}
    other["package"]["content_sha256"] = "d" * 64
    d = {x["path"]: x["effect"] for x in E.compare_environments(base, other)}
    assert d["package.hash"] == E.MAY_CHANGE


def test_changed_installed_files_with_the_same_archive_may_change():
    """The archive hash comes from direct_url.json, not from the files on disk; the content hash shows the change."""
    base = {"package": {"hash_kind": "archive_sha256", "hash": "a" * 64, "archive_sha256": "a" * 64,
                        "content_sha256": "b" * 64, "content_mismatches": 0}}
    edited = copy.deepcopy(base)
    edited["package"].update(content_sha256="c" * 64, content_mismatches=3)
    d = {x["path"]: x["effect"] for x in E.compare_environments(base, edited)}
    assert d == {"package.content_sha256": E.MAY_CHANGE, "package.content_mismatches": E.MAY_CHANGE}


def test_core_count_may_change_unless_both_records_carry_thread_counts():
    pools = [{"internal_api": "openblas", "num_threads": 8}]
    a = {"cpu": {"logical_cpus": 8}, "blas": {"runtime": None}}
    b = copy.deepcopy(a)
    b["cpu"]["logical_cpus"] = 16
    assert [(x["path"], x["effect"]) for x in E.compare_environments(a, b)] == [("cpu.logical_cpus", E.MAY_CHANGE)]
    a["blas"]["runtime"] = b["blas"]["runtime"] = pools
    assert [(x["path"], x["effect"]) for x in E.compare_environments(a, b)] == [("cpu.logical_cpus", E.NO_CHANGE)]
    b["blas"]["runtime"] = [{"internal_api": "openblas", "num_threads": None}]
    d = {x["path"]: x["effect"] for x in E.compare_environments(a, b)}
    assert d["cpu.logical_cpus"] == E.MAY_CHANGE


# ---------------------------------------------------------------------------------------- import history (A F36-9)
def _sub_env():
    env = dict(os.environ)
    env["PYTHONPATH"] = ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def _run_json(args):
    p = subprocess.run([sys.executable, *args], cwd=ROOT, env=_sub_env(), capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout[p.stdout.index("{"):])


_CERT_CAPTURE = ("import json, numpy as np, certify_ed as ce\n"
                 "spec = ce.heisenberg_chain(6)\n"
                 "H = ce.build_bitwise(spec)\n"
                 "w, V = np.linalg.eigh(H.toarray())\n"
                 "c = ce.certify(ce.Claim(w[:2], V[:, :2], operator=H, kind='lowest'), spec)\n"
                 "print(json.dumps(c.body['environment']['capture']))\n")


def test_env_record_equals_the_capture_of_a_certificate_made_in_another_process():
    recorded = _run_json(["-m", "certify_ed.cli", "env", "--record"])
    in_certificate = _run_json(["-c", _CERT_CAPTURE])
    assert recorded == in_certificate
    assert recorded["capture_sha256"] == in_certificate["capture_sha256"] == E.capture_sha256(recorded)


def _clean(rec):
    """The record with package.source_dirty false: the tests compare records of this checkout, whose working tree may
    hold uncommitted changes while they run (a mutation run), which the rule of source_dirty rates as may-change."""
    rec = copy.deepcopy(rec)
    rec["package"]["source_dirty"] = False
    return rec


def test_a_library_imported_between_two_captures_changes_nothing_that_matters():
    """C F36-9: one process, a capture, then a library with its own pools (QuSpin's dependencies load OpenMP), then a
    second capture: the BLAS pools agree and every difference is a pool loaded in one capture only."""
    pytest.importorskip("quspin")
    pytest.importorskip("threadpoolctl")
    both = _run_json(["-c", "import json, certify_ed.envcapture as E; a = E.capture_environment(); import quspin; "
                            "b = E.capture_environment(); print(json.dumps({'a': a, 'b': b}))"])
    a, b = _clean(both["a"]), _clean(both["b"])
    assert a["blas"]["runtime"] == b["blas"]["runtime"]
    diffs = E.compare_environments(a, b)
    assert all(d["effect"] == E.NO_CHANGE for d in diffs), diffs
    assert all(d["path"].startswith("blas.other_runtime.") for d in diffs)


def test_a_process_that_loaded_other_pools_differs_only_harmlessly():
    pytest.importorskip("quspin")
    pytest.importorskip("threadpoolctl")
    plain = _run_json(["-c", "import json, certify_ed.envcapture as E; print(json.dumps(E.capture_environment()))"])
    loaded = _run_json(["-c", "import quspin, json, certify_ed.envcapture as E; "
                              "print(json.dumps(E.capture_environment()))"])
    assert plain["blas"]["runtime"] == loaded["blas"]["runtime"]
    diffs = E.compare_environments(_clean(plain), _clean(loaded))
    assert all(d["effect"] == E.NO_CHANGE for d in diffs), diffs
    assert all(d["path"].startswith("blas.other_runtime.") for d in diffs)


def test_runtime_pools_keep_the_blas_of_numpy_and_scipy_and_key_the_others():
    dirs = [os.path.normcase(os.path.abspath(os.path.join("site", "numpy"))),
            os.path.normcase(os.path.abspath(os.path.join("site", "numpy.libs")))]
    own = {"user_api": "blas", "internal_api": "openblas", "prefix": "libopenblas", "version": "0.3", "num_threads": 4,
           "filepath": os.path.join("site", "numpy.libs", "libopenblas.dll")}
    other = dict(own, prefix="mkl_rt", internal_api="mkl", filepath=os.path.join("elsewhere", "mkl_rt.dll"))
    omp = {"user_api": "openmp", "internal_api": "openmp", "prefix": "libomp", "num_threads": 4,
           "filepath": os.path.join("elsewhere", "libomp.dll")}
    dotted = dict(omp, prefix="libgomp.1", filepath=os.path.join("elsewhere", "libgomp.1.so"))
    blas, others = E._runtime_pools([other, own, omp, dict(omp), dotted], dirs)
    assert [p["prefix"] for p in blas] == ["libopenblas"] and all("filepath" not in p for p in blas)
    assert sorted(others) == ["blas:mkl_rt", "openmp:libgomp_1", "openmp:libomp", "openmp:libomp_2"]
    one = E.compare_environments({"blas": {"other_runtime": {}}}, {"blas": {"other_runtime": others}})
    assert one and all(d["effect"] == E.NO_CHANGE for d in one)             # a key with a dot would split the path
    assert others["openmp:libomp"]["num_threads"] == 4
    blas, others = E._runtime_pools([other], dirs)          # a shared BLAS outside the packages counts as theirs
    assert [p["prefix"] for p in blas] == ["mkl_rt"] and others == {}
    sibling = dict(own, prefix="libextra", filepath=os.path.join("site", "numpy_extra", "libextra.dll"))
    blas, others = E._runtime_pools([sibling, own, other], dirs)        # numpy_extra is not numpy's folder
    assert [p["prefix"] for p in blas] == ["libopenblas"] and sorted(others) == ["blas:libextra", "blas:mkl_rt"]


def test_package_dirs_are_the_numpy_and_scipy_folders_and_their_bundled_libraries():
    import numpy
    import scipy
    dirs = E._package_dirs()
    for mod in (numpy, scipy):
        d = os.path.normcase(os.path.dirname(os.path.abspath(mod.__file__)))
        assert d in dirs and d + ".libs" in dirs              # the wheels bundle their BLAS in numpy.libs, scipy.libs
    nd = os.path.dirname(os.path.abspath(numpy.__file__))
    bundled = {"user_api": "blas", "internal_api": "openblas", "prefix": "libscipy_openblas", "version": "0.3",
               "num_threads": 1, "filepath": os.path.join(nd + ".libs", "libscipy_openblas.so")}
    foreign = dict(bundled, prefix="libopenblas", filepath=os.path.join(os.sep, "opt", "lib", "libopenblas.so"))
    blas, others = E._runtime_pools([foreign, bundled], dirs)
    assert [p["prefix"] for p in blas] == ["libscipy_openblas"] and list(others) == ["blas:libopenblas"]


def test_pools_in_one_record_only_do_not_change_results_but_their_entries_do():
    pool = {"internal_api": "openmp", "num_threads": 4}
    a = {"blas": {"runtime": [], "other_runtime": {}}}
    b = {"blas": {"runtime": [], "other_runtime": {"openmp:libomp": pool}}}
    assert {d["effect"] for d in E.compare_environments(a, b)} == {E.NO_CHANGE}
    c = copy.deepcopy(b)
    c["blas"]["other_runtime"]["openmp:libomp"]["num_threads"] = 8
    d = {x["path"]: x["effect"] for x in E.compare_environments(b, c)}
    assert d == {"blas.other_runtime.openmp:libomp.num_threads": E.MAY_CHANGE}


# ---------------------------------------------------------------------------------------- L-W8-1
def _fake_threadpoolctl(monkeypatch, entries):
    import types
    mod = types.ModuleType("threadpoolctl")
    mod.threadpool_info = lambda: [dict(e) for e in entries]
    monkeypatch.setitem(sys.modules, "threadpoolctl", mod)


def test_pool_values_that_are_not_json_scalars_are_written_as_null(monkeypatch):
    def fmm_version():
        return "1.0"
    _fake_threadpoolctl(monkeypatch, [
        {"user_api": "scipy", "internal_api": "scipy_mmio", "prefix": "_fmm_core", "version": fmm_version,
         "num_threads": 1, "filepath": "x"},
        {"user_api": "openmp", "internal_api": "openmp", "prefix": "libomp", "version": float("nan"),
         "num_threads": 2, "filepath": "y"}])
    from certify_ed.certificate_v2 import environment_record
    env = environment_record()
    text = json.dumps(env, allow_nan=False)                   # raised 'function is not JSON serializable' before
    assert "fmm_version" not in text and " at 0x" not in text
    mmio = next(p for p in env["blas"] if p["internal_api"] == "scipy_mmio")
    assert mmio["version"] is None and mmio["num_threads"] == 1
    other = env["capture"]["blas"]["other_runtime"]
    assert other["scipy:_fmm_core"]["version"] is None and other["openmp:libomp"]["version"] is None
    assert E.json_scalar(3) == 3 and E.json_scalar("a") == "a" and E.json_scalar(True) is True
    assert E.json_scalar(float("inf")) is None and E.json_scalar(object()) is None


def test_a_certificate_after_the_matrix_market_reader(tmp_path):
    pytest.importorskip("threadpoolctl")
    import scipy.io
    import scipy.sparse as sp
    p = str(tmp_path / "a.mtx")
    scipy.io.mmwrite(p, sp.identity(3, format="coo"))
    scipy.io.mmread(p)                                         # registers SciPy's mmio controller in threadpoolctl
    spec = ce.heisenberg_chain(4)
    H = ce.build_bitwise(spec)
    w, V = la.eigh(H.toarray())
    c = ce.certify(ce.Claim(w[:2], V[:, :2], operator=H, kind="lowest"), spec)
    Certificate.load(c.save(str(tmp_path / "c")))
    json.dumps(c.body, allow_nan=False)


# ---------------------------------------------------------------------------------------- source_dirty (C F36-10)
def test_a_dirty_checkout_may_change_results():
    base = {"package": {"hash_kind": "source_hash", "hash": "s" * 16, "source_hash": "s" * 16, "source_dirty": False}}
    dirty = copy.deepcopy(base)
    dirty["package"]["source_dirty"] = True
    for a, b in ((base, dirty), (dirty, base), (dirty, dirty)):
        d = {x["path"]: x["effect"] for x in E.compare_environments(a, b)}
        assert d == {"package.source_dirty": E.MAY_CHANGE}, (a, b, d)
    assert E.compare_environments(base, copy.deepcopy(base)) == []


# ---------------------------------------------------------------------------------------- a failed capture (A F36-10)
def test_check_of_a_certificate_whose_capture_failed_names_the_error(cert, tmp_path, capsys):
    def edit(body):
        body["environment"]["capture"] = None
        body["environment"]["capture_error"] = "OSError"
    path = _saved(cert, tmp_path, edit=edit)
    rc = main(["env", "--check", path])
    out = capsys.readouterr().out
    assert rc in (0, 1) and "capture_error: OSError" in out and "only the mapped fields are compared" in out
    assert "written before 3.4.0" not in out
    rep = E.check_environment(json.load(open(path)))
    assert rep["found"] == "capture failed" and rep["capture_error"] == "OSError"
    assert all(d["recorded"] != E._ABSENT for d in rep["differences"])      # the mapped fields only
    if not rep["differences"]:
        assert "same environment on the mapped fields" in E.format_check_report(rep)


def test_cli_environment_falls_back_when_the_capture_fails(monkeypatch, capsys):
    def boom(**kw):
        raise OSError("C:/some/private/path")
    monkeypatch.setattr(E, "capture_environment", boom)
    from certify_ed import cli
    env = cli.environment()
    assert env["capture"] is None and env["capture_error"] == "OSError"
    assert env["package_hash"]["value"] == env.get("source_hash")
    assert main(["env", "--record"]) == 2
    assert "private" not in capsys.readouterr().err


def test_harness_writes_the_type_of_a_failed_capture_only(monkeypatch, tmp_path):
    sys.path.insert(0, os.path.join(ROOT, "experiments"))
    import harness

    def boom(**kw):
        raise OSError("C:/some/private/path")
    monkeypatch.setattr(E, "capture_environment", boom)
    with harness.Run("capture_failure", outdir=str(tmp_path)) as run:
        text = open(os.path.join(run.dir, "environment.json")).read()
    env = json.loads(text)
    assert env["capture"] is None and env["capture_error"] == "OSError" and "private" not in text


def _two_openblas():
    """NumPy's and SciPy's own OpenBLAS, as threadpoolctl lists them on Linux (versions of the integration host)."""
    import numpy
    import scipy
    nd, sd = (os.path.dirname(os.path.abspath(m.__file__)) for m in (numpy, scipy))
    return [{"user_api": "blas", "internal_api": "openblas", "prefix": "libscipy_openblas", "version": "0.3.31.dev",
             "threading_layer": "pthreads", "architecture": "Haswell", "num_threads": 1,
             "filepath": os.path.join(nd + ".libs", "libscipy_openblas64_-a.so")},
            {"user_api": "blas", "internal_api": "openblas", "prefix": "libscipy_openblas", "version": "0.3.34.106.0",
             "threading_layer": "pthreads", "architecture": "Haswell", "num_threads": 1,
             "filepath": os.path.join(sd + ".libs", "libscipy_openblas-b.so")},
            {"user_api": "openmp", "internal_api": "openmp", "prefix": "libgomp", "version": None, "num_threads": 1,
             "filepath": "/usr/lib/libgomp.so.1"}]


def test_the_order_of_threadpool_info_does_not_show_in_the_record(monkeypatch):
    from certify_ed.certificate_v2 import environment_record
    pools = _two_openblas()
    records = []
    for order in (pools, pools[::-1], [pools[1], pools[2], pools[0]]):
        _fake_threadpoolctl(monkeypatch, order)
        env = environment_record()
        records.append((env["blas"], env["capture"]["blas"], env["capture"]["capture_sha256"]))
    assert records[0] == records[1] == records[2]
    blas, cap, _ = records[0]
    assert [p["version"] for p in blas if p["internal_api"] == "openblas"] == ["0.3.31.dev", "0.3.34.106.0"]
    assert [p["version"] for p in cap["runtime"]] == ["0.3.31.dev", "0.3.34.106.0"]
    assert list(cap["other_runtime"]) == ["openmp:libgomp"]
    assert E.sort_pools(pools[::-1]) == E.sort_pools(pools)


def test_harness_writes_pool_values_that_are_not_json_scalars_as_null(monkeypatch, tmp_path):
    sys.path.insert(0, os.path.join(ROOT, "experiments"))
    import harness

    def fmm_version():
        return "1.0"
    _fake_threadpoolctl(monkeypatch, [
        {"user_api": "scipy", "internal_api": "scipy_mmio", "prefix": "_fmm_core", "version": fmm_version,
         "num_threads": 1, "filepath": "x"}])
    with harness.Run("pool_values", outdir=str(tmp_path)) as run:
        text = open(os.path.join(run.dir, "environment.json")).read()
    env = json.loads(text)
    assert env["blas"] == [{"internal_api": "scipy_mmio", "version": None, "num_threads": 1}]
    assert "fmm_version" not in text and " at 0x" not in text


def test_a_record_without_thread_inspection_against_one_with_it():
    """A record made without threadpoolctl (runtime and other_runtime null) against one made with it, in both
    directions: the other pools are not known on one side and do not change results; the BLAS thread counts cannot be
    compared and may (reviewer C, F36-18)."""
    cur = E.capture_environment()
    cur = copy.deepcopy(cur)
    cur["blas"]["runtime"] = [{"architecture": "SkylakeX", "internal_api": "openblas", "num_threads": 1,
                               "prefix": "libscipy_openblas", "threading_layer": "pthreads", "user_api": "blas",
                               "version": "0.3.31"}]
    cur["blas"]["other_runtime"] = {"openmp:libgomp": {"internal_api": "openmp", "num_threads": 4,
                                                       "prefix": "libgomp", "user_api": "openmp", "version": None}}
    old = copy.deepcopy(cur)
    old["blas"]["runtime"] = None
    old["blas"]["other_runtime"] = None
    old.setdefault("libraries", {})["threadpoolctl"] = None
    for rec, now in ((old, cur), (cur, old)):
        diffs = E.compare_environments(rec, now)
        other = [d for d in diffs if d["path"].startswith("blas.other_runtime")]
        runtime = [d for d in diffs if d["path"].startswith("blas.runtime")]
        assert other and all(d["effect"] == E.NO_CHANGE for d in other), other
        assert runtime and any(d["effect"] == E.MAY_CHANGE for d in runtime), runtime
