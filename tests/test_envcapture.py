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
    # run from this checkout: the package hash is the computational source hash
    assert cap["package"]["installed_as"] in ("checkout", "editable")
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
