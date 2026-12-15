"""SBOM and package hashes of a release (roadmap B-09): packaging/make_sbom.py."""
import base64
import hashlib
import importlib.util
import json
import os
import zipfile
from email.parser import Parser

import pytest

import certify_ed as ce
from certify_ed.envcapture import content_sha256_of_wheel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("make_sbom", os.path.join(ROOT, "packaging", "make_sbom.py"))
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)


class _Dist:
    def __init__(self, text):
        self.metadata = Parser().parsestr(text)


def _meta(name, version, requires=(), extras=(), lic="License-Expression: MIT"):
    lines = ["Metadata-Version: 2.4", f"Name: {name}", f"Version: {version}", lic]
    lines += [f"Provides-Extra: {e}" for e in extras] + [f"Requires-Dist: {r}" for r in requires]
    return "\n".join(lines) + "\n"


ROOT_META = _meta("certify-ed", "9.9.9", ["numpy>=1.22", "scipy>=1.8", 'python-flint>=0.6; extra == "exact"',
                                          'jsonschema>=4.18; extra == "schema"', 'pytest>=7; extra == "test"',
                                          'h5py>=3; extra == "hdf5"'], ["exact", "schema", "test", "hdf5"])
INSTALLED = {"numpy": _Dist(_meta("numpy", "2.4.4", lic="License: BSD-3-Clause")),
             "scipy": _Dist(_meta("SciPy", "1.17.1", ["numpy<2.7,>=1.25.2"])),
             "python-flint": _Dist(_meta("python-flint", "0.9.0")),
             "jsonschema": _Dist(_meta("jsonschema", "4.26.0", ["attrs>=22.2.0", 'tomli; extra == "format"'])),
             "attrs": _Dist(_meta("attrs", "25.4.0", lic="Classifier: License :: OSI Approved :: MIT License")),
             "pytest": _Dist(_meta("pytest", "9.1.1")),
             "h5py": _Dist(_meta("h5py", "3.16.0", ["numpy>=1.21.2"]))}


def _doc(**kw):
    return S.build_sbom(Parser().parsestr(ROOT_META), INSTALLED, **kw)


def test_components_scopes_and_dependencies():
    doc = _doc()
    assert doc["bomFormat"] == "CycloneDX" and doc["specVersion"] == "1.5" and doc["version"] == 1
    comps = {c["name"]: c for c in doc["components"]}
    assert {n: c["scope"] for n, c in comps.items()} == {"numpy": "required", "SciPy": "required",
                                                         "python-flint": "optional", "jsonschema": "optional",
                                                         "attrs": "optional", "h5py": "optional"}
    assert "pytest" not in comps                           # the developers' extras are left out unless named
    assert comps["SciPy"]["purl"] == "pkg:pypi/scipy@1.17.1"
    assert comps["numpy"]["licenses"] == [{"license": {"name": "BSD-3-Clause"}}]
    assert comps["attrs"]["licenses"] == [{"license": {"name": "MIT License"}}]
    deps = {d["ref"]: d["dependsOn"] for d in doc["dependencies"]}
    assert deps["pkg:pypi/certify-ed@9.9.9"] == sorted(["pkg:pypi/numpy@2.4.4", "pkg:pypi/scipy@1.17.1",
                                                        "pkg:pypi/python-flint@0.9.0", "pkg:pypi/jsonschema@4.26.0",
                                                        "pkg:pypi/h5py@3.16.0"])
    assert deps["pkg:pypi/h5py@3.16.0"] == ["pkg:pypi/numpy@2.4.4"]        # numpy stays required (core)
    assert deps["pkg:pypi/scipy@1.17.1"] == ["pkg:pypi/numpy@2.4.4"]
    assert deps["pkg:pypi/jsonschema@4.26.0"] == ["pkg:pypi/attrs@25.4.0"]      # tomli only with extra 'format'
    refs = {c["bom-ref"] for c in doc["components"]} | {doc["metadata"]["component"]["bom-ref"]}
    assert all(r in refs for d in doc["dependencies"] for r in [d["ref"], *d["dependsOn"]])
    root = doc["metadata"]["component"]
    assert root["licenses"] == [{"expression": "MIT"}] and "timestamp" not in doc["metadata"]
    assert {p["name"]: p["value"] for p in root["properties"]}["certify-ed:extras"] == "exact,schema,hdf5"


def test_document_is_deterministic_and_extras_can_be_named():
    a, b = _doc(), _doc()
    assert a == b and a["serialNumber"].startswith("urn:uuid:")
    c = _doc(extras=["exact"])
    assert {x["name"] for x in c["components"]} == {"numpy", "SciPy", "python-flint"}
    assert c["serialNumber"] != a["serialNumber"]                                       # negative control
    t = _doc(extras=["test"])
    assert {x["name"]: x["scope"] for x in t["components"]}["pytest"] == "optional"
    assert _doc(timestamp="2026-12-09T00:00:00Z")["metadata"]["timestamp"] == "2026-12-09T00:00:00Z"
    with pytest.raises(SystemExit):
        _doc(extras=["nonexistent"])
    with pytest.raises(SystemExit):
        S.build_sbom(Parser().parsestr(ROOT_META), {k: v for k, v in INSTALLED.items() if k != "scipy"})


def test_markers_are_evaluated_here():
    pytest.importorskip("packaging")
    meta = Parser().parsestr(_meta("certify-ed", "1.0", ["numpy", 'scipy; python_version < "3.0"']))
    doc = S.build_sbom(meta, INSTALLED)
    assert {x["name"] for x in doc["components"]} == {"numpy"}


def _b64(data):
    return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def _wheel(path, bad=False):
    files = []
    for d, dirs, fs in os.walk(os.path.join(ROOT, "certify_ed")):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        for f in sorted(fs):
            if f.endswith(".py"):
                full = os.path.join(d, f)
                files.append((os.path.relpath(full, ROOT).replace(os.sep, "/"), open(full, "rb").read()))
    di = f"certify_ed-{ce.__version__}.dist-info"
    items = files + [(f"{di}/METADATA", _meta("certify-ed", ce.__version__, ["numpy>=1.22", "scipy>=1.8"]).encode())]
    rows = [f"{p},sha256={_b64(b'x') if (bad and i == 0) else _b64(b)},{len(b)}" for i, (p, b) in enumerate(items)]
    with zipfile.ZipFile(path, "w") as z:
        for p, b in items:
            z.writestr(p, b)
        z.writestr(f"{di}/RECORD", "\n".join(rows + [f"{di}/RECORD,,"]) + "\n")


def test_release_files_from_a_dist_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1765238400")
    whl = tmp_path / f"certify_ed-{ce.__version__}-py3-none-any.whl"
    sdist = tmp_path / f"certify_ed-{ce.__version__}.tar.gz"
    _wheel(whl)
    sdist.write_bytes(b"an sdist")
    path = S.main(["--dist", str(tmp_path)])
    doc = json.load(open(path))
    assert os.path.basename(path) == f"certify_ed-{ce.__version__}.cdx.json"
    assert doc["metadata"]["timestamp"] == "2025-12-09T00:00:00Z"
    refs = {r["url"]: r["hashes"][0]["content"] for r in doc["metadata"]["component"]["externalReferences"]}
    assert refs == {whl.name: S.sha256_file(str(whl)), sdist.name: hashlib.sha256(b"an sdist").hexdigest()}
    content = content_sha256_of_wheel(str(whl))["content_sha256"]
    props = {p["name"]: p["value"] for p in doc["metadata"]["component"]["properties"]}
    assert props["certify-ed:content_sha256"] == content
    lines = (tmp_path / "PACKAGE_HASHES").read_text().splitlines()
    assert f"{content}  content:{whl.name}" in lines and f"{S.sha256_file(str(whl))}  {whl.name}" in lines
    assert {c["name"].lower() for c in doc["components"]} >= {"numpy", "scipy"}
    try:
        from cyclonedx.schema import SchemaVersion
        from cyclonedx.validation.json import JsonStrictValidator
    except ImportError:
        return
    assert JsonStrictValidator(SchemaVersion.V1_5).validate_str(json.dumps(doc)) is None


def test_a_wheel_with_a_wrong_record_is_refused(tmp_path):
    _wheel(tmp_path / f"certify_ed-{ce.__version__}-py3-none-any.whl", bad=True)
    with pytest.raises(SystemExit):
        S.main(["--dist", str(tmp_path)])
