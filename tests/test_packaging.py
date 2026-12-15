"""Packaging metadata (A-03), CI workflows (H-01) and container recipes (H-05): the files parse and agree with
each other and with the documented evidence-run stack. None of this touches a computed number."""
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STACK = {"numpy": "2.4.4", "scipy": "1.17.1", "python-flint": "0.9.0", "quspin": "1.0.1"}
QUSPIN_TRICK = "pip install quspin==1.0.1 --no-deps"


def _read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return f.read()


def test_pyproject_extras():
    tomllib = pytest.importorskip("tomllib")
    pp = tomllib.loads(_read("pyproject.toml"))
    extras = pp["project"]["optional-dependencies"]
    for name in ("exact", "quspin", "hdf5", "schema", "all", "dev"):
        assert name in extras, name
    assert any(d.startswith("python-flint") for d in extras["exact"])
    assert any(d.startswith("quspin") for d in extras["quspin"])
    assert any(d.startswith("jsonschema") for d in extras["schema"])
    # `all` is the union of the optional layers (plus pytest)
    for name in ("exact", "quspin", "hdf5", "plots", "schema"):
        for dep in extras[name]:
            assert dep in extras["all"], (name, dep)
    assert pp["project"]["scripts"]["certify-ed"] == "certify_ed.cli:main"
    assert pp["project"]["version"] == __import__("certify_ed").__version__


def _extra_names(deps):
    return {re.split(r"[<>=!~\[ ;]", d, maxsplit=1)[0].lower() for d in deps}


def test_test_and_dev_extras_name_what_the_suite_imports():
    """mpmath (the high-precision references of tests/test_entanglement.py, test_nonhermitian.py, test_proofs_props.py
    and test_thermo.py, skipped without it) and hypothesis (tests/test_properties_fp.py) are in both extras (3.4.0)."""
    tomllib = pytest.importorskip("tomllib")
    extras = tomllib.loads(_read("pyproject.toml"))["project"]["optional-dependencies"]
    for name in ("test", "dev"):
        assert {"pytest", "hypothesis", "mpmath"} <= _extra_names(extras[name]), name
        assert "mpmath>=1.2" in extras[name], name


@pytest.mark.parametrize("rel", ["containers/Dockerfile", "containers/certify-ed.def"])
def test_container_recipes_install_the_test_extra(rel):
    tomllib = pytest.importorskip("tomllib")
    extras = tomllib.loads(_read("pyproject.toml"))["project"]["optional-dependencies"]
    txt = _read(rel)
    for pkg in sorted(_extra_names(extras["test"])):
        assert re.search(r"\b" + re.escape(pkg) + r"\b", txt), (rel, pkg)


def _installs_the_test_extra(run):
    return any("test" in [x.strip() for x in m.group(1).split(",")]
               for m in re.finditer(r"pip install[^\n]*?-e\s+\.\[([^\]]*)\]", run))


def test_every_workflow_step_that_runs_tests_installs_the_test_extra():
    """Every step of every workflow that runs pytest or the mutation harness (experiments/e6_mutation.py, which runs
    the suite for each mutant) comes after a step of its job that installs the test extra: without it the mpmath and
    hypothesis tests are skipped there and cannot fail (or kill a mutant)."""
    yaml = pytest.importorskip("yaml")
    names = sorted(f for f in os.listdir(os.path.join(ROOT, ".github", "workflows")) if f.endswith((".yml", ".yaml")))
    seen = []
    for name in names:
        wf = yaml.safe_load(_read(".github/workflows/" + name))
        for job_name, job in wf["jobs"].items():
            installed = False
            for step in job.get("steps", []):
                run = str(step.get("run", ""))
                if re.search(r"\bpytest\b|e6_mutation\.py", run):
                    assert installed, (name, job_name, run[:80])
                    seen.append((name, job_name))
                installed = installed or _installs_the_test_extra(run)
    assert {("ci.yml", "test"), ("nightly-mutation.yml", "mutation-sample"),
            ("verifier.yml", "build-and-check")} <= set(seen), seen
    assert not _installs_the_test_extra("pip install -e .[all]")


def test_every_editable_install_of_a_workflow_has_the_test_extra():
    """The jobs install the package with the same extras: every `pip install -e .[...]` of a workflow names the test
    extra, also where no test runs (ci.yml quick-reproduce), so that no job keeps the bare 'all' of 3.3."""
    yaml = pytest.importorskip("yaml")
    names = sorted(f for f in os.listdir(os.path.join(ROOT, ".github", "workflows")) if f.endswith((".yml", ".yaml")))
    found = []
    for name in names:
        wf = yaml.safe_load(_read(".github/workflows/" + name))
        for job_name, job in wf["jobs"].items():
            for step in job.get("steps", []):
                for m in re.finditer(r"pip install[^\n]*?-e\s+\.(\[[^\]]*\])?", str(step.get("run", ""))):
                    found.append((name, job_name))
                    assert _installs_the_test_extra(m.group(0)), (name, job_name, m.group(0))
    assert ("ci.yml", "quick-reproduce") in found and ("nightly-mutation.yml", "mutation-sample") in found, found
    assert _installs_the_test_extra("pip install -e .[all, test]")


def test_manifest_ships_schema_and_reference_bundles():
    m = _read("MANIFEST.in")
    assert "recursive-include schema *.json" in m
    assert "recursive-include conformance" in m and "*.npz" in m


def test_workflows_parse_and_use_the_documented_quspin_install():
    yaml = pytest.importorskip("yaml")
    ci = yaml.safe_load(_read(".github/workflows/ci.yml"))
    m = ci["jobs"]["test"]["strategy"]["matrix"]
    assert set(m["os"]) == {"ubuntu-latest", "macos-latest", "windows-latest"}
    assert set(m["python-version"]) == {"3.11", "3.12"}
    runs = "\n".join(str(s.get("run", "")) for s in ci["jobs"]["test"]["steps"])
    assert QUSPIN_TRICK in runs and "quspin-extensions" in runs and "parallel-sparse-tools" in runs
    assert "pytest -q" in runs and "ruff check certify_ed tests experiments conformance" in \
        "\n".join(str(s.get("run", "")) for s in ci["jobs"]["lint"]["steps"])
    assert any("upload-artifact" in str(s.get("uses", "")) for s in ci["jobs"]["test"]["steps"])
    nightly = yaml.safe_load(_read(".github/workflows/nightly-mutation.yml"))
    assert "schedule" in nightly[True] or "schedule" in nightly.get("on", {})
    runs = "\n".join(str(s.get("run", "")) for s in nightly["jobs"]["mutation-sample"]["steps"])
    assert "experiments/e6_mutation.py" in runs and "32" in runs


@pytest.mark.parametrize("rel", ["containers/Dockerfile", "containers/certify-ed.def"])
def test_container_recipes_pin_the_evidence_stack(rel):
    txt = _read(rel)
    for pkg, ver in STACK.items():
        assert f"{pkg}=={ver}" in txt, (rel, pkg)
    assert QUSPIN_TRICK in txt
    assert "python:3.11" in txt
    for pkg in ("h5py", "matplotlib", "mpmath"):
        assert re.search(r"\b" + pkg + r"\b", txt), (rel, pkg)


GOVERNANCE_FILES = ("CONTRIBUTING.md", "CODE_OF_CONDUCT.md", "GOVERNANCE.md", "docs/roadmap/ROADMAP.md",
                    "docs/SCHEMA_RFC_PROCESS.md",
                    ".github/ISSUE_TEMPLATE/bug.md", ".github/ISSUE_TEMPLATE/feature.md",
                    ".github/ISSUE_TEMPLATE/could-not-certify.md", ".github/ISSUE_TEMPLATE/config.yml")


def test_governance_files_exist_and_say_what_they_must():
    for rel in GOVERNANCE_FILES:
        assert os.path.exists(os.path.join(ROOT, rel)), rel
    assert "Contributor Covenant" in _read("CODE_OF_CONDUCT.md") and "sarangvehale2@gmail.com" in _read("CODE_OF_CONDUCT.md")
    c = _read("CONTRIBUTING.md")
    assert "negative control" in c and "D-12" in c and "co-author lines" in c
    g = _read("GOVERNANCE.md")
    assert "never removed" in g and "Deprecation" in g
    icc = _read(".github/ISSUE_TEMPLATE/could-not-certify.md")
    assert icc.startswith("---\nname: I could not certify X") and "SCOPE_MATRIX" in icc and "reason code" in icc
    yaml = pytest.importorskip("yaml")
    for rel in GOVERNANCE_FILES:
        if rel.endswith(".md") and ".github" in rel:
            front = _read(rel).split("---")[1]
            assert {"name", "about"} <= set(yaml.safe_load(front)), rel
    rm = _read("docs/roadmap/ROADMAP.md")
    for item in ("B-02", "F-09", "A-03", "H-01", "H-05", "B-09", "G-05", "G-12", "B-01", "D-01"):
        assert item in rm, item


def test_reproducibility_doc_describes_the_quspin_install():
    assert QUSPIN_TRICK in _read("docs/reproducibility.md")
    assert QUSPIN_TRICK in _read("containers/README.md")
