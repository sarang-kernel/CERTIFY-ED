"""Records of 3.4.0 (branch fix/records-3.4): the reasons of S4, S7 and S8 for a claim with eigenvectors and a
non-finite value (the existing code NOT_APPLICABLE), the certificate schema 2.1 (nothing added that needs a minor
version) with the stored 2.1 certificates (six load under the default validation; four show the known issue of 3.4.0,
docs/limitations.md and docs/rfcs/0001-schema-2.2.md, and are read with validate_schema=False), and the
producer-bundle field dropped_imaginary_parts.

Soundness note: no bound and no CERTIFIED status changes. A claim with a non-finite value was INCONCLUSIVE in S2, S3 and
S6 before and is so now; S4, S7 and S8 were NOT_CHECKED and are so now, with a reason code that is true of the claim.
"""
import json
import os
import shutil
import warnings

import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse.linalg as spla

import certify_ed as ce
from certify_ed.certificate_v2 import CERT_SCHEMA, Certificate
from certify_ed.diagnostics import NONFINITE, NONFINITE_DEPENDENT, next_action
from certify_ed.io import FormatError
from certify_ed.io.bundle import read_bundle, write_bundle
from certify_ed.schema import (CERTIFICATE_SCHEMA, SCHEMA_FILES, SchemaValidationError, have_jsonschema, render,
                               schema_errors, validate_bundle_meta)
from certify_ed.scope import REASON_CODES

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STORED_21 = os.path.join(HERE, "fixtures", "certificates_2_1")
needs_jsonschema = pytest.mark.skipif(not have_jsonschema(), reason="jsonschema not installed")
# schema/certificate-2.1.schema.json of the 3.3.0 release (merge commit 35760b69 of release/3.3.0; the tag v3.3.0
# follows the merge). 3.4.0 writes 2.1; optional fields may be added to it without a new version
# (docs/SCHEMA_RFC_PROCESS.md)
RELEASE_330_2_1 = os.path.join(HERE, "fixtures", "certificate-2.1.schema.v3.3.0.json")
# the stored certificates that the 2.1 file rejects (the known issue of 3.4.0) and the part of the body it names
KNOWN_ISSUE = {"nonfinite_nan.json": ("claim/eigenvalues",), "nonfinite_inf.json": ("claim/eigenvalues",),
               "existence_only.json": ("method",), "blackbox_estimate.json": ("method", "norm_upper_bound")}


@pytest.fixture(scope="module")
def heis6():
    spec = ce.heisenberg_chain(6)
    H = ce.build_bitwise(spec)
    w, V = la.eigh(H.toarray())
    return spec, H, w, V


def _st(cert):
    return {s["id"]: (s["status"], (s.get("evidence") or {}).get("reason_code")) for s in cert.statements}


def _nonfinite_claims(w, V, kind):
    """Claims with eigenvectors whose values or vectors hold NaN or infinity, in the forms certify() refuses."""
    k = w.size if kind == "all" else 4
    win = (float(w[0]) - 0.1, float(w[3]) + 1e-3) if kind == "window" else None
    out = {}
    for label in ("nan value", "inf value", "nan imaginary part", "nan vector entry"):
        mu, X = w[:k].astype(complex if "imaginary" in label else float), V[:, :k].copy()
        if label == "nan value":
            mu[1] = np.nan
        elif label == "inf value":
            mu[k - 1] = np.inf
        elif label == "nan imaginary part":
            mu[1] = complex(w[1], np.nan)
        else:
            X[0, 2] = np.nan
        out[label] = ce.Claim(mu, X, kind=kind, window=win)
    return out


# ------------------------------------------------------------------------------------ the reasons
def test_no_new_reason_code_and_no_2_1_change_that_needs_a_version():
    """3.4.0 adds no enumeration value: the writer keeps schema 2.1, whose file adds nothing to the 3.3.0 one that
    would need a minor version."""
    assert "NONFINITE_CLAIM" not in REASON_CODES and "NOT_APPLICABLE" in REASON_CODES
    assert REASON_CODES["NOT_APPLICABLE"] == "the statement does not apply to this input"
    assert CERT_SCHEMA == "certify-ed/certificate/2.1"
    assert CERTIFICATE_SCHEMA["properties"]["schema"] == {"const": "certify-ed/certificate/2.1"}
    assert sorted(SCHEMA_FILES) == ["certificate-2.1.schema.json", "producer-bundle-1.0.schema.json",
                                    "statement-record-1.0.schema.json"]
    assert not os.path.exists(os.path.join(ROOT, "schema", "certificate-2.2.schema.json"))
    with open(os.path.join(ROOT, "schema", "certificate-2.1.schema.json"), encoding="utf-8") as f:
        raw = f.read()
    assert raw == render(CERTIFICATE_SCHEMA)
    with open(RELEASE_330_2_1, encoding="utf-8") as f:
        assert _changes_against_release(json.load(f), json.loads(raw)) == []
    assert CERTIFICATE_SCHEMA["$defs"]["enclosure"]["properties"]["method"]["enum"] == ["single", "cluster",
                                                                                        "residual interval"]


def _changes_against_release(old, new, path="", parent=None):
    """What a 2.1 file changes relative to the 3.3.0 one. The rule is complete rather than a list of kinds: every key of
    the old file must be in the new one with an equal value (recursively, lists element by element, scalars of the same
    JSON type), apart from description and title text (the annotations; a property of that name, as the claim and the
    subject have, is compared like any other); a key that the old file lacks may be added only directly under
    `properties` or `$defs` (a new optional field or definition, the first row of the table of
    docs/SCHEMA_RFC_PROCESS.md). So a removed or narrowed enumeration, a removed required entry, a changed or new
    constraint (minimum, pattern, additionalProperties, ...) and a changed type are all reported. Limit: an added
    property is assumed to name a key that no 3.3.0 writer emitted. A new property that constrains a key a 3.3.0 writer
    already wrote under an object that lists no property for it (for example `operator_source` in the S1 evidence of
    a certificate written from a spec without a producer matrix) is not reported here, and the ten stored certificates
    do not carry every such key (open item for 3.5.0, docs/project/failures/05_open_items.md)."""
    if isinstance(old, dict):
        if not isinstance(new, dict):
            return [f"{path}: changed"]
        out = []
        for key, sub in old.items():
            if key in ("description", "title") and parent != "properties":
                continue
            if key not in new:
                out.append(f"{path}/{key}: removed")
            else:
                out += _changes_against_release(sub, new[key], f"{path}/{key}", key)
        if parent not in ("properties", "$defs"):
            out += [f"{path}/{key}: added" for key in new if key not in old and key not in ("description", "title")]
        return out
    if isinstance(old, list):
        if not isinstance(new, list) or len(new) != len(old):
            return [f"{path}: changed"]
        return [x for i, (o, n) in enumerate(zip(old, new))
                for x in _changes_against_release(o, n, f"{path}/{i}", parent)]
    return [] if (type(old) is type(new) and old == new) else [f"{path}: changed"]


def _at(schema, path):
    for key in path.strip("/").split("/"):
        schema = schema[int(key)] if isinstance(schema, list) else schema[key]
    return schema


def test_the_structural_check_sees_each_kind_of_change():
    """Negative controls of _changes_against_release on the 3.3.0 file itself: one planted change per class, each
    reported; a new optional property, a new definition and changed description text pass."""
    with open(RELEASE_330_2_1, encoding="utf-8") as f:
        old = json.load(f)
    assert _changes_against_release(old, old) == []
    planted = {
        "enumeration value added": lambda s: s["$defs"]["reason_code"]["enum"].append("NONFINITE_CLAIM"),
        "method added": lambda s: s["$defs"]["enclosure"]["properties"]["method"]["enum"].append("existence-only"),
        "enumeration removed": lambda s: s["$defs"]["enclosure"]["properties"]["method"].pop("enum"),
        "enumeration narrowed": lambda s: s["$defs"]["reason_code"]["enum"].pop(),
        "required field added": lambda s: s["$defs"]["claim"]["required"].append("dropped_imaginary_parts"),
        "required entry removed": lambda s: s["required"].pop(0),
        "type changed": lambda s: s["$defs"]["claim"]["properties"]["eigenvalues"].__setitem__(
            "items", {"$ref": "#/$defs/number_or_special"}),
        "property removed": lambda s: s["$defs"]["claim"]["properties"].pop("accuracy_target"),
        "schema string": lambda s: s["properties"]["schema"].__setitem__("const", "certify-ed/certificate/2.2"),
        "minimum changed": lambda s: _at(s, "/properties/timing/properties/total_seconds").__setitem__(
            "minimum", _at(s, "/properties/timing/properties/total_seconds/minimum") + 1),
        "additionalProperties false added": lambda s: s["$defs"]["claim"].__setitem__("additionalProperties", False),
        "pattern added": lambda s: s["$defs"]["claim"]["properties"]["kind"].__setitem__("pattern", "^[a-z]+$"),
        "pattern changed": lambda s: _at(s, "/$defs/claim/properties/eigenvectors_sha256/oneOf/0").__setitem__(
            "pattern", "^[0-9a-f]{32}$"),
        "property named description retyped": lambda s: _at(s, "/$defs/claim/properties/description").__setitem__(
            "type", "integer"),
        "property named description removed": lambda s: s["$defs"]["subject"]["properties"].pop("description"),
        "property claim.description removed": lambda s: s["$defs"]["claim"]["properties"].pop("description"),
        "minimum added": lambda s: s["$defs"]["claim"]["properties"]["eigenvalues"]["items"].__setitem__("minimum", 0),
        "minimum raised to 5": lambda s: _at(s, "/properties/timing/properties/total_seconds").__setitem__(
            "minimum", 5),
        "maxItems added": lambda s: s["$defs"]["claim"]["properties"]["eigenvalues"].__setitem__("maxItems", 10),
        "maxItems lowered": lambda s: s["$defs"]["interval"].__setitem__("maxItems", 1),
        "constraint added in a list element": lambda s: _at(
            s, "/$defs/claim/properties/eigenvectors_sha256/oneOf/0").__setitem__("maxLength", 64),
        "subschema replaced by false": lambda s: s["$defs"]["claim"]["properties"].__setitem__("kind", False),
        "boolean constant made a number": lambda s: _at(
            s, "/$defs/arithmetic/properties/input_widening/properties/exact").__setitem__("const", 1),
    }
    for label, plant in planted.items():
        new = json.loads(json.dumps(old))
        plant(new)
        assert _changes_against_release(old, new), label
    new = json.loads(json.dumps(old))       # allowed: a new optional field or definition, other description text
    new["$defs"]["claim"]["properties"]["new_optional"] = {"type": "object", "required": ["a"]}
    new["$defs"]["new_definition"] = {"type": "string", "pattern": "^x$"}
    new["$defs"]["claim"]["properties"]["kind"]["description"] = "reworded"
    assert _changes_against_release(old, new) == []


@pytest.mark.parametrize("kind", ["lowest", "window", "all", "subset"])
def test_claim_with_vectors_and_a_nonfinite_value_gets_true_reasons(heis6, kind):
    """S2 and S3 INCONCLUSIVE ("claim contains non-finite values", no code, as before); S4 and S8 NOT_CHECKED with
    NOT_APPLICABLE (before: NEEDS_EIGENVECTORS, 'the claim has eigenvalues only', which is false of a claim with
    eigenvectors)."""
    spec, H, w, V = heis6
    for label, claim in _nonfinite_claims(w, V, kind).items():
        claim.operator = H
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cert = ce.certify(claim, spec, ce.Options())
        st = _st(cert)
        assert st["S2.eigenpairs"] == ("INCONCLUSIVE", None), (kind, label)
        assert st["S3.completeness"] == ("INCONCLUSIVE", None), (kind, label)
        assert st["S4.eigenspaces"] == ("NOT_CHECKED", "NOT_APPLICABLE"), (kind, label)
        assert st["S8.degeneracy"] == ("NOT_CHECKED", "NOT_APPLICABLE"), (kind, label)
        assert "NEEDS_EIGENVECTORS" not in {c for _, c in st.values()}, (kind, label)
        assert "non-finite" in cert.statement("S4.eigenspaces")["summary"]
        sc = cert.body["scope"]
        out = {x["quantity"]: x["reason_code"] for x in sc["out_of_scope"]}
        assert out["S4.eigenspaces"] == out["S8.degeneracy"] == "NOT_APPLICABLE"
        assert cert.verify_scope()["ok"]
        for sid in ("S2.eigenpairs", "S3.completeness", "S4.eigenspaces", "S8.degeneracy"):    # S4, S8: see S2's lists
            want = NONFINITE if sid in ("S2.eigenpairs", "S3.completeness") else NONFINITE_DEPENDENT
            assert next_action(cert.statement(sid)) == want, (kind, label, sid)
        if have_jsonschema():                      # 2.1 rejects at most the non-finite claimed values themselves
            errs = schema_errors(cert._finalize_body(None), CERTIFICATE_SCHEMA)
            assert all(e.startswith("claim/eigenvalues/") for e in errs), (kind, label, errs)


def test_s7_s5_s6_of_a_nonfinite_claim(heis6):
    spec, H, w, V = heis6
    mu = w.copy()
    mu[5] = np.nan
    opts = ce.Options.from_preset("whole-spectrum", temperatures=[1.0])
    st = _st(ce.certify(ce.Claim(mu, V, operator=H, kind="all"), spec, opts))
    assert st["S7.thermodynamics"] == ("NOT_CHECKED", "NOT_APPLICABLE")            # before: NEEDS_WHOLE_SPECTRUM
    mu4 = w[:4].copy()
    mu4[1] = np.nan
    low = ce.Options(temperatures=[1.0], only=["S2", "S3", "S7"])
    st = _st(ce.certify(ce.Claim(mu4, V[:, :4], operator=H, kind="lowest"), spec, low))
    assert st["S7.thermodynamics"] == ("NOT_CHECKED", "NOT_APPLICABLE")
    st = _st(ce.certify(ce.Claim(w[:4], V[:, :4], operator=H, kind="lowest"), spec, low))
    assert st["S7.thermodynamics"][0] == "CERTIFIED"                             # positive control
    opts = ce.Options(corroborate=("lapack_evr",), exact_recheck=True)
    st = _st(ce.certify(ce.Claim(mu4, V[:, :4], operator=H, kind="lowest"), spec, opts))
    assert st["S5.corroboration"][0] == "INCONCLUSIVE"
    assert st["S6.exact_recheck"] == ("INCONCLUSIVE", None)


def test_eigenvalue_only_narrowed_and_finite_claims(heis6):
    """An eigenvalue-only claim still gets NEEDS_EIGENVECTORS in S4 and S8 (also with a non-finite value, for which it
    is true); S4 narrowed by the user is NARROWED_BY_USER for a claim with eigenvectors and a non-finite value (a
    change: 3.3.1.dev0 said NEEDS_EIGENVECTORS, because no enclosure was formed); a finite claim gets no
    NOT_APPLICABLE."""
    spec, H, w, V = heis6
    mu = w[:4].copy()
    mu[1] = np.nan
    st = _st(ce.certify(ce.Claim(mu, None, operator=H, kind="lowest"), spec, ce.Options()))
    assert st["S4.eigenspaces"][1] == st["S8.degeneracy"][1] == "NEEDS_EIGENVECTORS"
    assert st["S2.eigenpairs"] == ("INCONCLUSIVE", None)
    st = _st(ce.certify(ce.Claim(mu, V[:, :4], operator=H, kind="lowest"), spec, ce.Options(eigenspaces="none")))
    assert st["S4.eigenspaces"] == ("NOT_CHECKED", "NARROWED_BY_USER")
    st = _st(ce.certify(ce.Claim(w[:4], V[:, :4], operator=H, kind="lowest"), spec, ce.Options()))
    assert "NOT_APPLICABLE" not in {c for _, c in st.values()}
    assert st["S2.eigenpairs"][0] == "CERTIFIED"


@needs_jsonschema
def test_the_command_line_reports_the_known_issue_as_a_schema_refusal(tmp_path, capsys):
    """The known issue on the command line (docs/limitations.md): `certify-ed verify` on a stored certificate with an
    `existence-only` enclosure prints 'integrity: FAILED (certificate does not conform to ...)' and returns 1,
    although its hashes are intact; `certify-ed statement` stops with SchemaValidationError, also with --no-verify,
    which skips only the hashes. No switch skips only the schema check in 3.4.0."""
    from certify_ed.cli import main
    for f in ("existence_only.json", "existence_only.arrays.npz"):
        shutil.copy(os.path.join(STORED_21, f), tmp_path / f)
    path = str(tmp_path / "existence_only.json")
    assert main(["verify", path]) == 1
    out = capsys.readouterr().out
    assert out.startswith("integrity: FAILED (certificate does not conform to certify-ed/certificate/2.1: "
                          "enclosures/0/method: 'existence-only' is not one of "
                          "['single', 'cluster', 'residual interval']"), out
    assert Certificate.load(path, validate_schema=False).verify_integrity()["ok"]      # the hashes are intact
    for argv in (["statement", path], ["statement", "--no-verify", path]):
        with pytest.raises(SchemaValidationError, match="existence-only"):
            main(argv)


def test_narrowed_s4_of_a_finite_claim_outside_the_guard_range(heis6, monkeypatch):
    """The second case of the S4 change: a finite claim with eigenvectors whose S2 forms no enclosure, here because
    the dimension (64) is above the floating-point guard range (lowered to 63, as a dimension above 2^26 would be).
    With S4 narrowed by the user the reason is NARROWED_BY_USER (3.3.1.dev0: NEEDS_EIGENVECTORS); without the
    narrowing S4 stays INCONCLUSIVE with FP_GUARD_RANGE, as before."""
    from certify_ed import fp
    spec, H, w, V = heis6
    monkeypatch.setattr(fp, "GUARD_RANGE_MAX", 63)
    claim = ce.Claim(w[:4], V[:, :4], operator=H, kind="lowest")
    st = _st(ce.certify(claim, spec, ce.Options(eigenspaces="none")))
    assert st["S2.eigenpairs"] == ("INCONCLUSIVE", "FP_GUARD_RANGE")
    assert st["S4.eigenspaces"] == ("NOT_CHECKED", "NARROWED_BY_USER")
    st = _st(ce.certify(claim, spec, ce.Options()))
    assert st["S2.eigenpairs"] == ("INCONCLUSIVE", "FP_GUARD_RANGE")
    assert st["S4.eigenspaces"] == ("INCONCLUSIVE", "FP_GUARD_RANGE")


def test_next_action_of_not_applicable_follows_the_summary():
    """NOT_APPLICABLE with the non-finite summary gets the action that fixes the producer's output; NOT_APPLICABLE
    for another reason keeps the generic action."""
    stmt = {"id": "S8.degeneracy", "status": "NOT_CHECKED", "reason_code": "NOT_APPLICABLE",
            "summary": "claim contains non-finite values: no level enclosures to count against",
            "evidence": {"reason_code": "NOT_APPLICABLE"}}
    assert next_action(stmt) == NONFINITE_DEPENDENT and "evidence of S2.eigenpairs" in NONFINITE_DEPENDENT
    assert NONFINITE_DEPENDENT != NONFINITE                                     # S2 itself keeps 'the evidence'
    stmt["summary"] = "the statement does not apply"
    assert next_action(stmt) not in (NONFINITE, NONFINITE_DEPENDENT)            # control


# ------------------------------------------------------------------------------------ stored 2.1 certificates
def _stored():
    return sorted(f for f in os.listdir(STORED_21) if f.endswith(".json"))


def test_stored_2_1_certificates_load(tmp_path):
    """Ten certificates written by 3.3.1.dev0 at 8a60887 (make_fixtures.py). Six load under the default validation;
    the four of KNOWN_ISSUE are refused by it when jsonschema is installed (as at 8a60887) and load with
    validate_schema=False. All keep their schema string and their hashes."""
    names = _stored()
    assert len(names) == 10 and set(KNOWN_ISSUE) < set(names)
    for name in names:
        path = os.path.join(STORED_21, name)
        with open(path, encoding="utf-8") as f:
            raw = f.read()
        if name in KNOWN_ISSUE and have_jsonschema():
            with pytest.raises(SchemaValidationError):
                Certificate.load(path)
            cert = Certificate.load(path, validate_schema=False)
        else:
            cert = Certificate.load(path)
            if have_jsonschema():
                assert cert.validate_schema(require=True) is True, name
        assert cert.body["schema"] == "certify-ed/certificate/2.1", name
        assert cert.body["environment"]["git_commit"].startswith("8a60887"), name
        rep = cert.verify_integrity()
        assert rep["ok"] and rep["body_hash_ok"] and rep["arrays_ok"], (name, rep)
        assert json.loads(raw) == cert.body                     # read, not rewritten
    # a stored file with a planted change is still refused (the reader is not lax about the hashes)
    shutil.copy(os.path.join(STORED_21, "lowest_spec.arrays.npz"), tmp_path / "lowest_spec.arrays.npz")
    with open(os.path.join(STORED_21, "lowest_spec.json"), encoding="utf-8") as f:
        body = json.load(f)
    body["claim"]["eigenvalues"][0] += 1e-3
    (tmp_path / "lowest_spec.json").write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ValueError, match="integrity"):
        Certificate.load(str(tmp_path / "lowest_spec.json"))
    with pytest.raises(ValueError, match="integrity"):
        Certificate.load(str(tmp_path / "lowest_spec.json"), validate_schema=False)


@needs_jsonschema
def test_known_issue_certificates_are_refused_for_the_named_values_only():
    """The 2.1 file refuses the four for exactly the values RFC 0001 is about, and the other six conform."""
    for name in _stored():
        with open(os.path.join(STORED_21, name), encoding="utf-8") as f:
            body = json.load(f)
        errs = schema_errors(body, CERTIFICATE_SCHEMA)
        if name in KNOWN_ISSUE:
            assert errs and all(any(p in e for p in KNOWN_ISSUE[name]) for e in errs), (name, errs)
        else:
            assert errs == [], (name, errs)


@needs_jsonschema
def test_known_issue_of_3_4_0_and_its_workaround(heis6, tmp_path):
    """What the writer of 3.4.0 writes in the five cases of docs/limitations.md: a 2.1 body that the default validation
    refuses, read with validate_schema=False (hashes still checked). RFC 0001 (3.5.0) is to change this."""
    spec, H, w, V = heis6
    mu = w[:4].copy()
    mu[2] = np.inf
    op = spla.LinearOperator(H.shape, matvec=lambda x: H @ x, dtype=float)
    cases = {
        "non-finite value": (ce.certify(ce.Claim(mu, V[:, :4], operator=H, kind="lowest"), spec),
                             "claim/eigenvalues/2"),
        "existence-only": (ce.certify(ce.Claim(w[:4], V[:, :4] * 1e-170, operator=H, kind="lowest"), spec), "method"),
        "estimate and null norm bound": (ce.certify(ce.Claim(w[:3], V[:, :3], operator=op, kind="subset")), "method"),
        "no accuracy target": (ce.certify(ce.Claim(w[:4], V[:, :4], operator=H, kind="lowest", accuracy_target=np.inf),
                                          spec), "accuracy_target"),
    }
    for label, (cert, where) in cases.items():
        path = cert.save(str(tmp_path / label.replace(" ", "_")))
        with open(path, encoding="utf-8") as f:
            body = json.load(f)
        assert body["schema"] == "certify-ed/certificate/2.1", label
        errs = schema_errors(body, CERTIFICATE_SCHEMA)
        assert errs and any(where in e for e in errs), (label, errs)
        with pytest.raises(SchemaValidationError):
            Certificate.load(path)
        loaded = Certificate.load(path, validate_schema=False)
        assert loaded.verify_integrity()["ok"], label
    body = cases["estimate and null norm bound"][0]._finalize_body(None)
    assert body["subject"]["operator"]["norm_upper_bound"] is None
    assert any("norm_upper_bound" in e for e in schema_errors(body, CERTIFICATE_SCHEMA))


def _save_load(cert, tmp_path, name):
    path = cert.save(str(tmp_path / name))
    loaded = Certificate.load(path)                       # default validation: schema when jsonschema is installed
    assert loaded.verify_integrity()["ok"]
    if have_jsonschema():
        assert Certificate.load(path, validate_schema=True).validate_schema(require=True) is True
    return path, loaded


# ------------------------------------------------------------------------------------ the bundle field
def _complex_values(w, k=4):
    lam = w[:k].astype(complex)
    lam[1], lam[3] = complex(w[1], 0.25), complex(w[3], -1e-3)
    return lam


def test_write_bundle_records_the_dropped_parts_and_the_certificate_says_so(heis6, tmp_path):
    spec, H, w, V = heis6
    d, r = str(tmp_path / "c"), str(tmp_path / "r")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        write_bundle(d, _complex_values(w), V[:, :4], H, spec, kind="lowest")
    write_bundle(r, w[:4], V[:, :4], H, spec, kind="lowest")
    with open(os.path.join(d, "meta.json")) as f:
        meta = json.load(f)
    assert meta["dropped_imaginary_parts"] == {"count": 2, "max_abs": 0.25}
    assert validate_bundle_meta(meta) in (True, None)
    with open(os.path.join(r, "meta.json")) as f:
        assert "dropped_imaginary_parts" not in json.load(f)
    b, b_real = read_bundle(d), read_bundle(r)
    np.testing.assert_array_equal(b.claim.eigenvalues, w[:4])
    assert b.claim.dropped_imaginary_parts == {"count": 2, "max_abs": 0.25}
    assert b_real.claim.dropped_imaginary_parts is None
    c, c_real = ce.certify(b.claim, b.spec), ce.certify(b_real.claim, b_real.spec)
    rec = c.body["claim"]["dropped_imaginary_parts"]
    assert (rec["count"], rec["max_abs"]) == (2, 0.25) and "declared" in rec["source"]
    line = [x for x in c.body["not_verified"] if "imaginary parts of 2 claimed value(s)" in x]
    assert len(line) == 1 and "which the producer declares as dropped" in line[0], line     # declared, not seen
    assert "dropped_imaginary_parts" not in c_real.body["claim"]
    assert [(s["id"], s["status"]) for s in c.statements] == [(s["id"], s["status"]) for s in c_real.statements]
    _save_load(c, tmp_path, "bundle_cert")


def test_write_bundle_without_nonzero_imaginary_parts_writes_no_field(heis6, tmp_path):
    spec, H, w, V = heis6
    d = str(tmp_path / "z")
    write_bundle(d, w[:4].astype(complex), V[:, :4], H, spec, kind="lowest")      # zero imaginary parts
    with open(os.path.join(d, "meta.json")) as f:
        assert "dropped_imaginary_parts" not in json.load(f)
    # a record passed in meta with real values (a bundle rewritten from one that was read) is kept as given
    d2 = str(tmp_path / "kept")
    write_bundle(d2, w[:4], V[:, :4], H, spec, kind="lowest", meta={"dropped_imaginary_parts": {"count": 1,
                                                                                               "max_abs": 0.5}})
    assert read_bundle(d2).claim.dropped_imaginary_parts == {"count": 1, "max_abs": 0.5}
    # an integral float count is an integer for the bundle schema, and so for the reader (not 1.5: refused below)
    d3 = str(tmp_path / "float_count")
    write_bundle(d3, w[:4], V[:, :4], H, spec, kind="lowest", meta={"dropped_imaginary_parts": {"count": 2.0,
                                                                                               "max_abs": 0.5}})
    with open(os.path.join(d3, "meta.json")) as f:
        assert validate_bundle_meta(json.load(f)) is (True if have_jsonschema() else None)
    rec = read_bundle(d3).claim.dropped_imaginary_parts
    assert rec == {"count": 2, "max_abs": 0.5} and isinstance(rec["count"], int)


@pytest.mark.parametrize("bad", [{"count": 0, "max_abs": 0.5}, {"count": 1, "max_abs": -1.0},
                                 {"count": 1, "max_abs": float("nan")}, {"count": 1, "max_abs": 0.0},
                                 {"count": True, "max_abs": 1.0},
                                 {"count": 1}, {"count": 1.5, "max_abs": 1.0}, [1, 0.5], {"count": 2, "max_abs": "x"}])
def test_a_malformed_field_is_refused(heis6, tmp_path, bad):
    spec, H, w, V = heis6
    d = str(tmp_path / "m")
    write_bundle(d, w[:2], V[:, :2], H, spec, kind="lowest")
    with open(os.path.join(d, "meta.json")) as f:
        meta = json.load(f)
    meta["dropped_imaginary_parts"] = bad
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump(meta, f)
    with pytest.raises(FormatError, match="dropped_imaginary_parts"):
        read_bundle(d)
    with pytest.raises(ValueError, match="dropped_imaginary_parts"):
        ce.Claim(w[:2], dropped_imaginary_parts=bad)
    if have_jsonschema() and isinstance(bad, dict) and not (isinstance(bad.get("max_abs"), float)
                                                            and np.isnan(bad["max_abs"])):
        with pytest.raises(SchemaValidationError):
            validate_bundle_meta(meta)


def test_complex_values_given_to_certify_keep_their_own_record(heis6):
    """A record computed from complex values wins over a declared one (the declared one is for real values)."""
    spec, H, w, V = heis6
    lam = w[:2].astype(complex)
    lam[0] = complex(w[0], 0.125)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = ce.certify(ce.Claim(lam, V[:, :2], operator=H, kind="lowest",
                                dropped_imaginary_parts={"count": 5, "max_abs": 9.0}), spec)
    assert c.body["claim"]["dropped_imaginary_parts"] == {"count": 1, "max_abs": 0.125}
