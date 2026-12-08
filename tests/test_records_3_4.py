"""Records of 3.4.0 (branch fix/records-3.4, docs/rfcs/0001-schema-2.2.md): the reason code NONFINITE_CLAIM, the
certificate schema 2.2 (non-finite claim numbers, the enclosure methods existence-only and estimate, a null norm
bound), stored 2.1 certificates read by the 2.2 reader, and the bundle field dropped_imaginary_parts.

Soundness note: no bound and no CERTIFIED status changes. A claim with a non-finite value was INCONCLUSIVE in S2 and S3
before and is so now; S4, S7 and S8 were NOT_CHECKED and are so now, with a reason code that is true of the claim.
"""
import copy
import hashlib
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
from certify_ed.diagnostics import NEXT_ACTION_BY_CODE, next_action
from certify_ed.io import FormatError
from certify_ed.io.bundle import read_bundle, write_bundle
from certify_ed.schema import (CERTIFICATE_SCHEMA, CERTIFICATE_SCHEMA_2_1, SchemaValidationError, have_jsonschema,
                               render, schema_errors, validate_bundle_meta, validate_certificate_body)
from certify_ed.scope import REASON_CODES

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STORED_21 = os.path.join(HERE, "fixtures", "certificates_2_1")
needs_jsonschema = pytest.mark.skipif(not have_jsonschema(), reason="jsonschema not installed")
# sha256 of schema/certificate-2.1.schema.json at 8a60887 (3.3.1.dev0): the 2.1 file is frozen
SHA256_2_1 = "559ff895e49aea179d69a451cee4a663d38f87160e2cc5f14418f1fcefc7fcf1"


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


# ------------------------------------------------------------------------------------ item 1: the reason code
def test_reason_code_is_registered_with_its_next_action():
    assert "NONFINITE_CLAIM" in REASON_CODES and "NaN or infinite" in REASON_CODES["NONFINITE_CLAIM"]
    assert NEXT_ACTION_BY_CODE["NONFINITE_CLAIM"]
    assert "NONFINITE_CLAIM" in CERTIFICATE_SCHEMA["$defs"]["reason_code"]["enum"]
    assert "NONFINITE_CLAIM" not in CERTIFICATE_SCHEMA_2_1["$defs"]["reason_code"]["enum"]
    for doc in ("docs/SCOPE_MATRIX.md", "docs/schema.md", "docs/presets.md", "docs/faq_inconclusive.md"):
        with open(os.path.join(ROOT, doc), encoding="utf-8") as f:
            assert "`NONFINITE_CLAIM`" in f.read(), doc


def test_next_action_follows_the_code_not_the_wording():
    """An INCONCLUSIVE statement with NONFINITE_CLAIM gets its next action from the code, whatever its summary says
    (the summaries of 3.4.0 also say "non-finite", which reaches the same action through the wording)."""
    stmt = {"id": "S3.completeness", "status": "INCONCLUSIVE", "summary": "counts cannot be matched",
            "evidence": {"reason_code": "NONFINITE_CLAIM"}}
    assert next_action(stmt) == NEXT_ACTION_BY_CODE["NONFINITE_CLAIM"]
    stmt["evidence"] = {}
    assert next_action(stmt) != NEXT_ACTION_BY_CODE["NONFINITE_CLAIM"]        # control: without the code


@pytest.mark.parametrize("kind", ["lowest", "window", "all", "subset"])
def test_claim_with_vectors_and_a_nonfinite_value_gets_nonfinite_claim(heis6, kind):
    """S2, S3 INCONCLUSIVE and S4, S8 NOT_CHECKED, all with NONFINITE_CLAIM (before: S2 and S3 without a code, S4 and
    S8 NEEDS_EIGENVECTORS, 'the claim has eigenvalues only', which is false of a claim with eigenvectors)."""
    spec, H, w, V = heis6
    for label, claim in _nonfinite_claims(w, V, kind).items():
        claim.operator = H
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cert = ce.certify(claim, spec, ce.Options())
        st = _st(cert)
        assert st["S2.eigenpairs"] == ("INCONCLUSIVE", "NONFINITE_CLAIM"), (kind, label)
        assert st["S3.completeness"] == ("INCONCLUSIVE", "NONFINITE_CLAIM"), (kind, label)
        assert st["S4.eigenspaces"] == ("NOT_CHECKED", "NONFINITE_CLAIM"), (kind, label)
        assert st["S8.degeneracy"] == ("NOT_CHECKED", "NONFINITE_CLAIM"), (kind, label)
        assert "NEEDS_EIGENVECTORS" not in {c for _, c in st.values()}, (kind, label)
        sc = cert.body["scope"]
        out = {x["quantity"]: x["reason_code"] for x in sc["out_of_scope"]}
        assert out["S4.eigenspaces"] == out["S8.degeneracy"] == "NONFINITE_CLAIM"
        assert "NONFINITE_CLAIM" in sc["reason_codes"] and cert.verify_scope()["ok"]
        for sid in ("S2.eigenpairs", "S4.eigenspaces", "S8.degeneracy"):
            assert next_action(cert.statement(sid)) == NEXT_ACTION_BY_CODE["NONFINITE_CLAIM"], (kind, label, sid)
        assert cert.validate_schema() in (True, None)


def test_s7_s5_s6_of_a_nonfinite_claim(heis6):
    spec, H, w, V = heis6
    mu = w.copy()
    mu[5] = np.nan
    opts = ce.Options.from_preset("whole-spectrum", temperatures=[1.0])
    st = _st(ce.certify(ce.Claim(mu, V, operator=H, kind="all"), spec, opts))
    assert st["S7.thermodynamics"] == ("NOT_CHECKED", "NONFINITE_CLAIM")          # before: NEEDS_WHOLE_SPECTRUM
    mu4 = w[:4].copy()
    mu4[1] = np.nan
    low = ce.Options(temperatures=[1.0], only=["S2", "S3", "S7"])
    st = _st(ce.certify(ce.Claim(mu4, V[:, :4], operator=H, kind="lowest"), spec, low))
    assert st["S7.thermodynamics"] == ("NOT_CHECKED", "NONFINITE_CLAIM")
    st = _st(ce.certify(ce.Claim(w[:4], V[:, :4], operator=H, kind="lowest"), spec, low))
    assert st["S7.thermodynamics"][0] == "CERTIFIED"                             # positive control
    opts = ce.Options(corroborate=("lapack_evr",), exact_recheck=True)
    st = _st(ce.certify(ce.Claim(mu4, V[:, :4], operator=H, kind="lowest"), spec, opts))
    assert st["S5.corroboration"] == ("INCONCLUSIVE", "NONFINITE_CLAIM")
    assert st["S6.exact_recheck"] == ("INCONCLUSIVE", "NONFINITE_CLAIM")


def test_codes_that_are_true_stay(heis6):
    """Negative controls: an eigenvalue-only claim still gets NEEDS_EIGENVECTORS in S4 and S8 (also with a non-finite
    value, for which it is true), narrowed eigenspaces stay NARROWED_BY_USER, and a finite claim gets no
    NONFINITE_CLAIM."""
    spec, H, w, V = heis6
    mu = w[:4].copy()
    mu[1] = np.nan
    st = _st(ce.certify(ce.Claim(mu, None, operator=H, kind="lowest"), spec, ce.Options()))
    assert st["S4.eigenspaces"][1] == st["S8.degeneracy"][1] == "NEEDS_EIGENVECTORS"
    assert st["S2.eigenpairs"] == ("INCONCLUSIVE", "NONFINITE_CLAIM")
    st = _st(ce.certify(ce.Claim(mu, V[:, :4], operator=H, kind="lowest"), spec, ce.Options(eigenspaces="none")))
    assert st["S4.eigenspaces"] == ("NOT_CHECKED", "NARROWED_BY_USER")
    st = _st(ce.certify(ce.Claim(w[:4], V[:, :4], operator=H, kind="lowest"), spec, ce.Options()))
    assert "NONFINITE_CLAIM" not in {c for _, c in st.values()}
    assert st["S2.eigenpairs"][0] == "CERTIFIED"


# ------------------------------------------------------------------------------------ item 2: schema 2.2
def test_written_schema_is_2_2_and_the_2_1_file_is_frozen():
    assert CERT_SCHEMA == "certify-ed/certificate/2.2"
    assert CERTIFICATE_SCHEMA["properties"]["schema"]["enum"] == ["certify-ed/certificate/2.1",
                                                                  "certify-ed/certificate/2.2"]
    assert CERTIFICATE_SCHEMA_2_1["properties"]["schema"] == {"const": "certify-ed/certificate/2.1"}
    with open(os.path.join(ROOT, "schema", "certificate-2.1.schema.json"), "rb") as f:
        raw = f.read()
    assert hashlib.sha256(raw).hexdigest() == SHA256_2_1
    assert raw.decode("utf-8") == render(CERTIFICATE_SCHEMA_2_1)
    meth = CERTIFICATE_SCHEMA["$defs"]["enclosure"]["properties"]["method"]["enum"]
    assert {"existence-only", "estimate"} <= set(meth) and \
        set(CERTIFICATE_SCHEMA_2_1["$defs"]["enclosure"]["properties"]["method"]["enum"]) < set(meth)


def _save_load(cert, tmp_path, name):
    path = cert.save(str(tmp_path / name))
    loaded = Certificate.load(path)                       # default validation: schema when jsonschema is installed
    assert loaded.verify_integrity()["ok"]
    if have_jsonschema():
        assert Certificate.load(path, validate_schema=True).validate_schema(require=True) is True
    return path, loaded


def test_certificates_of_every_new_value_load_under_default_validation(heis6, tmp_path):
    spec, H, w, V = heis6
    mu = w[:4].copy()
    mu[2] = np.inf
    _, c = _save_load(ce.certify(ce.Claim(mu, V[:, :4], operator=H, kind="lowest"), spec), tmp_path, "inf")
    assert c.body["schema"] == CERT_SCHEMA and c.body["claim"]["eigenvalues"][2] == "inf"
    mu[2] = np.nan
    _, c = _save_load(ce.certify(ce.Claim(mu, V[:, :4], operator=H, kind="lowest"), spec), tmp_path, "nan")
    assert c.body["claim"]["eigenvalues"][2] == "nan"
    mu[2] = -np.inf
    _, c = _save_load(ce.certify(ce.Claim(mu, V[:, :4], operator=H, kind="lowest"), spec), tmp_path, "minf")
    assert c.body["claim"]["eigenvalues"][2] == "-inf"
    _, c = _save_load(ce.certify(ce.Claim(w[:4], V[:, :4] * 1e-170, operator=H, kind="lowest"), spec), tmp_path, "eo")
    assert {e["method"] for e in c.body["enclosures"]} == {"existence-only"}
    op = spla.LinearOperator(H.shape, matvec=lambda x: H @ x, dtype=float)
    _, c = _save_load(ce.certify(ce.Claim(w[:3], V[:, :3], operator=op, kind="subset")), tmp_path, "bb")
    assert {e["method"] for e in c.body["enclosures"]} == {"estimate"}
    assert c.body["subject"]["operator"]["norm_upper_bound"] is None
    _, c = _save_load(ce.certify(ce.Claim(w[:4], V[:, :4], operator=H, kind="lowest", accuracy_target=np.inf), spec),
                      tmp_path, "acc")
    assert c.body["claim"]["accuracy_target"] == "inf"


@needs_jsonschema
def test_the_2_1_file_rejects_what_2_2_adds(heis6):
    """The 2.1 schema keeps rejecting these bodies (the intended signal to upgrade), and a 2.2 body as such."""
    spec, H, w, V = heis6
    mu = w[:4].copy()
    mu[1] = np.nan
    body = ce.certify(ce.Claim(mu, V[:, :4], operator=H, kind="lowest"), spec)._finalize_body(None)
    assert schema_errors(body, CERTIFICATE_SCHEMA) == []
    errs = schema_errors(body, CERTIFICATE_SCHEMA_2_1)
    assert any(e.startswith("schema:") for e in errs) and any("claim/eigenvalues/1" in e for e in errs)
    assert any("NONFINITE_CLAIM" in e for e in errs)
    as21 = dict(body, schema="certify-ed/certificate/2.1")
    assert not any(e.startswith("schema:") for e in schema_errors(as21, CERTIFICATE_SCHEMA_2_1))


@needs_jsonschema
def test_negative_controls_of_the_new_values(heis6):
    """Each new enumeration value is accepted exactly as written: a near miss is rejected."""
    spec, H, w, V = heis6
    mu = w[:4].copy()
    mu[1] = np.nan
    body = ce.certify(ce.Claim(mu, V[:, :4], operator=H, kind="lowest"), spec)._finalize_body(None)
    eo = ce.certify(ce.Claim(w[:4], V[:, :4] * 1e-170, operator=H, kind="lowest"), spec)._finalize_body(None)
    validate_certificate_body(body)
    validate_certificate_body(eo)

    def m(b, f):
        b = copy.deepcopy(b)
        f(b)
        return b
    bad = {
        "code spelled otherwise": m(body, lambda b: b["statements"][1]["evidence"].__setitem__("reason_code",
                                                                                              "NONFINITE_CLAIMS")),
        "code in scope spelled otherwise": m(body, lambda b: [x.__setitem__("reason_code", "NON_FINITE_CLAIM")
                                                              for x in b["scope"]["out_of_scope"]
                                                              if x["reason_code"] == "NONFINITE_CLAIM"]),
        "NaN instead of nan": m(body, lambda b: b["claim"]["eigenvalues"].__setitem__(1, "NaN")),
        "Infinity": m(body, lambda b: b["claim"]["eigenvalues"].__setitem__(1, "Infinity")),
        "null value": m(body, lambda b: b["claim"]["eigenvalues"].__setitem__(1, None)),
        "existence_only": m(eo, lambda b: b["enclosures"][0].__setitem__("method", "existence_only")),
        "schema 2.3": m(body, lambda b: b.__setitem__("schema", "certify-ed/certificate/2.3")),
        "accuracy target string": m(body, lambda b: b["claim"].__setitem__("accuracy_target", "none")),
    }
    for label, b in bad.items():
        with pytest.raises(SchemaValidationError):
            validate_certificate_body(b)
        assert schema_errors(b, CERTIFICATE_SCHEMA), label


def _stored():
    return sorted(f for f in os.listdir(STORED_21) if f.endswith(".json"))


def test_stored_2_1_certificates_load_with_the_2_2_reader(tmp_path):
    """Ten certificates written by 3.3.1.dev0 at 8a60887 (make_fixtures.py): all load under the default validation,
    with their hashes and scope intact, and keep their schema string. Four of them (nonfinite_nan, nonfinite_inf,
    existence_only, blackbox_estimate) did not load at 8a60887; the others did."""
    names = _stored()
    assert len(names) == 10
    for name in names:
        path = os.path.join(STORED_21, name)
        with open(path, encoding="utf-8") as f:
            raw = f.read()
        cert = Certificate.load(path)
        assert cert.body["schema"] == "certify-ed/certificate/2.1", name
        assert cert.body["environment"]["git_commit"].startswith("8a60887"), name
        rep = cert.verify_integrity()
        assert rep["ok"] and rep["body_hash_ok"] and rep["arrays_ok"], (name, rep)
        if have_jsonschema():
            assert cert.validate_schema(require=True) is True, name
        assert json.loads(raw) == cert.body                     # read, not rewritten
    # a stored file with a planted change is still refused (the reader is not lax about the hashes)
    shutil.copy(os.path.join(STORED_21, "lowest_spec.arrays.npz"), tmp_path / "lowest_spec.arrays.npz")
    with open(os.path.join(STORED_21, "lowest_spec.json"), encoding="utf-8") as f:
        body = json.load(f)
    body["claim"]["eigenvalues"][0] += 1e-3
    (tmp_path / "lowest_spec.json").write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ValueError, match="integrity"):
        Certificate.load(str(tmp_path / "lowest_spec.json"))


@needs_jsonschema
def test_stored_2_1_certificates_against_the_two_files():
    """The six that loaded at 8a60887 conform to the frozen 2.1 file; the four that did not are refused by it for
    exactly the values 2.2 adds."""
    expect_21 = {"nonfinite_nan.json": "claim/eigenvalues", "nonfinite_inf.json": "claim/eigenvalues",
                 "existence_only.json": "/method", "blackbox_estimate.json": "norm_upper_bound"}
    for name in _stored():
        with open(os.path.join(STORED_21, name), encoding="utf-8") as f:
            body = json.load(f)
        errs = schema_errors(body, CERTIFICATE_SCHEMA_2_1)
        if name in expect_21:
            assert errs and all(expect_21[name] in e or "method" in e for e in errs), (name, errs)
        else:
            assert errs == [], (name, errs)
        assert schema_errors(body, CERTIFICATE_SCHEMA) == [], name


# ------------------------------------------------------------------------------------ item 2c: the bundle field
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
    assert any("imaginary parts of 2 claimed value(s)" in x for x in c.body["not_verified"])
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
