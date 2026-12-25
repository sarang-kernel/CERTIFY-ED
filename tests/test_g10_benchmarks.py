"""Benchmark page (roadmap G-10): experiments/g10_benchmarks.py on a small point."""
import os
import sys

import numpy as np
import pytest

pytest.importorskip("flint")
pytest.importorskip("mpmath")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
import g10_benchmarks as G  # noqa: E402

import certify_ed as ce  # noqa: E402
from certify_ed.basis import magnetization_state_set  # noqa: E402


@pytest.fixture(scope="module")
def row():
    r = _row()
    if not r["arb_eig_isolated"]:                             # the rounding of the platform decides whether acb_mat.eig succeeds
        assert r["actual_error_reference"] == "mpmath" and "arb_eig_halfwidth" not in r
        pytest.skip("acb_mat.eig did not isolate the eigenvalues on this platform; the row says so")
    return r


def _row():
    spec = ce.heisenberg_chain(6, J2=0.2)
    return G.measure_point("Heisenberg J2=0.2 N=6 Sz=0", spec, magnetization_state_set(spec, 0), k=3,
                           arb_eig_max_dim=64, mp_eig_max_dim=64)


def test_point_measures_every_method(row):
    assert row["dim"] == 20 and row["k"] >= 3
    for key in ("ce_radius", "ce_existence_radius", "arb_residual_upper", "arb_residual_lower", "mp_residual",
                "arb_eig_halfwidth", "actual_error"):
        assert len(row[key]) == row["k"], key
    ce_r, lo, up = (np.array(row[k]) for k in ("ce_existence_radius", "arb_residual_lower", "arb_residual_upper"))
    assert np.all(lo <= up) and np.all(ce_r >= lo)            # the binary64 Theorem 1 bound is not below Arb's ball
    assert np.all(ce_r <= 100 * up)                           # and it is the same quantity, not a cluster radius
    assert 0 <= row["cluster_members"] <= row["k"]
    assert np.all(np.array(row["mp_residual"]) <= up) and np.all(np.array(row["mp_residual"]) >= lo)
    assert row["arb_eig_contains_claim_within_ce_radius"] is True
    assert row["mp_eig_minus_arb_mid"] < 1e-12
    assert np.all(np.array(row["actual_error"]) <= np.array(row["ce_radius"]))
    assert row["statuses"]["S2.eigenpairs"] == "CERTIFIED"


def test_page_says_what_was_compared_and_checks_the_radii(row):
    meta = G.meta_record()
    md = G.markdown([row], meta)
    assert G.MATLAB_NOTE in md and "| point | dim | k |" in md and "(all points)." in md
    assert meta["certify_ed"] == ce.__version__ and meta["capture_sha256"][:16] in md
    bad = dict(row, ce_existence_radius=[x / 1e6 for x in row["arb_residual_lower"]])     # negative control
    assert "FAILS at Heisenberg J2=0.2 N=6 Sz=0" in G.markdown([bad], meta)
    s = G.summary(row)
    assert s["ratio_max"] > 0.99 and s["ce_max"] == max(row["ce_radius"])


def test_points_are_the_e3_models():
    labels = [p[0] for p in G.points((12,))]
    assert labels == ["Heisenberg J2=0.2 N=12 Sz=0", "TFIM h=1 N=12", "t-V V=1.5 N=12 nf=6"]


def test_arb_isolation_failure_is_reported(monkeypatch):
    import certify_ed.rigorous as R

    def fail(*a, **k):
        raise ArithmeticError("no isolation")
    monkeypatch.setattr(R, "arb_eigenvalues", fail)
    spec = ce.heisenberg_chain(4)
    r = G.measure_point("H4", spec, magnetization_state_set(spec, 0), k=2, arb_eig_max_dim=64, with_mp=False)
    assert r["arb_eig_isolated"] is False and "arb_eig_halfwidth" not in r and r["arb_eig_seconds"] >= 0
    assert "| not isolated |" in G.markdown([r], G.meta_record())


def test_k_is_extended_past_a_degenerate_cluster():
    spec = ce.heisenberg_chain(4)
    states = magnetization_state_set(spec, 0)
    w = np.linalg.eigvalsh(ce.build_bitwise(spec, states).toarray())
    k = next(i for i in range(1, w.size) if w[i] - w[i - 1] < 1e-8)        # a cut inside a cluster
    r = G.measure_point("H4", spec, states, k=k, arb_eig_max_dim=0, with_mp=False)
    assert r["k"] > k and (r["k"] == w.size or w[r["k"]] - w[r["k"] - 1] > 1e-8)


def test_page_gives_the_error_interval_multiplicity_and_the_checked_points(row):
    s = G.summary(row)
    assert row["actual_error_reference"] == "arb"
    assert s["err_lower"] <= s["err_max"] <= s["err_upper"]
    assert s["err_upper"] - s["err_lower"] <= 2 * max(row["arb_eig_halfwidth"]) + 1e-30
    assert row["actual_error_lower"] == [max(0.0, e - h) for e, h in zip(row["actual_error"], row["arb_eig_halfwidth"])]
    md = G.markdown([row], dict(G.meta_record(), record="docs/results/g10_x.json"))
    assert f"[{G._f(s['err_lower'])}, {G._f(s['err_upper'])}]" in md and "`docs/results/g10_x.json`" in md
    from certify_ed.envcapture import package_record
    kind = package_record()["hash_kind"]                   # None without git on the path in a checkout
    assert "At the 1 of 1 points where Arb enclosed" in md
    assert (f"kind {kind}:" if kind else "package hash not known") in md
    assert "package hash not known" in G.markdown([row], dict(G.meta_record(), source_hash=None, hash_kind=None))
    no_hash = dict(G.meta_record(), source_hash=None, hash_kind="source_hash")     # a kind without a hash
    assert "package hash not known" in G.markdown([row], no_hash)
    spec = ce.heisenberg_chain(6, J2=0.2)
    w = np.linalg.eigvalsh(ce.build_bitwise(spec, magnetization_state_set(spec, 0)).toarray())
    assert row["largest_multiplicity"] == G._largest_multiplicity(w)
    assert G._largest_multiplicity([0.0, 1e-12, 2e-12, 1.0, 1.0, 2.0]) == 3


def test_points_above_the_dimension_limit_say_not_run():
    spec = ce.heisenberg_chain(4)
    r = G.measure_point("H4", spec, magnetization_state_set(spec, 0), k=2, arb_eig_max_dim=0, mp_eig_max_dim=0)
    assert r["arb_eig_run"] is False and r["mp_eig_run"] is False and "actual_error" not in r
    md = G.markdown([r], dict(G.meta_record(), mp_eig_max_dim=0))
    assert md.count("| not run |") == 2 and "| not run | not run |" in md      # Arb column; both cost cells
    assert "| no reference |" in md and "(mp.eigsy, run up to dimension 0)" in md
    assert "Arb enclosed the eigenvalues at no point" in md


def test_page_compares_theorem_1_radii_and_shows_the_reported_radius_apart():
    spec = ce.heisenberg_chain(4)                                 # its Sz = 0 block has degenerate levels
    states = magnetization_state_set(spec, 0)
    w = np.linalg.eigvalsh(ce.build_bitwise(spec, states).toarray())
    k = next(i for i in range(1, w.size) if w[i] - w[i - 1] < 1e-8)        # a cut inside a degenerate level
    r = G.measure_point("H4", spec, states, k=k, arb_eig_max_dim=0, with_mp=False)
    s = G.summary(r)
    member = [(i > 0 and w[i] - w[i - 1] < 1e-8) or (i + 1 < w.size and w[i + 1] - w[i] < 1e-8) for i in range(r["k"])]
    assert r["cluster_members"] == sum(member) >= 2
    assert r["ce_existence_radius"] != r["ce_radius"]            # the reported radius of a member is the cluster radius
    assert all(e == c for e, c, m in zip(r["ce_existence_radius"], r["ce_radius"], member) if not m)
    assert s["ce_max"] == max(r["ce_existence_radius"])
    assert s["reported_max"] == max(r["ce_radius"])
    assert s["ratio_max"] == max(e / a for e, a in zip(r["ce_existence_radius"], r["arb_residual_upper"]))
    md = G.markdown([r], G.meta_record())
    assert "certify-ed Theorem 1 radius (max)" in md and "certify-ed reported radius (max)" in md
    assert "rounded outward to binary64" in md and "Theorem 1 radius is at least the lower end" in md


def test_main_records_both_dimension_limits(tmp_path):
    rec = tmp_path / "g10.json"
    G.main(["--quick", "--arb-eig-max-dim", "0", "--mp-eig-max-dim", "0", "--out", str(tmp_path),
            "--record", str(rec), "--md", str(tmp_path / "B.md")])
    import json
    meta = json.loads(rec.read_text(encoding="utf-8"))["meta"]
    assert meta["arb_eig_max_dim"] == 0 and meta["mp_eig_max_dim"] == 0
    assert "(mp.eigsy, run up to dimension 0)" in (tmp_path / "B.md").read_text(encoding="utf-8")
