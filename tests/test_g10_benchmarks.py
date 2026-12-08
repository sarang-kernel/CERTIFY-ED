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
    spec = ce.heisenberg_chain(6, J2=0.2)
    return G.measure_point("Heisenberg J2=0.2 N=6 Sz=0", spec, magnetization_state_set(spec, 0), k=3,
                           arb_eig_max_dim=64, mp_eig_max_dim=64)


def test_point_measures_every_method(row):
    assert row["dim"] == 20 and row["k"] >= 3
    for key in ("ce_radius", "arb_residual_upper", "arb_residual_lower", "mp_residual", "arb_eig_halfwidth",
                "actual_error"):
        assert len(row[key]) == row["k"], key
    ce_r, lo, up = (np.array(row[k]) for k in ("ce_radius", "arb_residual_lower", "arb_residual_upper"))
    assert np.all(lo <= up) and np.all(ce_r >= lo)            # the binary64 bound is not below Arb's lower end
    assert np.all(np.array(row["mp_residual"]) <= up) and np.all(np.array(row["mp_residual"]) >= lo)
    assert row["arb_eig_contains_claim_within_ce_radius"] is True
    assert row["mp_eig_minus_arb_mid"] < 1e-12
    assert np.all(np.array(row["actual_error"]) <= ce_r)
    assert row["statuses"]["S2.eigenpairs"] == "CERTIFIED"


def test_page_says_what_was_compared_and_checks_the_radii(row):
    meta = G.meta_record()
    md = G.markdown([row], meta)
    assert G.MATLAB_NOTE in md and "| point | dim | k |" in md and "(all points)." in md
    assert meta["certify_ed"] == ce.__version__ and meta["capture_sha256"][:16] in md
    bad = dict(row, ce_radius=[x / 1e6 for x in row["arb_residual_lower"]])     # negative control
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
