"""F-02: the readers on files from the codes themselves (tests/fixtures/ed_codes_real, each folder with its
PROVENANCE.md): ALPS output files from runs, and the SPINPACK result lines printed in SPINPACK's documentation. Where
a code could not be built or run, its reader is tested only against the documented layout or the writer source
(tests/test_io_ed_codes.py); docs/integrations/ed_codes.md says which."""
import os

import numpy as np
import pytest

import certify_ed as ce
from certify_ed.io import claim_from_alps, read_alps_spectrum
from certify_ed.io.alps import read_alps_parameters

REAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "ed_codes_real")
ALPS_FULL = os.path.join(REAL, "alps", "parm_fulldiag.task1.out.h5")
ALPS_SPARSE = os.path.join(REAL, "alps", "parm_sparsediag.task1.out.h5")


def _status(cert, sid):
    return {s["id"].split(".")[0]: s["status"] for s in cert.statements}[sid]


@pytest.fixture(scope="module")
def chain8():
    """The Sz = 0 block of the periodic Heisenberg chain of 8 sites, as the ALPS runs define it."""
    spec = ce.heisenberg_chain(8)
    states = ce.u1_state_set(spec, 4)
    H = ce.build_bitwise(spec, states).tocsr()
    w, V = np.linalg.eigh(H.toarray())
    return spec, states, H, w, V


# ============================================================================================ ALPS 3.0.0
def test_alps_fulldiag_file_is_the_block_spectrum(chain8):
    pytest.importorskip("h5py")
    spec, states, H, w, V = chain8
    secs = read_alps_spectrum(ALPS_FULL)
    assert [s["index"] for s in secs] == [str(i) for i in range(8)]
    assert [s["energies"].size for s in secs] == [10, 8, 9, 8, 10, 8, 9, 8]
    for i, s in enumerate(secs):                                  # momentum 2 pi i / 8, written as text
        assert s["quantumnumbers"]["TOTAL_MOMENTUM"] == pytest.approx(2 * np.pi * i / 8, abs=1e-15)
        assert s["quantumnumbers_text"]["TOTAL_MOMENTUM"].startswith("0" if i == 0 else str(2 * np.pi * i / 8)[:6])
        assert np.all(np.diff(s["energies"]) >= 0) and s["eigenvectors"] is None and s["basis"] is None
    allw = np.sort(np.concatenate([s["energies"] for s in secs]))
    np.testing.assert_allclose(allw, w, rtol=0, atol=1e-12)
    params = read_alps_parameters(ALPS_FULL)
    assert params["L"] == 8 and params["MODEL"] == "spin" and params["LATTICE"] == "chain lattice"
    assert params["Sz_total"] == 0 and params["SAVE_EIGENVECTORS"] == 1


def test_alps_sparsediag_holds_the_lowest_of_each_sector():
    pytest.importorskip("h5py")
    full, sparse = read_alps_spectrum(ALPS_FULL), read_alps_spectrum(ALPS_SPARSE)
    assert len(sparse) == len(full) == 8
    for f, s in zip(full, sparse):
        assert s["quantumnumbers"] == f["quantumnumbers"]
        np.testing.assert_allclose(s["energies"], f["energies"][:4], rtol=0, atol=1e-10)


def test_alps_claim_records_parameters_and_its_lowest_energies_certify(chain8):
    pytest.importorskip("h5py")
    spec, states, H, w, V = chain8
    claim = claim_from_alps(ALPS_FULL, sector=0, kind="subset")
    assert claim.eigenvectors is None and claim.producer["parameters"]["L"] == 8
    assert claim.producer["quantumnumbers_text"] == {"TOTAL_MOMENTUM": "0"}
    assert claim.producer["n_sectors"] == 8
    # the file's energies of the whole block, sorted, with eigenvectors of the block from a second route
    allw = np.sort(np.concatenate([s["energies"] for s in read_alps_spectrum(ALPS_FULL)]))
    k = next(i for i in range(3, 20) if w[i] - w[i - 1] > 1e-6)              # cut at a gap
    cert = ce.certify(ce.Claim(allw[:k], V[:, :k], operator=H, kind="lowest", states=states,
                               producer={"name": "ALPS", "file": os.path.basename(ALPS_FULL)}), spec)
    assert _status(cert, "S1") == "CERTIFIED" and _status(cert, "S2") == "CERTIFIED", cert.summary()
    assert _status(cert, "S3") == "CERTIFIED"
    bad = allw[:k].copy()                                                    # negative control
    bad[0] += 1e-3
    cert = ce.certify(ce.Claim(bad, V[:, :k], operator=H, kind="lowest", states=states), spec)
    assert _status(cert, "S2") != "CERTIFIED"


# ============================================================================== SPINPACK, documentation examples
SPINPACK_DOC = os.path.join(REAL, "spinpack_doc")


def test_spinpack_output_lines_of_the_documentation():
    """The eigenvalues that the SPINPACK documentation prints for the periodic N = 5 chain (all states, a4) are the
    spectra of certify-ed's matrices of the same sectors to the 8 printed decimals; nud=a,b has a up spins."""
    from certify_ed.io import read_spinpack_energies
    path = os.path.join(SPINPACK_DOC, "example_lc5_results.txt")
    r = read_spinpack_energies(path, layout="output")
    spec = ce.heisenberg_chain(5)
    for nup in (0, 1, 2):
        sel = [e for e, s in zip(r["energies"], r["sectors"]) if s == f"nud={nup},{5 - nup}"]
        ref = np.linalg.eigvalsh(ce.build_bitwise(spec, ce.u1_state_set(spec, nup)).toarray())
        assert len(sel) == ref.size                                  # wrapped lines continue the list
        np.testing.assert_allclose(np.sort(sel), ref, rtol=0, atol=5.1e-9)
    assert r["sectors"][-2:] == [None, None] and r["energies"][-2:].tolist() == [-0.75, 1.25]
    claim = ce.claim_from_spinpack(path, layout="output", sector="nud=2,3", states=ce.u1_state_set(spec, 2))
    assert claim.eigenvalues.size == 10 and claim.producer["layout"] == "output"
    assert set(claim.producer["sectors"]) == {"nud=2,3"}
    with pytest.raises(ce.io.FormatError, match="pass sector="):       # 3 sectors and a sym_k sub-block line
        ce.claim_from_spinpack(path, layout="output")
    with pytest.raises(ce.io.FormatError, match="pass sector="):       # 2 sectors
        ce.claim_from_spinpack(os.path.join(SPINPACK_DOC, "example_lc2_results.txt"), layout="output")
    r2 = read_spinpack_energies(os.path.join(SPINPACK_DOC, "example_lc2_results.txt"), layout="output")
    assert r2["energies"].tolist() == [-1.5, 0.5, 0.5] and r2["sectors"] == ["nud=1,1", "nud=1,1", "nud=0,2"]


def test_spinpack_output_of_one_sector_needs_no_sector_argument(tmp_path):
    p = tmp_path / "one.txt"
    p.write_text("# nud=1,4 a4 eigenvals=  -0.55901699  -0.55901699  +0.55901699  +0.55901699\n"
                 "#                        +1.25000000\n")
    claim = ce.claim_from_spinpack(str(p), layout="output")
    assert claim.eigenvalues.size == 5 and set(claim.producer["sectors"]) == {"nud=1,4"}
    q = tmp_path / "subblock.txt"
    q.write_text("#a4 sym_k= 0 0  eigenvals=  -0.75000000  +1.25000000\n")       # result lines without nud= only
    for sector in (None, "nud=1,4"):
        with pytest.raises(ce.io.FormatError, match="does not read lines without nud=.*read_spinpack_energies"):
            ce.claim_from_spinpack(str(q), layout="output", sector=sector)
    from certify_ed.io import read_spinpack_energies
    assert read_spinpack_energies(str(q), layout="output")["energies"].tolist() == [-0.75, 1.25]


def test_spinpack_output_with_a_non_finite_token_is_refused(tmp_path):
    from certify_ed.io import read_spinpack_energies
    p = tmp_path / "bad.txt"
    p.write_text("# nud=1,4 a4 eigenvals=  -0.55901699  nan  +0.55901699\n")
    with pytest.raises(ce.io.FormatError, match="non-finite"):
        read_spinpack_energies(str(p), layout="output")
