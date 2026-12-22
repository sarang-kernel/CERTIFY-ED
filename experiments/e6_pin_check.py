"""Check that pinning tests kill their mutants (3.2.2, roadmap N-02; extended for the E6 verdicts).

The default table PINNED lists every mutant whose survivor received the verdict 'test gap' or 'soundness-relevant' in
docs/results/E6_verdicts.md, and the benign and rule-classified survivors that have tests. Each entry names the
module, the text of the source line (stripped), the mutation as e6_mutation.describe writes it, which of the equal
sites on equal lines it is (0 for the first in the order of e6_mutation.mutation_sites), the tests that pin it
(node ids) and the runs and lines of its survivors. The site is found at run time by that line text and operator,
not by a site index, so an edit elsewhere in the module does not move it; an entry whose line is gone is reported as
'site moved', not run.

The test files of all entries first run once on an unmutated copy of certify_ed; they must pass. Each mutant is then
written into a copy and its entry's test files run against it. A mutant counts as killed only when pytest returns 1
and at least one of the entry's named tests is among the FAILED tests (an ERROR, a collection failure or another
test's failure does not count). The record keeps each failure with its kind and pytest's one-line message.

--set 3.2 runs the table of 3.2.2 instead: the eight survivors of the 3.2 sample at their site indices in v3.2.0 (they
report 'site moved' at later commits); there any FAILED test of tests/test_e6_pins.py counts. The copies are made in
CERTIFY_ED_E6_COPY_DIR when it is set.

usage: python experiments/e6_pin_check.py [--set head|3.2] [--out e6_pin_check.json]
The record (JSON) holds the baseline run, the outcome per mutant and the source and test fingerprints of the tree
(provenance).
"""
import argparse
import ast
import datetime
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from e6_mutation import apply_mutation, describe, mutation_sites  # noqa: E402

P, V, Q = "tests/test_e6_pins.py", "tests/test_e6_verdicts.py", "tests/test_cluster_square.py"

# (module, site index, mutation, line on dev/3.2 = v3.2.0 for these modules)
SURVIVORS_3_2 = [
    ("checker.py", 494, "Add->Sub", 535),
    ("sectors.py", 1, "Or->And", 57),
    ("eigenspace.py", 11, "Mult->Div", 151),
    ("eigenspace.py", 55, "Div->Mult", 147),
    ("eigenspace.py", 73, "Mult->Div", 129),
    ("exact_sectors.py", 26, "FloorDiv->Mult", 202),
    ("localops.py", 232, "constant 0.0->1.0", 189),
    ("spectrum.py", 38, "And->Or", 103),
]

# (module, source line text, mutation, n-th equal site on equal lines, named tests, survivors as run:line)
PINNED = [
    ("construct.py", "if asym.nnz == 0 or float(abs(asym).max()) == 0.0:", "constant 0->1", 0,
     (V + "::test_hermitian_part_symmetrises_a_single_nonreal_diagonal_entry",
      V + "::test_low_energy_audit_bounds_the_defect_of_the_hermitian_part"),
     "3.2.1:220 3.2.3:220 3.3.0:222"),
    ("construct.py", "c += (x & np.uint64(1)).astype(np.int64)", "constant 1->2", 0,
     (V + "::test_popcount_fallback_counts_the_set_bits",
      V + "::test_fermion_signs_do_not_depend_on_the_popcount_path"),
     "3.2.1:139 3.2.3:139 3.3.0:140"),
    ("certify.py", "if r.negative == k and not distinct:", "And->Or", 0,
     (V + "::test_s3_keeps_the_unclaimed_count_when_the_claim_is_not_distinct",),
     "3.2.1:640"),
    ("certify.py", "if r.negative == k and not distinct:", "Eq->NotEq", 0,
     (V + "::test_s3_keeps_the_unclaimed_count_when_the_claim_is_not_distinct",),
     "3.2.3:650"),
    ("checker.py", 'w["separated"] = bool(all(hi < gd - dd or lo > gd + dd for lo, hi, _ in comps))', "Add->Sub", 0,
     (P + "::test_witness_window_meeting_the_top_component_is_not_separated",),
     "3.2.1:535"),
    ("checker.py", "keep = (RE != 0) | (IM != 0)", "constant 0->1", 1,
     (V + "::test_exact_matrix_keeps_a_unit_imaginary_entry",
      V + "::test_exact_recheck_refuses_a_non_hermitian_declared_model"),
     "3.2.1:234"),
    ("certify.py", "z = rng.standard_normal(n) + (1j * rng.standard_normal(n) if not spec.is_real() else 0.0)",
     "Mult->Div", 0,
     (V + "::test_probe_vectors_are_gaussian_in_both_parts",),
     "3.2.1:519"),
    ("sectors.py", "cplx = np.iscomplexobj(V.data) or np.iscomplexobj(H.data) or np.iscomplexobj(Hs.data)",
     "Or->And", 0,
     (P + "::test_audit_sector_uses_complex_constants_when_any_input_is_complex",),
     "3.2.1:57"),
    ("certify.py", "Hh = ((Hp + Hp.conj().T) / 2).tocsr() if herm > 0 else Hp", "constant 0->1", 0,
     (V + "::test_model_shift_compares_the_hermitian_part_of_the_producer_matrix",),
     "3.2.1:493"),
    ("sectors.py", "if not np.all(ds == ds[0]):", "drop Not", 0,
     (V + "::test_restrict_to_u1_takes_a_one_sector_support",),
     "3.2.1:179"),
    ("checker.py", "return min(max(64 * (hi - lo), scale / 10 ** 11), gap / 4)", "constant 4->5", 0,
     (V + "::test_plan_points_bracket_a_multiplet_next_to_a_single_value",),
     "3.2.1:443"),
    ("sectors.py", "ok = abs(tH - ts) <= rtol * scale and abs(fH - fs) <= rtol * scale", "Mult->Div", 0,
     (V + "::test_trace_check_tolerance_scales_with_the_frobenius_norm",),
     "3.2.1:120"),
    ("exact_sectors.py", "return nu // factor, beta / (b * den)", "FloorDiv->Mult", 0,
     (P + "::test_complex_sector_block_count_through_real_embedding",),
     "3.2.1:202"),
    ("certify.py", "margin = max(1e-8 * scale, 16 * float(rad.max()))", "constant 16->17", 0,
     (V + "::test_minimal_margin_is_sixteen_radii",),
     "3.1.0:403 3.2.1:558"),
    ("localops.py", "return [(-1, np.array([0.0, 1.0], dtype=complex))]", "constant 0.0->1.0", 0,
     (P + "::test_fermion_letter_amplitudes_are_pinned",),
     "3.2.1:189"),
    ("certify.py", '"rigorous": enc.rigorous, "sector_lift_shift": eps_shift if audit is not None else None,',
     "IsNot->Is", 0,
     (V + "::test_s2_records_the_sector_lift_shift_of_a_sector_claim",),
     "3.2.1:1054"),
    ("spectrum.py", "merged[-1] = SpectrumInterval(m.lo, max(m.hi, iv.hi), m.count + iv.count, m.counted and "
                    "iv.counted,",
     "And->Or", 0,
     (P + "::test_merged_interval_is_counted_only_when_both_parts_are",),
     "3.2.1:103"),
    ("certify.py", "lip = max(3.5, math.sqrt((1 + eta) / (1 - eta)) + (1 + eta) / (1 - eta))", "Add->Sub", 1,
     (V + "::test_s4_bound_moves_by_the_proven_lipschitz_factor",),
     "3.2.3:1393"),
    ("fp.py", 'row_comp = int(np.prod(shape[1:], dtype=np.int64)) * (2 if dtype.kind == "c" else 1)',
     "constant 2->3", 0,
     (V + "::test_tiny_nonzero_indices_of_a_chunked_complex_scan",),
     "3.2.3:292"),
    ("certify.py", "Hn_ = adapter.norm_upper() or 1.0", "constant 1.0->2.0", 0,
     (V + "::test_default_accuracy_target_of_the_zero_operator",),
     "3.2.3:1109"),
    ("checker.py", "M = np.zeros((n, n), dtype=object); M[:] = 0", "constant 0->1", 0,
     (V + "::test_exact_recheck_fails_a_claim_that_omits_the_lowest_eigenvalue",),
     "3.2.3:403"),
    ("eigenspace.py", "half = L / 2", "constant 2->3", 0,
     (V + "::test_quantum_number_certified_below_half_the_lattice_spacing",),
     "3.2.3:169"),
    ("eigenspace.py", "labels = [round(x / L) * L for x in e]", "Div->Mult", 0,
     (V + "::test_quantum_number_snapped_to_a_half_integer_lattice",),
     "3.2.3:168"),
    ("certify.py", "if clash or not (JL > window[0] and JU < window[1]):", "Or->And", 0,
     (V + "::test_s4_refuses_a_cluster_whose_interval_meets_another_claimed_pair",),
     "3.2.3:1407"),
    ("checker.py", "next_hint = float(top) + max(1e-6, 1e-6 * abs(float(top)))", "Mult->Div", 0,
     (V + "::test_plan_points_default_hint_above_the_top",),
     "3.2.3:438"),
    ("exact_sectors.py", "cols[k][t] = (a + pp * cr, b + pp * ci)", "Add->Sub", 0,
     (V + "::test_sector_recheck_fails_a_claim_that_omits_the_sector_ground_state",),
     "3.1.0:141"),
    ("checker.py", "if m < 2 and nm < 2:", "constant 2->3", 0,
     (V + "::test_plan_points_bracket_a_multiplet_next_to_a_single_value",),
     "3.2.3:458"),
    ("exact_sectors.py", "return [(1, 0), (0, 1), (-1, 0), (0, -1)][(4 * j // n) % 4]", "drop USub", 1,
     (V + "::test_unit_character_values", V + "::test_full_space_recheck_counts_both_complex_momenta"),
     "3.2.3:289"),
    ("certify.py", "return int(max(1, (mb * 2 ** 20) // (max(1, n) * (16 if cplx else 8) * 3)))", "constant 2->3", 0,
     (V + "::test_kato_temple_block_fits_the_memory_budget",),
     "3.2.3:257"),
    ("eigenspace.py", "D = (A - B).tocsr()", "Sub->Add", 0,
     (V + "::test_commutes_signed_permutation_on_commuting_and_anticommuting_pairs",),
     "3.2.3:60 3.3.0:65"),
    ("certify.py", "if not (ra.conclusive and rb.conclusive):", "And->Or", 0,
     (V + "::test_window_with_an_edge_on_an_eigenvalue_is_inconclusive",),
     "3.3.0:780"),
    ("checker.py", 'if status == "INCONCLUSIVE" and top_excess and comps[-1][2] == 1:', "And->Or", 0,
     (V + "::test_no_witness_count_below_a_top_multiplet",),
     "3.3.0:541"),
    ("certify.py", "if add_up(s1, b1) < sub_down(e, beta_e) and sub_down(s2, b2) > add_up(e, beta_e):", "And->Or", 0,
     (V + "::test_edge_count_needs_both_sides_of_the_collar",),
     "3.3.0:849"),
    ("fp.py", "err = (a - (s - bb)) + (T - bb)", "Sub->Add", 0,
     (V + "::test_two_sum_sequence_recovers_every_rounding_error",
      V + "::test_exact_sum_of_negligible_terms_and_two_large_ones"),
     "3.3.0:597"),
    ("exact_sectors.py", "np.add.at(pi_, idx, (xr * ci + xi * cr) * pho)", "Add->Sub", 0,
     (V + "::test_sector_recheck_of_complex_claimed_vectors",
      V + "::test_sector_recheck_of_an_imaginary_vector_of_the_conjugate_sector"),
     "3.3.0:349"),
    ("basis.py", "ph = ph * p", "Mult->Div", 0,
     (V + "::test_cyclic_isometry_with_a_complex_phase_generator",),
     "3.1.0:154"),
    ("checker.py", "row_sum = 0", "constant 0->1", 0,
     (V + "::test_exact_residual_of_an_exact_factorization_is_zero",),
     "3.1.0:120"),
    ("sectors.py", "if rows.size == 0:", "constant 0->1", 0,
     (V + "::test_restrict_to_u1_takes_a_one_sector_support",),
     "3.1.0:171"),
    ("certify.py", 's6_gate = _gate(sel, budget, "S6", estimate_mb=_mb(n6 * n6, 48) if n6 else None,', "Mult->Div", 0,
     (V + "::test_s6_is_gated_by_its_memory_estimate",),
     "3.1.0:1018"),
    ("compose.py", "m_build = 0.0     # rounding of CERTIFY-ED's own reference blocks (statements refer to the "
                   "exact spec)",
     "constant 0.0->1.0", 0,
     (V + "::test_low_energy_builder_shift_is_the_largest_sector_shift",),
     "3.1.0:62"),
    ("certify.py", 'elif enc is None or opts.eigenspaces == "none":', "Or->And", 0,
     (V + "::test_eigenspaces_none_narrows_s4",),
     "3.1.0:911"),
    ("sectors.py", "wh = int(np.diff(H.indptr).max()) if H.shape[0] else 1", "constant 1->2", 0,
     (V + "::test_audit_sector_of_an_empty_operator_uses_width_one",),
     "3.1.0:64"),
    ("checker.py", "return ExactMatrix(np.zeros(0, np.int64), np.zeros(0, np.int64), z, z, 1, weights)",
     "constant 0->1", 0,
     (V + "::test_exact_matrix_of_a_spec_without_terms_is_empty",
      V + "::test_exact_recheck_of_a_spec_without_terms_ends_with_a_status"),
     "3.1.0:217"),
    ("eigenspace.py", "return float(up(2 * g * O_norm * projector_error + rounding))", "Mult->Div", 1,
     (P + "::test_observable_bound_main_term",),
     "3.2.1:129"),
    ("eigenspace.py", "rnd = add_up(rnd, mul_up(mul_up(10.0 * g * g * U, S_round), one_eta))", "Mult->Div", 1,
     (P + "::test_label_bound_rounding_term_scales_with_cluster_size",),
     "3.2.1:151 (rewritten; the head's rounding term)"),
    ("eigenspace.py", "q = div_up(eta, sub_down(1.0, eta))                                     # 2 kappa + kappa^2 "
                      "= eta / (1 - eta)",
     "constant 1.0->2.0", 0,
     (P + "::test_label_bound_kappa_term_with_planted_eta",),
     "3.2.1:147 (rewritten; the head's kappa term)"),
    ("certify.py", 'if _meth == "dense":', "Eq->NotEq", 0,
     (V + "::test_s3_gate_uses_the_estimate_of_the_chosen_method",),
     "3.1.0:809 (rewritten; the head's method test)"),
    ("fp.py", "+ 3.0 * g * (1 + 4 * U) ** 2 + 2 * (1 + 4 * U))", "constant 1->2", 0,
     (V + "::test_residual_entry_count_formula",),
     "3.3.0:330"),
    ("eigenspace.py", '"statement": f"tr(P {name}) in [{val - bound:.15g}, {val + bound:.15g}]"}', "Sub->Add", 0,
     (V + "::test_observable_statement_text_names_the_certified_interval",),
     "3.3.0:142"),
    ("inertia.py", "+ U * float(np.max(modulus_up(S.diagonal()))) * 2)", "constant 2->3", 0,
     (V + "::test_apriori_backward_error_of_the_sparse_inertia",),
     "3.3.0:217"),
    ("certify.py", "if (idx == len(sigmas) - 1 and r.conclusive and r.beta + eps_shift >= (sigma - hi_k) / 2",
     "GtE->Gt", 0,
     (V + "::test_final_probe_widens_when_the_backward_error_reaches_half_the_margin",),
     "3.3.0:664"),
    ("compose.py", "eta = up(fro_upper(G) + gamma_dot(wmax, cplx) * (wf * wf))      # a product, not a library "
                   "power (3.3.1.dev0)",
     "Mult->Div", 1,
     (Q + "::test_the_eta_of_certify_low_energy_pins_the_product",),
     "3.3.0:235 (power replaced by a product)"),
    ("spec.py", 'S = f"{sps - 1}/2" if (sps - 1) % 2 else str((sps - 1) // 2)', "constant 2->3", 0,
     (V + "::test_quspin_spin_three_halves_basis_is_spin_three_halves",),
     "3.3.0:201"),
    ("fp.py", "return (products * (1.0 + gamma(w + 1)) + 2.0 * g * w * (1.0 + gamma(w)) * (1 + 4 * U)", "Add->Sub", 2,
     (V + "::test_residual_entry_count_formula",),
     "3.3.0:329"),
    ("fp.py", "idx, mags = _scan_chunk(np.asarray(src[r:r + step]), threshold)", "Add->Sub", 0,
     (V + "::test_tiny_nonzero_finds_an_entry_in_the_last_row_chunk",),
     "3.4.1:579 (re-run without the pin-table check)"),
    ("fp.py", "t = math.sqrt(float(n)) * residual_entry_count(w, complex_arith) * _GUARD * _GUARD", "Mult->Div", 1,
     (V + "::test_residual_additive_term_keeps_its_guard_factors",),
     "3.4.1:436 (re-run without the pin-table check)"),
    ("spectrum.py", "keys = np.round(S / atol).astype(np.int64) if atol > 0 else S", "constant 0->1", 0,
     (V + "::test_sector_blocks_group_values_within_atol",),
     "3.4.1:70 (re-run without the pin-table check)"),
    ("checker.py", "Af = np.array([[float(int(x) >> s_down) if x >= 0 else -float((-int(x)) >> s_down) for x in row]",
     "drop USub", 1,
     (V + "::test_inertia_exact_of_huge_negative_entries_is_tight",),
     "3.4.1:398 (re-run without the pin-table check)"),
]


def _source(mod):
    with open(os.path.join(ROOT, "certify_ed", mod), encoding="utf-8") as fh:
        return fh.read()


def resolve(mod, text, desc, nth=0, src=None):
    """Site index of the nth mutation site of module mod whose operator is desc and whose source line (stripped) is
    text, or None when there are fewer such sites."""
    src = _source(mod) if src is None else src
    lines = src.splitlines()
    same = [i for i, (kind, node) in enumerate(mutation_sites(ast.parse(src)))
            if describe(kind, node) == desc and lines[node.lineno - 1].strip() == text]
    return same[nth] if nth < len(same) else None


def _copy(scratch, files):
    shutil.copytree(os.path.join(ROOT, "certify_ed"), os.path.join(scratch, "certify_ed"),
                    ignore=shutil.ignore_patterns("__pycache__"))
    os.makedirs(os.path.join(scratch, "tests"))
    for f in ["tests/conftest.py"] + sorted(set(files)):
        shutil.copy(os.path.join(ROOT, f), os.path.join(scratch, "tests", os.path.basename(f)))


def _pytest(scratch, files, timeout):
    """Run the files in scratch; returncode, failures [{'test', 'kind', 'message'}], last summary line, seconds."""
    env = dict(os.environ, PYTHONPATH=scratch, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", COLUMNS="400")
    env.pop("PYTHONSAFEPATH", None)
    t0 = time.time()
    args = [os.path.join("tests", os.path.basename(f)) for f in sorted(set(files))]
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rfE", "-p", "no:cacheprovider", "--basetemp",
                        os.path.join(scratch, "bt")] + args, cwd=scratch, capture_output=True, text=True, env=env,
                       timeout=timeout)
    failures = []
    for line in p.stdout.splitlines():
        if line.startswith(("FAILED ", "ERROR ")):
            kind, _, rest = line.partition(" ")
            test, _, message = rest.partition(" - ")
            failures.append({"test": test.replace(os.sep, "/"), "kind": kind, "message": message.strip()})
    return p.returncode, failures, (p.stdout.strip().splitlines() or [""])[-1], round(time.time() - t0, 1)


def _base(test):
    return test.split("[")[0]


def baseline(files, timeout=3600):
    """The test files on an unmutated copy: they must pass (return code 0)."""
    with tempfile.TemporaryDirectory(prefix="e6pin_", dir=os.environ.get("CERTIFY_ED_E6_COPY_DIR")) as scratch:
        _copy(scratch, files)
        rc, failures, summary, seconds = _pytest(scratch, files, timeout)
    return {"files": sorted(set(files)), "returncode": rc, "failures": failures, "summary": summary, "seconds": seconds}


def run_mutant(mod, idx, files, named=None, timeout=3600):
    """Apply the mutant at site idx of mod to a copy, run files; outcome 'killed' only for return code 1 with a
    FAILED test among named (any FAILED test when named is None)."""
    rec = {}
    with tempfile.TemporaryDirectory(prefix="e6pin_", dir=os.environ.get("CERTIFY_ED_E6_COPY_DIR")) as scratch:
        _copy(scratch, files)
        mutated, _, _ = apply_mutation(_source(mod), idx)
        with open(os.path.join(scratch, "certify_ed", mod), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(mutated)
        rc, failures, summary, seconds = _pytest(scratch, files, timeout)
    named_failed = [f["test"] for f in failures if f["kind"] == "FAILED"
                    and (named is None or _base(f["test"]) in {_base(t) for t in named})]
    rec.update(returncode=rc, failures=failures, named_failed=named_failed, summary=summary, seconds=seconds,
               outcome="killed" if rc == 1 and named_failed else "survived" if rc == 0 else "not killed")
    return rec


def check(timeout=3600):
    """The head table PINNED: baseline, then each mutant."""
    files = sorted({t.split("::")[0] for e in PINNED for t in e[4]})
    base = baseline(files, timeout)
    print(f"baseline: {base['summary']}", flush=True)
    out = []
    if base["returncode"] != 0:
        return base, out
    for mod, text, desc, nth, tests, survivors in PINNED:
        src = _source(mod)
        idx = resolve(mod, text, desc, nth, src)
        rec = {"module": mod, "line_text": text, "mutation": desc, "nth": nth, "tests": list(tests),
               "survivors": survivors}
        if idx is None:
            rec["outcome"] = "site moved"
        else:
            kind, node = mutation_sites(ast.parse(src))[idx]
            rec.update(site=idx, line=node.lineno)
            rec.update(run_mutant(mod, idx, sorted({t.split("::")[0] for t in tests}), tests, timeout))
        out.append(rec)
        print(f"{mod}:{rec.get('line')} {desc}: {rec['outcome']}", flush=True)
    return base, out


def check_3_2(timeout=3600):
    """The table of 3.2.2 (site indices of v3.2.0), against tests/test_e6_pins.py."""
    base = baseline([P], timeout)
    out = []
    for mod, idx, want_desc, want_line in SURVIVORS_3_2:
        src = _source(mod)
        sites = mutation_sites(ast.parse(src))
        rec = {"module": mod, "site": idx, "mutation": want_desc, "line": want_line, "tests": [P]}
        kind, node = sites[idx] if idx < len(sites) else (None, None)
        if node is None or (describe(kind, node), node.lineno) != (want_desc, want_line):
            rec["outcome"] = "site moved"
        else:
            rec.update(run_mutant(mod, idx, [P], None, timeout))
        out.append(rec)
        print(f"{mod}:{want_line} {want_desc}: {rec['outcome']}", flush=True)
    return base, out


def provenance():
    """The commit and the source and test fingerprints of the tree the check ran on (MS-N03)."""
    sys.path.insert(0, ROOT)
    from certify_ed.provenance import source_fingerprint
    return dict(source_fingerprint(ROOT), written=datetime.datetime.now().isoformat(timespec="seconds"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", choices=("head", "3.2"), default="head")
    ap.add_argument("--out", default="e6_pin_check.json")
    a = ap.parse_args(argv)
    base, res = check_3_2() if a.set == "3.2" else check()
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"set": a.set, "provenance": provenance(), "baseline": base, "mutants": res}, fh, indent=1)
        fh.write("\n")
    return 0 if base["returncode"] == 0 and res and all(r["outcome"] == "killed" for r in res) else 1


if __name__ == "__main__":
    sys.exit(main())
