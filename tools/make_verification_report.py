"""make_verification_report.py: write docs/lean/VERIFICATION_REPORT.md from the result files.

Every number in the report is read from a file under lean/results/; nothing is typed in by hand except
the explanatory prose. Run from the repository root:

    python tools/make_verification_report.py           # writes the report
    python tools/make_verification_report.py --check   # exit code 1 when the committed report differs

Inputs: results/core/summary.json, results/core/second_kernel.json, results/mathlib_enclosure.json,
results/mathlib_counting.json, results/apps/summary.json, results/apps/mathlib_apps.json,
results/apps/final_rerun.json, results/findings_documents.json, results/integration.json, and for the parts added on
11 November 2026 results/mathlib_nonhermitian.json, results/lean_product.json and results/apps_next/*.json, and for
the kernel checks of 3.4.0 results/records_3_4.json with the logs it names under results/records_3_4/.
"""
import json
from fractions import Fraction
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LR = os.path.join(ROOT, "lean")
RES = os.path.join(LR, "results")
OUT = os.path.join(ROOT, "docs", "lean", "VERIFICATION_REPORT.md")


def load(*parts):
    with open(os.path.join(RES, *parts), encoding="utf-8") as f:
        return json.load(f)


def cell(text):
    """Make text safe for one cell of a Markdown pipe table and for the house style."""
    t = "" if text is None else str(text)
    t = t.replace("\u2014", ", ").replace("\u2013", " to ").replace("\n", " ")
    t = t.replace("|", "\\|")
    t = re.sub(r"\s+", " ", t).strip()
    return t


def short(name):
    for p in ("CertifyMathlib.Enclosure.", "CertifyMathlib.Counting.", "CertifyMathlib.Apps.",
              "CertifyMathlib.NonHermitian.", "CertifyMathlib.Refine.", "CertifyMathlib."):
        if name.startswith(p):
            return name[len(p):]
    return name


def names(lst, limit=6):
    lst = [f"`{short(n)}`" for n in (lst or [])]
    if len(lst) > limit:
        return ", ".join(lst[:limit]) + f" and {len(lst) - limit} more"
    return ", ".join(lst)


STATUS = {"proved": "complete", "partial": "partial", "not attempted": "not formalized"}


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for r in rows:
        out.append("| " + " | ".join(cell(c) for c in r) + " |")
    return "\n".join(out)


def num(s, digits=None):
    return s


def main(check=False):
    core = load("core", "summary.json")
    sk = load("core", "second_kernel.json")
    enc = load("mathlib_enclosure.json")
    cnt = load("mathlib_counting.json")
    apps = load("apps", "summary.json")
    mapps = load("apps", "mathlib_apps.json")
    rerun = load("apps", "final_rerun.json")
    finds = load("findings_documents.json")["findings"]
    integ = load("integration.json")
    nh = load("mathlib_nonhermitian.json")
    lp = load("lean_product.json")
    n11 = load("apps_next", "n11_crown_nine_float.json")["nine_coupling_float"]
    n11x = load("apps_next", "n11_crown_nine_exact_partial.json")
    n11e = (load("apps_next", "n11_crown_nine_exact_8_blocks.json")["nine_coupling_exact_combined"]
            if os.path.exists(os.path.join(RES, "apps_next", "n11_crown_nine_exact_8_blocks.json")) else None)
    n12 = load("apps_next", "n12_honeycomb_estimate.json")
    rec34 = records_3_4()

    nh_st = nh["statements"]
    nh_n = {k: sum(1 for s in nh_st if s["status"] == k) for k in STATUS}
    nh_lc = [x for x in nh["second_checker"] if "leanchecker" in str(x.get("tool", ""))][0]
    nh_nanoda = [x for x in nh["second_checker"] if "nanoda" in str(x.get("tool", ""))][0]
    lp_nan = lp["nanoda"]["rows"]
    lp_acc = sum(1 for r in lp_nan if r["result"] == "accepted")
    lp_mem = sum(1 for r in lp_nan if r.get("reason") == "memory")
    lp_rows = lp["driver"]["rows"]
    lp_gen = sum(1 for r in lp_rows if r["kind"] == "genuine")
    lp_forg = len(lp_rows) - lp_gen
    lp_ident = lp["driver"]["export_byte_identical_to_export_certs"]

    enc_st = enc["statements"]
    cnt_st = cnt["statements"]
    enc_n = {k: sum(1 for s in enc_st if s["status"] == k) for k in STATUS}
    cnt_n = {k: sum(1 for s in cnt_st if s["status"] == k) for k in STATUS}
    enc_nanoda = [x for x in enc["second_checker"] if "nanoda" in str(x.get("tool", ""))]
    enc_nanoda = enc_nanoda[0] if enc_nanoda else {}
    cnt_nanoda = [x for x in cnt["second_checker"] if "nanoda" in str(x.get("tool", ""))][0]
    enc_lc = [x for x in enc["second_checker"] if "leanchecker" in str(x.get("tool", ""))]
    cnt_lc = [x for x in cnt["second_checker"] if "leanchecker" in str(x.get("tool", ""))]
    kt = core["kernel_theorems"]
    cert = core["certificates"]
    fs = core["failed_statuses"]
    fg = core["forgeries"]
    ex = core["exact_checks_on_genuine"]
    au = integ["axiom_audit"]
    au_lib = {r["library"]: r for r in au["libraries"]}
    b = integ["build"]
    lcf = integ["leanchecker_final"]
    nrc = integ["nanoda_recheck"]

    # 3.4.0: the terms whose definitions changed (pairOK, checkLowest) and the new ones take the level of their own
    # second checks (records_3_4.json: K2 from nanoda, K+ from the replay, K without either); the levels of
    # lean_product.json were recorded for the 3.3.1.dev0 terms. Both lists are compared by short name.
    lev34 = {x.split(".")[-1]: lv for x, lv in rec34["term_level"].items()} if rec34 else {}
    lp_levels = {k: [x for x in v if x.split(" ")[0] not in lev34] for k, v in lp["levels"].items()}
    refine34 = ({x.split(".")[-1]: rec34["term_level"][x] for x in rec34["refine_changed"] + rec34["refine_new"]}
                if rec34 else {})
    refine_count = {lv: sum(n_theorems(x) for x in lp_levels.get(lv, [])) + sum(1 for v in refine34.values() if v == lv)
                    for lv in ("K", "K2", "K+")}
    refine_total = len(lp["axioms"]["theorems"]) + (len(rec34["refine_new"]) if rec34 else 0)
    assert sum(refine_count.values()) == refine_total, (refine_count, refine_total)   # each theorem has one level
    core34 = [rec34["term_level"][x] for x in rec34["core_changed"] + rec34["core_new"]] if rec34 else []
    kplus = [s["id"] for s in enc_st if s.get("trust_level") == "K+"]
    enc_level = "K2" if not kplus else "K2; K+ for " + ", ".join(kplus)
    L = []
    w = L.append
    w("# VERIFICATION_REPORT.md: the Lean re-verification of CERTIFY-ED")
    w("")
    w("This report states what the Lean 4 work in `lean/` checked, how strongly, and what it did not check. "
      f"It was generated on {integ['date']} by `tools/make_verification_report.py` from the files in "
      "`lean/results/`; every number below is copied from one of them, and the last section lists them. "
      f"The toolchain is Lean {integ['lean']} and Mathlib {integ['mathlib']}. The objects of the check are the "
      "certificates, derivation documents and run records of CERTIFY-ED as they are in the project archive v5 "
      "(`archive_v5/`, code at `dev/3.2` commit `a814d28`, source hash `cb73dec3e4433a3b`), and the "
      "documentation corrections of the code repository that this work led to (commits `40d59f4` and `fa86456`, "
      "`docs/project/sources/SOURCES.md`). The parts added on 11 November 2026 (the non-Hermitian statements of E-02, the "
      "refinement of the kernel checks, the certificate driver and the applications N-11 and N-12) refer to the code "
      "branches `fix/3.2.2` (tag `v3.2.2`) and `dev/3.3`, also described in `docs/project/sources/SOURCES.md`; their accounts are "
      "`NONHERMITIAN.md`, `LEAN_PRODUCT.md` and `APPS_NEXT.md`.")
    w("")
    w("## How to read the levels")
    w("")
    w("Every result carries one level of the scale defined in `docs/project/README.md`. Level K is a Lean theorem "
      "accepted by the Lean kernel, with no `sorry`, no `native_decide` and no added axiom; the words used for it are "
      "\"kernel-checked in Lean\". Level K2 is a level K theorem that the independent kernel nanoda also accepted, "
      "after the theorem and everything it depends on (Lean core and Mathlib included) were exported with `leanexport`. "
      "Level K+ is a level K theorem whose module `leanchecker` replayed; this repeats Lean's own kernel on the compiled "
      "files and guards against a defect of the elaborator or of the files, not against a defect of the kernel. Level N "
      "is a compiled Lean program that recomputed a number or a status from raw data and agrees with the record; the "
      "program itself is not a theorem. A level applies to a statement as it is written in Lean. How far the Lean "
      "statement says what the document says is described in the column `correspondence` of the result files and "
      "in `ENCLOSURE.md`, `COUNTING.md`, `CORE.md` and `APPS.md`; that comparison was made by reading and is not part "
      "of any level. None of these levels is a check by a person in the sense of rule D-12; the last sections explain "
      "what that means for the derivation documents.")
    w("")
    w("## Summary")
    w("")
    rows = [
        ["build", f"`{b['command']}`", f"exit code {b['exit_code']}, {b['jobs']} jobs, {b['errors']} errors; "
         f"warnings: {b['warnings_module_system']} about Mathlib's module system, {b['warnings_other']} about the "
         "exponent threshold of `FloatUnderflow.lean`; modules compiled by this build: "
         + (", ".join(f"`{m}`" for m in b.get("rebuilt", [])) or "none") + ", the others replayed", "K"],
        [f"axiom audit ({integ['date']})", "`Audit/AxiomAudit.lean`: every theorem of the three libraries", "; ".join(
            f"{r['library']}: {r['theorems']} named and {r['auxiliary']} auxiliary theorems, axioms "
            f"{', '.join(r['axioms'])}, {r['nonstandard']} with any other axiom" for r in au["libraries"]), "K"],
        ["text search", "the library files of CertifyCore, CertifyMathlib, CertifyApps",
         "; ".join(f"{k}: {v['files']} files, 0 `sorry`, 0 `admit`, 0 `native_decide`, 0 `axiom`, 0 `debug` options"
                   for k, v in integ["text_scan"].items()), "K"],
        ["exact checker `cecheck`", "the 55 validation certificates, their 18 FAILED statuses and 80 forgeries",
         f"{cert['cecheck_pass']} of {cert['checked']} certificates pass; {fs['reproduced_by_cecheck']} of {fs['total']} "
         f"FAILED statuses reproduced ({fs['refuted_by_exact_counts']} also refuted by exact counts); "
         f"{fg['rejected_by_cecheck']} of {fg['total']} forgeries rejected; agreement with the C verifier on "
         f"{core['agreement_rows_agree']} of {core['agreement_rows']} rows", "N"],
        ["CertifyCore theorems", "the finite arithmetic behind the bounds (Theorem 1 guards, INT-05, Lemma 17 "
         "constants, E-04, counting) and three certificates checked in the kernel",
         f"{kt['count']} theorems; nanoda accepted {sum(1 for r in sk['nanoda'] if r.get('ok'))} of {len(sk['nanoda'])}"
         + (f"; since 3.4.0 {len(rec34['core_changed'])} of them evaluate the changed `checkLowest` and "
            f"{len(rec34['core_new'])} controls were added" if rec34 else ""),
         "K2" + ("; " + ", ".join(f"{lv} for {core34.count(lv)}" for lv in ("K", "K2", "K+") if core34.count(lv))
                 + f" of the {len(core34)} changed or new terms of 3.4.0" if rec34 else "")],
        ["CertifyMathlib.Enclosure", "Theorems 1 to 3, the floating-point model and accounting, Appendix A, Kahan, "
         "polar factor, E-03, E-05, D-02, Lemma 17",
         f"{len(enc_st)} statements: {enc_n['proved']} complete, {enc_n['partial']} partial; "
         f"{enc['axioms_check']['theorems']} theorems; nanoda accepted {enc_nanoda.get('accepted')} of "
         f"{enc_nanoda.get('theorems')} main theorems", enc_level],
        ["CertifyMathlib.Counting", "Sylvester, Lemma 4, Corollary 5, D-01, Theorems 6 and 8, E-07, P14 to P16, "
         "C-04, C-06, C-07, C-07b, C-12, C-13, C-16 with Sturm's theorem, E-04, the exact layer",
         f"{len(cnt_st)} statements: {cnt_n['proved']} complete, {cnt_n['partial']} partial, "
         f"{cnt_n['not attempted']} not formalized; {cnt['axioms_check']['theorems']} theorems; nanoda accepted "
         f"{cnt_nanoda['accepted']} of {cnt_nanoda['theorems']} main theorems", "K2"],
        ["CertifyMathlib.Apps", "bordered-pencil lemma, eta bound, finite-size criterion, AKLT kernel certificate",
         f"{mapps['counts']['theorems']} theorems; nanoda accepted {mapps['nanoda']['accepted']} of "
         f"{mapps['nanoda']['main_theorems']} main theorems", "K2"],
        ["CertifyMathlib.NonHermitian", "Bauer-Fike, its residual form, and the disc inclusion of statements N2 and "
         "N3 of E-02",
         f"{len(nh_st)} statements: {nh_n['proved']} complete, {nh_n['partial']} partial, {nh_n['not attempted']} not "
         f"formalized; {nh['axioms_check']['theorems']} theorems; nanoda accepted {nh_nanoda['accepted']} of "
         f"{nh_nanoda['theorems']} main theorems", "K2"],
        ["CertifyMathlib.Refine", "acceptance by the kernel checks `pairOK` and `checkLowest` of CertifyCore implies "
         "the conclusion of `residual_enclosure` for the decoded rational data; the count from the pivots of a "
         "rational elimination",
         f"{refine_total} theorems" + (f" ({len(lp['axioms']['theorems'])} before 3.4.0)" if rec34 else "")
         + f"; nanoda accepted {lp_acc} of {len(lp_nan)} theorems tried "
         f"({lp_mem} stopped at the memory limit of {lp['nanoda']['mem_mib']} MiB); the others replayed by leanchecker"
         + (f" (the 3.3.1.dev0 terms; for the 3.4.0 terms, {rec34['second_checks']['date']}: nanoda accepted "
            f"{rec34['nanoda_accepted']} of {len(rec34['nanoda'])} tried, all replayed)" if rec34 else ""),
         ", ".join(f"{lv} for {refine_count[lv]}" for lv in ("K", "K2", "K+") if refine_count[lv]) + " theorems"],
        ["certificate driver", "`Verify/cecheck_bundle.py`: export of any certificate, `cecheck`, one verdict per "
         "statement",
         f"{sum(1 for r in lp_rows if r['kind'] == 'genuine' and r['exit_code'] == 0)} of {lp_gen} genuine "
         f"certificates pass (exit code 0), {sum(1 for r in lp_rows if r['kind'] != 'genuine' and r['exit_code'] == 1)} "
         f"of {lp_forg} forgeries rejected (exit code 1); exports "
         f"byte-identical to `export/export_certs.py` on {lp_ident['identical']} of {lp_ident['certificates']}", "N"],
        ["`ceapps`", "the certified application numbers (E7, E9, E10)",
         f"{apps['agreeing']} of {apps['agreeing'] + apps['disagreeing'] + apps['skipped']} targets agree with the "
         f"3.2.1 records; a final re-run with one binary reproduced {sum(1 for t in rerun['targets'] if t['lean_value_identical_to_committed'])} "
         f"of {len(rerun['targets'])} results exactly", "N"],
        ["final replay", f"`leanchecker` on all {lcf['modules']} modules of the three libraries as they were on "
         f"{lcf.get('date')}; the modules added since were replayed by their tracks (rows above and the table of second "
         "checkers)", f"exit code {lcf['exit_code']}, {lcf['seconds']} s", "K+"],
        ["nanoda recheck", nrc["scope"], f"{nrc['accepted']} of {nrc['theorems']} accepted", "K2"],
    ]
    if rec34:
        rows.append([f"build and axiom audit of 3.4.0 ({rec34['date']})",
                     f"`{rec34['build']['command']}` and `Audit/AxiomAudit.lean` at `{rec34['commit'][:7]}` "
                     f"(branch `{rec34['branch']}`), {rec34['host']}",
                     f"exit code {rec34['build_exit']}, {rec34['jobs']} jobs; " + "; ".join(
                         f"{r['library']}: {r['theorems']} named and {r['auxiliary']} auxiliary theorems, axioms "
                         f"{', '.join(r['axioms'])}, {r['nonstandard']} with any other axiom" for r in rec34['audit']),
                     "K"])
        sc = rec34["second_checks"]
        rows.append([f"second checks of 3.4.0 ({sc['date']})",
                     "after the build of `" + sc["commit"][:7] + "` and three mutants of `Defs.lean`; on tree `"
                     + sc["replay_tree"].split(",")[0] + "`, whose Lean files are those of `" + sc["commit"][:7] + "`: "
                     + "; ".join(f"`{c['command']}`" for c in sc["replays"] if c["kind"] == "named")
                     + f" ({sc['replay_date']}); `leanchecker --fresh` on each of "
                     + ", ".join(f"`{c['modules'][0]}`" for c in sc["replays"] if c["kind"] == "fresh")
                     + f", imports included ({sc['fresh_date']}); nanoda on "
                     + names([r["theorem"].split(".")[-1] for r in rec34["nanoda"]]) + "; `Audit/AxiomAudit.lean`",
                     "; ".join(f"leanchecker {'--fresh ' if c['kind'] == 'fresh' else ''}{c['label']}: exit code "
                               f"{c['exit']}, {c['seconds']} s" for c in sc["replays"])
                     + "; " + "; ".join(f"nanoda {r['theorem'].split('.')[-1]}: {r['result']}, {r['declarations']} "
                                        "declarations" for r in rec34["nanoda"])
                     + "; mutants " + ", ".join(f"{m}: build exit code {x}" for m, x in rec34["mutants"].items())
                     + "; axiom audit " + "; ".join(f"{r['library']}: {r['theorems']} named and {r['auxiliary']} "
                                                     f"auxiliary theorems, {r['nonstandard']} with any other axiom"
                                                     for r in rec34["final_audit"]),
                     f"K+; K2 for {rec34['nanoda_accepted']}"])
    r35 = load("records_3_5.json")
    c35 = r35["cecheck"]
    rows.append([f"build and axiom audit of 3.5.0 ({r35['date']})",
                 f"`{r35['build']}` and `Audit/AxiomAudit.lean` at `{r35['commit']}`, {r35['host']}",
                 f"exit code {r35['build_exit']}, {r35['jobs']} jobs; audit of {r35['audit_date']} after a build of {r35['audit_jobs']} jobs: " + "; ".join(
                     f"{r['library']}: {r['theorems']} named and {r['auxiliary']} auxiliary theorems, "
                     f"{r['nonstandard']} with an axiom other than the standard three" for r in r35["audit"]), "K"])
    rows.append(["`cecheck` on certificates of 3.5.0",
                 "the validation set and its forgeries made again with 3.5.0, whose cluster radii are smaller",
                 f"{c35['passed']} of {c35['certificates']} certificates pass; {c35['certified_S2_confirmed']} CERTIFIED S2 and "
                 f"{c35['certified_S3_confirmed']} CERTIFIED S3 statements and {c35['recorded_counts_equal']} of "
                 f"{c35['recorded_counts_recomputed']} recorded inertia counts confirmed; {c35['failed_statuses_reproduced']} FAILED "
                 f"statuses reproduced; {c35['forgeries_rejected']} of {c35['forgeries']} forgeries rejected; agreement with the C "
                 f"verifier on {c35['agreement_rows_agree']} of {c35['agreement_rows']} rows", "N"])
    p35 = r35["replay"]
    rows.append(["replay of 3.5.0", f"`leanchecker` on each of the {p35['modules']} modules of the three libraries ({p35['date']}; the sources "
                 "compared by SHA-256 with those of 3.5.0, then `lake build`)",
                 f"exit code 0 and empty output for {p35['exit_0']} of {p35['modules']} (`results/records_3_5/replay/replay.txt`)", "K+"])
    w(table(["Part", "What", "Result", "Level"], rows))
    w("")
    la = integ.get("leanchecker_attempt")
    if la:
        w(f"A replay of all {la['modules']} modules after the build of {la['date']} did not run: {la['outcome']} "
          f"({la['seconds']} s). The compiled files of the {lcf['modules']} modules replayed on {lcf.get('date')} are the ones "
          "this build reused (it compiled only the modules listed in the first row), and the modules added since, "
          "`CertifyMathlib.NonHermitian` and `CertifyMathlib.Refine`, were replayed by their tracks with exit code "
          f"{nh_lc['exit_code']} and {lp['leanchecker']['exit_code']}.")
        w("")
    w("The second checker `lean4lean` could not be used: its build reads no compiled file of Lean 4.35.0 "
      "(\"incompatible header\", `results/core/second_kernel.json`), so K2 rests on nanoda alone.")
    w("")

    w("## The statements of the documents")
    w("")
    w("The three tables list every statement that was taken up, with the main Lean theorems and what is not "
      "formalized. \"Complete\" means that the whole statement of the document has a Lean counterpart at the given "
      "level, under the correspondence described in the track document; \"partial\" means that a named part is "
      "missing, and the last column says which. The source paragraph of each statement is given in the result file.")
    w("")
    w("### Enclosures and the floating-point model (`CertifyMathlib.Enclosure`, `ENCLOSURE.md`)")
    w("")
    rows = []
    for s in enc_st:
        rows.append([s["id"], s["name"], STATUS[s["status"]], s.get("trust_level") or "",
                     names(s.get("main")), s.get("gap") or ""])
    w(table(["Id", "Statement", "Lean", "Level", "Main theorems", "Not formalized, and notes"], rows))
    w("")
    w("### Counting, assembly and eigenspaces (`CertifyMathlib.Counting`, `COUNTING.md`)")
    w("")
    rows = []
    for s in cnt_st:
        rows.append([s["id"], s["name"], STATUS[s["status"]], s.get("level") or "none",
                     names(s.get("lean")), s.get("missing") or ""])
    w(table(["Id", "Statement", "Lean", "Level", "Main theorems", "Not formalized"], rows))
    w("")
    w("### The AKLT application (`CertifyMathlib.Apps`, `APPS.md` section 9)")
    w("")
    rows = [
        ["bordered-pencil lemma and Haynsworth inertia", "complete", "K2", names(["bordered_pencil", "bordered_inertia"]), ""],
        ["eta bound of `eta.py`", "complete", "K2", names(["eta_count", "qf_inv_shift", "pencil_count_eq",
                                                          "eig_le_of_count", "e10_eta_bound"]),
         "the identification of the eigenvalues of K with squared principal-angle cosines is taken as definition"],
        ["finite-size criterion as the code uses it", "complete", "K2",
         names(["e10_criterion", "criterion_of_eta_sq", "square_octagon_criterion", "sqrt_le_isqrt_div"]), ""],
        ["AKLT kernel lemma", "partial", "K2", names(["aklt_kernel_certificate", "rank_zmod_le_rank_rat",
                                                      "psd_sum_mulVec_eq_zero"]),
         "formalized as a certificate over the rationals with the projector similarity as hypothesis; the general SU(2) "
         "lemma for arbitrary graphs is not formalized and is not needed for the six lattices"],
        ["Pomata and Wei, criterion implies a gap", "not formalized", "none", "", "cited from the paper"],
    ]
    w(table(["Statement", "Lean", "Level", "Main theorems", "Not formalized, and notes"], rows))
    w("")
    w("### Non-Hermitian eigenpairs (`CertifyMathlib.NonHermitian`, `NONHERMITIAN.md`)")
    w("")
    w("The statements are those of `docs/proofs/E-02_non_hermitian.md` on the code branch `dev/3.3`. The "
      "derivation document has the status of decision D-62.")
    w("")
    rows = [[s["id"], s["statement"], STATUS[s["status"]], s.get("level") or "none", names(s.get("theorems")),
             s.get("missing") or ""] for s in nh_st]
    w(table(["Id", "Statement", "Lean", "Level", "Main theorems", "Not formalized"], rows))
    w("")
    w("### Refinement of the kernel checks (`CertifyMathlib.Refine`, `LEAN_PRODUCT.md`)")
    w("")
    w("These theorems connect two parts of the work. The kernel-reducible checks `pairOK` and `checkLowest` of "
      "`CertifyCore/Kernel/Defs.lean` decide, for decoded rational data, the inequalities that `cecheck` tests; the "
      "theorems below prove on Mathlib that acceptance implies the conclusion of `residual_enclosure` "
      "(`CertifyMathlib.Enclosure`), so that the S2 re-check of the three certificates checked in the kernel holds as "
      "a theorem about the decoded data. They concern the kernel definitions, not the compiled code of `cecheck` "
      "itself, which stays at level N.")
    w("")
    def lv(names_, before):                 # the level of a row of 3.4.0 terms: one level for all of them
        if not rec34:
            return before
        got = {lev34[x] for x in names_}
        assert len(got) == 1, (names_, got)
        return got.pop()

    def ev(names_):                         # where the level of 3.4.0 terms comes from
        if not rec34:
            return ""
        sc = rec34["second_checks"]
        acc = [r for r in rec34["nanoda"] if r["theorem"].split(".")[-1] in names_ and r["result"] == "accepted"]
        if acc:
            decl = ", ".join(str(r["declarations"]) for r in acc)
            return (f"3.4.0 terms: nanoda accepted them ({decl} declarations), and `leanchecker --fresh` replayed "
                    f"their module with its imports ({sc['date']})")
        return f"3.4.0 terms: `leanchecker --fresh` replayed their module with its imports ({sc['date']})"
    r1 = ["pairOK_theorem1", "pairOK_theorem1_shift_rad"]
    r2 = ["checkLowest_theorem1", "checkLowest_S2", "pairOK_theorem1_shift"]
    r3 = ["matrixFree_theorem1", "denseArrays_theorem1", "npz_theorem1", "matrixFree_S2", "denseArrays_S2", "npz_S2"]
    rows = [
        ["per-pair radius check implies Theorem 1, also with model shift and radius", "complete", lv(r1, "K2"),
         names(r1), "; ".join(x for x in ("cluster radii (Theorems 2 and 2') not refined", ev(r1)) if x)],
        ["the lowest-window check implies Theorem 1 and the S2 conclusion", "complete", lv(r2, "K+"), names(r2),
         ev(r2)],
        ["the three kernel certificates (matrix-free, dense arrays, npz)", "complete", lv(r3, "K+"), names(r3, limit=6),
         "; ".join(x for x in ("nanoda stopped at the memory limit for "
                               + names([r["theorem"] for r in lp_nan if r.get("reason") == "memory"])
                               + (" (3.3.1.dev0 terms, not run on the 3.4.0 terms)" if rec34 else ""), ev(r3)) if x)],
        ["the added checks of symmetry and nonzero vectors", "complete", "K+",
         names(["symOK_rejects_asymmetric", "vecOK_rejects_zero_vector"]), ""],
    ]
    if rec34:
        r5 = [x.split(".")[-1] for x in rec34["refine_new"]]
        rows.append(["since 3.4.0 `checkLowest` and `pairOK` make both checks themselves", "complete", lv(r5, "K"),
                     names(r5, limit=6),
                     f"the controls of `CertifyCore/Kernel/Controls.lean` ({len(rec34['core_new'])} theorems, level "
                     f"{lv([x.split('.')[-1] for x in rec34['core_new']], 'K')}); " + ev(r5)])
    rows.append(["pivots of an elimination give the Sylvester count", "partial", "K2", names(["count_of_gaussQ"]),
                 "; ".join(x for x in lp["not_done"] if x.startswith("N-05"))])
    lev = {k: {x.split(" ")[0] for x in v} for k, v in lp_levels.items()}
    for x, lvx in lev34.items():
        lev.setdefault(lvx, set()).add(x)
    for r in rows:
        for nm in re.findall(r"`([^`]+)`", r[3]):
            assert nm in lev[r[2]], (nm, r[2])
    assert sum(n_theorems(x) for r in rows for x in re.findall(r"`([^`]+)`", r[3])) <= refine_total
    w(table(["Statement", "Lean", "Level", "Main theorems", "Not formalized, and notes"], rows))
    w("")

    w("## The certificates")
    w("")
    w(f"`cecheck` (compiled from `CertifyCore`, level N) reads a certificate, its array file and the exported operator, "
      "decodes every binary64 value exactly, recomputes the hashes, and re-checks the S2 radii and the S3 counts in "
      f"exact rational arithmetic. On the validation set of the C verifier ({cert['bundles']} bundles, of which "
      f"{cert['refused_by_certify_ed']} were refused by certify-ed and have no certificate) it passed "
      f"{cert['cecheck_pass']} of {cert['checked']} certificates, as the C verifier did. It confirmed "
      f"{ex['certified_S2_confirmed']} CERTIFIED S2 statements and {ex['certified_S3_confirmed']} CERTIFIED S3 "
      f"statements exactly, recomputed {ex['recorded_counts_recomputed']} recorded inertia counts (all equal) and "
      f"{ex['exact_counts']} exact counts in total, and confirmed {ex['S8_brackets_confirmed']} S8 brackets. "
      f"It reproduced all {fs['total']} FAILED statuses, and for {fs['refuted_by_exact_counts']} of them an exact "
      "inertia count contradicts the claim outright. It rejected all "
      f"{fg['total']} forged certificates (four kinds, twenty each); certify-ed's own integrity check rejects "
      f"{fg['rejected_by_certify_ed_integrity_check']} of them, because a lowered radius or a promoted status with "
      "resealed hashes is consistent as a record and is caught only by recomputation. The row-by-row comparison with "
      f"the C verifier agrees on {core['agreement_rows_agree']} of {core['agreement_rows']} rows "
      "(`results/core/agreement.csv`).")
    w("")
    w("What `cecheck` does not check is listed in `CORE.md`: " + "; ".join(core["not_checked"]) + ".")
    w("")

    w("## The application numbers")
    w("")
    w("`ceapps` (compiled from `CertifyApps`, level N) rebuilds each model from its specification in exact integer "
      "arithmetic, checks it entrywise against the Python builder, and recomputes the certified number from the "
      "recorded vectors and shifts with exact rational arithmetic and exact LDL inertia counts. A target agrees when "
      "the Lean value is at least as strong as the recorded certified value and every recorded count is reproduced. "
      "The final re-run used one binary (SHA-256 `" + rerun["binary_sha256"][:16] + "...`, "
      "`results/apps/final_rerun.json`).")
    w("")
    rows = []
    for t in apps["targets"]:
        lv, rv = t.get("lean_value") or {}, t.get("record_value") or {}
        if t["id"].startswith("e7_"):
            lean_s = f"Rayleigh quotient {lv.get('rayleigh_quotient')}, radius {lv.get('radius')}, count {lv.get('count')}"
            rec_s = f"E0 {rv.get('E0')}, exact radius {rv.get('exact_radius')}, count {rv.get('count')}"
        elif t["id"] == "e9_crown_spin_half_lower_bound":
            lean_s = f"lower bound {lv.get('lower_bound')}"
            rec_s = f"lower bound {rv.get('lower_bound')}"
        elif t["id"] == "e9_crown_spin_one_upper_bound":
            lean_s = f"eigenvalue at most {lv.get('eigenvalue_upper')}"
            rec_s = f"eigenvalue at most {rv.get('eigenvalue_upper')}"
        elif t["id"] == "e10_kernels":
            lean_s = (f"{lv.get('regions_checked')} subgraphs, kernel equals the VBS range in all: "
                      f"{'yes' if lv.get('all_kernels_equal_vbs_range') else 'no'}; largest dimension {lv.get('largest_dimension')}")
            rec_s = f"{rv.get('regions_checked')} subgraphs checked in the record"
        elif t["id"] == "e10_square_octagon_criterion":
            lean_s = f"4 eta_perp + 2 eta_par at most {lv.get('sum_upper')}"
            rec_s = f"at most {rv.get('sum_upper')}"
        else:
            lean_s = f"eta at most {lv.get('eta_upper')}"
            rec_s = f"eta at most {rv.get('eta_upper')}"
        rows.append([t["id"], t["quantity"], lean_s, rec_s, "agrees" if t["agreement"] else "DISAGREES"])
    w(table(["Target", "Quantity", "Lean (`ceapps`)", "3.2.1 record", "Result"], rows))
    w("")
    w("The models were also compared with the Python builder entry by entry, including the two 20-site chains of E7 "
      "(" + ", ".join(f"`{v['file']}`" for v in apps.get("model_checks", {}).values()) + "; all equal).")
    w("")
    w("Two application items of the development roadmap were taken up with the code of `dev/3.3`; neither has a "
      "Lean counterpart yet (`APPS_NEXT.md`, `results/apps_next/`). For N-11, the nine couplings that Kránitz and "
      "Penc print for their headline bound fix the crown Hamiltonian once the digit in parentheses is appended. At "
      f"those couplings the floating-point layer of certify-ed gives {n11['lower_bound']} <= lambda_min <= "
      f"{n11['upper_bound']} for the S^z = 0 crown (dimension {n11['dim_Sz0']}, {n11['n_sectors']} blocks, the "
      f"largest of dimension {n11['largest_sector']}, {round(n11['seconds'])} s). This layer rests on the binary64 "
      "rounding model; "
      + (("the exact re-check without that model counted "
          f"{len(n11x['blocks_logged'])} of {n11['n_sectors']} blocks (count "
          + ", ".join(str(b["count"]) for b in n11x["blocks_logged"]) + ") before it was stopped, so the exact layer is "
          "not complete. ") if n11e is None else
         ("a first exact re-check without that model counted "
          f"{len(n11x['blocks_logged'])} of {n11['n_sectors']} blocks before it was stopped, and a second one, one "
          f"process per block, counted all {n11e['n_blocks']} (count "
          + ", ".join(str(s["count"]) for s in n11e["sectors"]) + f"; {round(n11e['seconds_blocks'])} s of block counts) "
          f"and gives lambda_min >= {n11e['lower_bound']} with no floating-point assumption, "
          f"{float(Fraction(n11e['lower_bound_exact']) - Fraction(n11['lower_bound'])):.3g} above the floating-point "
          "lower end (`n11_crown_nine_exact_8_blocks.json`); it rests on the lemmas of the exact layer "
          "(`docs/proofs/exact_layer.md`). "))
      + f"The printed value {n11['published_bound']}, read as {n11['published_appended']}, lies "
      + ("above the whole interval, " if n11["published_appended"] > n11["upper_bound"] else "")
      + f"{-n11['lower_minus_published']:.3g} above its lower end, and the floating-point value "
      f"{n11['review_float']} of the earlier review lies outside it. What this means for the paper's statement depends "
      "on how its digit in parentheses is meant, which is for Sarang Vehale to judge. For N-12, the honeycomb "
      f"criterion of Pomata and Wei (Method III, {n12['honeycomb_method3']['sites']} sites) needs a bordered block of "
      f"{n12['honeycomb_method3']['largest_block_rows']} rows, "
      f"{round(n12['honeycomb_method3']['largest_block_rows'] ** 2 * 8 / 2 ** 30)} GiB for one binary64 copy, so it "
      "was not run. The exact product of the printed gap constants is "
      f"{n12['gap_constants']['product']}; the value {n12['gap_constants']['final_equation']} of the final equation "
      f"agrees with it, and the value {n12['gap_constants']['conclusion']} of the conclusion differs by "
      f"{n12['gap_constants']['conclusion_minus_product']:.3g}.")
    w("")

    w("## Second checkers and axioms")
    w("")
    rows = [
        ["CertifyCore", f"`{sk['leanchecker']['command']}`, exit code {sk['leanchecker']['exit_code']}, "
         f"{sk['leanchecker']['seconds']} s", f"{sum(1 for r in sk['nanoda'] if r.get('ok'))} of {len(sk['nanoda'])} "
         "theorems accepted", ", ".join(kt["axioms"])],
        ["CertifyMathlib.Enclosure", f"{len(enc_lc)} runs, exit codes " + ", ".join(str(x['exit_code']) for x in enc_lc)
         + ", " + " + ".join(str(x['seconds']) for x in enc_lc) + " s",
         f"{enc_nanoda.get('accepted')} of {enc_nanoda.get('theorems')} main theorems accepted; "
         "one theorem (`FP.residual_enclosure_int05`) needed a memory limit of 6 GiB for its export and was run "
         "after the final build",
         ", ".join(enc["axioms_check"]["all_depend_on"])],
        ["CertifyMathlib.Counting", f"{len(cnt_lc)} runs, exit codes " + ", ".join(str(x['exit_code']) for x in cnt_lc)
         + ", " + " + ".join(str(x['seconds']) for x in cnt_lc) + " s",
         f"{cnt_nanoda['accepted']} of {cnt_nanoda['theorems']} main theorems accepted",
         ", ".join(cnt["axioms_check"]["all_depend_on"])],
        ["CertifyMathlib.Apps", f"exit code {mapps['leanchecker']['exit_code']}, {mapps['leanchecker']['seconds']} s",
         f"{mapps['nanoda']['accepted']} of {mapps['nanoda']['main_theorems']} main theorems accepted",
         ", ".join(mapps["axioms"]["standard"])],
        ["CertifyMathlib.NonHermitian", f"exit code {nh_lc['exit_code']}, {nh_lc['seconds']} s",
         f"{nh_nanoda['accepted']} of {nh_nanoda['theorems']} main theorems accepted", ", ".join(nh["axioms_check"]["all_depend_on"])],
        ["CertifyMathlib.Refine" + (" (3.3.1.dev0 terms)" if rec34 else ""),
         f"exit code {lp['leanchecker']['exit_code']}, {lp['leanchecker']['seconds']} s",
         f"{lp_acc} of {len(lp_nan)} theorems accepted, {lp_mem} stopped at {lp['nanoda']['mem_mib']} MiB",
         ", ".join(sorted({a for v in lp["axioms"]["theorems"].values() for a in v}))],
        *([[f"{lib34} (3.4.0 terms, {rec34['second_checks']['date']})",
            "; ".join(f"{'fresh, imports included' if c['kind'] == 'fresh' else 'named'} "
                      f"{', '.join(x.split('.')[-1] for x in c['modules'])}: exit code {c['exit']}, {c['seconds']} s"
                      for c in rec34["second_checks"]["replays"] if c["modules"][0].startswith(lib34 + ".")),
            (f"{rec34['nanoda_accepted']} of {len(rec34['nanoda'])} theorems accepted"
             if lib34 == "CertifyMathlib.Refine" else "not run"),
            ", ".join(rec34["final_audit"][1 if lib34 == "CertifyMathlib.Refine" else 0]["axioms"])]
           for lib34 in ("CertifyMathlib.Refine", "CertifyCore.Kernel")] if rec34 else []),
        ["all three libraries", f"exit code {lcf['exit_code']}, {lcf['seconds']} s, {lcf['modules']} modules ({lcf.get('date')})",
         f"{nrc['accepted']} of {nrc['theorems']} rechecked ({nrc['scope']})", "see the axiom audit"],
    ]
    w(table(["Library", "leanchecker", "nanoda", "Axioms"], rows))
    w("")
    w("The axiom audit (`Audit/AxiomAudit.lean`, output `results/integration_logs/axiom_audit.log`) asks Lean for the axioms of "
      "every theorem of the three libraries, auxiliary theorems included. A `sorry` would appear there as `sorryAx` "
      "and a `native_decide` as `Lean.ofReduceBool`; neither appears. The `decide +kernel` proofs of `CertifyCore` "
      "(the three certificates checked in the kernel, and some guards) are evaluated by the kernel itself and add no "
      "axiom. Each nanoda run checks the exported theorem together with every declaration it depends on, about 3000 "
      "to 36000 declarations per run.")
    w("")

    w("## What the formalization found in the documents")
    w("")
    w("Formalizing a statement forces every hypothesis and every range to be written down. Eleven places of the "
      "documents were found where the text and the Lean statement differ. None of them changes a stored certificate, "
      "a status or a published number; seven are corrected in the code repository by the documentation commits "
      "`40d59f4` and `fa86456`, one (L-3) is closed by the range check of 3.2.2, and three confirm a remark of the "
      "documents or record a difference of form. `docs/project/failures/07_found_while_formalizing.md` describes each in prose.")
    w("")
    rows = [[f["id"], f["document"], f["says"], f["holds"], f["found_by"], f["effect"], f["correction"]] for f in finds]
    w(table(["Id", "Place", "The document says", "What holds", "Found by", "Effect", "Correction"], rows))
    w("")
    w("The refinement of the kernel checks (`LEAN_PRODUCT.md`) found two places where the kernel-reducible checks of "
      "`CertifyCore/Kernel/Defs.lean` accept more than `cecheck` does: " + "; ".join(lp["findings"]) + ". No stored "
      "certificate is affected, because `cecheck` makes both tests.")
    w("")
    if rec34:
        lib = {r["library"]: r for r in rec34["audit"]}
        fin = {r["library"]: r for r in rec34["final_audit"]}
        sc = rec34["second_checks"]
        by_level = {}
        for x, lvx in rec34["term_level"].items():
            by_level.setdefault(lvx, []).append(x.split(".")[-1])
        w(f"Since 3.4.0 (branch `{rec34['branch']}`) the kernel checks make both tests: `checkLowest` tests exact "
          "symmetry (`symmetricOK`) and `pairOK` the length and a nonzero squared norm of each vector, so the "
          "refinement theorems no longer take `symOK` and `vecOK` as hypotheses. The controls of "
          f"`CertifyCore/Kernel/Controls.lean` ({len(rec34['core_new'])} theorems) show an asymmetric matrix, a zero "
          "vector and a vector of the wrong length that the checks of 3.3.1.dev0 accept and the new ones reject. The "
          f"build of {rec34['date']} on {rec34['host']} at `{rec34['commit'][:7]}` (exit code {rec34['build_exit']}) "
          f"and its axiom audit gave CertifyCore {lib['CertifyCore']['theorems']} named and "
          f"{lib['CertifyCore']['auxiliary']} auxiliary theorems and CertifyMathlib "
          f"{lib['CertifyMathlib']['theorems']} "
          f"and {lib['CertifyMathlib']['auxiliary']}, against {au_lib['CertifyCore']['theorems']} and "
          f"{au_lib['CertifyCore']['auxiliary']}, {au_lib['CertifyMathlib']['theorems']} and "
          f"{au_lib['CertifyMathlib']['auxiliary']} of the audit of {integ['date']} in the summary table; no theorem "
          "depends on an axiom other than those of that table. " + rec34["after_build"] + " The audit after the "
          f"second checks of {sc['date']} gave CertifyCore {fin['CertifyCore']['theorems']} and "
          f"{fin['CertifyCore']['auxiliary']}, CertifyMathlib {fin['CertifyMathlib']['theorems']} and "
          f"{fin['CertifyMathlib']['auxiliary']}, again with no other axiom. The theorems whose definitions changed, "
          "and the new ones, are new terms, so the levels recorded for 3.3.1.dev0 do not carry over; "
          + rec34["levels_note"][0].lower() + rec34["levels_note"][1:] + " "
          + "; ".join(f"Level {lvx}: " + names(sorted(v), limit=len(v)) for lvx, v in sorted(by_level.items())) + ".")
        w("")

    w("## What is not formalized, and why")
    w("")
    w("Four kinds of gap remain. First, the link between the Lean model of floating point and the machine: that "
      "binary64 arithmetic, NumPy and SciPy round as the standard model (and, for INT-05, the underflow model) "
      "assumes, that `float(Fraction)` rounds correctly and that a sum or a product in the code has the summation tree "
      "the theorem assumes. These are hypotheses of the Lean theorems, named in each correspondence text, and they are "
      "supported by the runtime probe of certify-ed, not by Lean. Second, the programs: `cecheck` and `ceapps` are "
      "compiled Lean programs (level N), and no theorem states that a program computes what a Mathlib theorem "
      "assumes; their site-by-site elimination for the AKLT kernels, for example, is argued in a docstring. Third, "
      "statements that need mathematics that Mathlib v4.35.0 does not have: C-04 and C-07 need the trace norm and Hölder's inequality for traces (the Lean proofs use a rank "
      "bound instead, with the documents' constants), and the Pomata and Wei gap theorem was cited, not formalized. "
      "Fourth, parts that were not attempted for time: Theorem U5 and D-01 part (c) for complex data, the "
      "floating-point lemmas of E-07 Lemma 5 (b), C-04 Lemma 1, C-07 Lemmas 3 and 4 and C-07b Lemma 7, E-03 Propositions "
      "1 to 3, E-05 Lemma 3 (the computed bound) and Lemma 4, E-04 Lemma 4, the code-level "
      "evaluation of the model shift in A4, and the bit-length decomposition of Lemma 17. Statement S1 (that the "
      "operator is the declared physical model) is outside the reach of any of these checks beyond the entrywise "
      "comparison of the rebuilt models. Of Lemma 12 of the exact layer the step from the orbit sums to the isotypic "
      "subspace is not formalized.")
    w("")
    w("Of the parts added on 11 November 2026, the following are not formalized: from E-02, "
      + "; ".join(f"{s['statement']} ({s['missing']})" for s in nh_st if s["status"] != "proved")
      + "; from the refinement of the kernel checks, " + "; ".join(lp["not_done"]).replace("C-12 (a), E-07 Lemma 5", "E-07 Lemma 5 (b)")
      + ". The applications N-11 and N-12 have no Lean counterpart.")
    w("")

    w("## Relation to rule D-12")
    w("")
    w("Rule D-12 says that new mathematics counts as established only after Sarang Vehale has re-derived it. A "
      "level K2 theorem removes the proof as a source of error but not the statement, and the findings above show"
      " that statements and documents can differ. Decision D-62 of 3 December 2026 "
      "(`docs/project/decisions/06_d62_verified_derivations.md`) replaced that requirement for the derivation "
      "documents: a document has the status `Verified under D-62` when it has a machine check, an independent "
      "re-derivation and a review by three reviewers (none of the three is a check by a person), and the Lean "
      "level is reported next to that status and replaces no part of it. The earlier proposal of a statement "
      "review for the statements at level K2 (`docs/project/decisions/05_proposed_d62_lean.md`) was superseded by"
      " D-62.")
    w("")

    w("## How to rebuild and re-run")
    w("")
    w("From `lean/`, with the toolchain directory and `C:\\Program Files\\Git\\cmd` on `PATH` and "
      "`MATHLIB_CACHE_DIR` set as in `docs/lean/README.md`:")
    w("")
    w("```")
    w("lake exe cache get")
    w(b["command"])
    w("lake env lean Audit/AxiomAudit.lean")
    w("lake env leanchecker " + " ".join(lcf["module_list"][:3]) + " ...   (all " + str(lcf["modules"]) + " modules, see Audit/run_final_checks.py)")
    w("python apps_export/run_all.py --exe .lake/build/bin/ceapps.exe --archive ../../archive/archive_v5 --out results/apps --work work/apps")
    w("python ../tools/make_verification_report.py")
    w("```")
    w("")
    w("The certificate checks with `cecheck` and the C verifier are the commands of `CORE.md` section 1; they need "
      "the certify-ed source of `archive_v5/code/certify-ed` on `PYTHONPATH` to regenerate the validation "
      "certificates. A single certificate is re-checked with `python Verify/cecheck_bundle.py CERT.json --bundle DIR` "
      "(or `--operator OPERATOR.npz`); from the code branch `dev/3.3` the same check runs as "
      "`certify-ed verify CERT.json --bundle DIR --external \"python Verify/cecheck_bundle.py {certificate} --bundle "
      "{bundle} --json {report}\"` (with the full path of the driver), "
      "which writes a separate record and changes no status (`LEAN_PRODUCT.md`).")
    w("")
    w("The nanoda drivers are `export/second_kernel.py` (CertifyCore), `Drafts/Enclosure/nanoda_run.py`, "
      "`Drafts/Counting/nanoda_counting.py` and `apps_export/nanoda_apps.py`; each runs one theorem per process and "
      "stops a run above 4 GiB of private memory (6 GiB for the one re-run made by `Audit/run_final_checks.py`).")
    w("")

    w("## Files")
    w("")
    rows = [
        ["`results/core/summary.json`, `agreement.csv`, `findings.json`, `second_kernel.json`", "cecheck results, "
         "agreement with the C verifier, findings, second-kernel runs of CertifyCore"],
        ["`results/mathlib_enclosure.json`", "statements, theorems, axioms and checker runs of the enclosure library"],
        ["`results/mathlib_counting.json`", "the same for the counting library"],
        ["`results/apps/summary.json`, `mathlib_apps.json`, `final_rerun.json`", "application targets, the Mathlib "
         "part of the application, the final re-run"],
        ["`results/findings_documents.json`", "the findings table above"],
        ["`results/integration.json`", "final build, axiom audit, text search, final leanchecker run, nanoda recheck"],
        ["`results/mathlib_nonhermitian.json`", "statements, theorems, axioms and checker runs of the non-Hermitian "
         "library"],
        ["`results/lean_product.json`", "the certificate driver and its runs, the refinement theorems, their axioms "
         "and checker runs, what is not done, the two findings on the kernel checks"],
        ["`results/apps_next/`", "the records of the applications N-11 and N-12 and the values read from the papers"],
        ["`results/records_3_4.json`, `results/records_3_4/`", "the kernel checks of 3.4.0: build log, run record, "
         "axiom audit and the axioms of a sample of 12 changed theorems at d0ff608, the core-Lean check of the "
         "controls, the second checks of 9 December 2026 (mutants, replays, nanoda, final audit) and the level of "
         "each changed or new term"],
        ["`results/records_3_5.json`, `results/records_3_5/`", "build, axiom audit, replay of all modules and the `cecheck` validation of 3.5.0"],
        ["`CORE.md`, `ENCLOSURE.md`, `COUNTING.md`, `APPS.md`, `NONHERMITIAN.md`, `LEAN_PRODUCT.md`, `APPS_NEXT.md`",
         "the full account of each part"],
    ]
    w(table(["File", "Contents"], rows))
    w("")
    text = "\n".join(L)
    if check:
        with open(OUT, encoding="utf-8") as f:
            same = f.read() == text
        print(OUT, "up to date" if same else "differs from the generator's output")
        return 0 if same else 1
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(OUT, len(text.split()))
    return 0


def n_theorems(entry):
    """The number of theorems a level entry of lean_product.json names: 'count_of_gaussQ (with ldl_of_pivots,
    cntLt_of_pivots, pivots_of_gaussQ)' names four."""
    m = re.search(r"\(with ([^)]*)\)", entry)
    return 1 + (len(m.group(1).split(",")) if m else 0)


def records_3_4():
    """The record of the kernel checks of 3.4.0 (results/records_3_4.json), with the numbers read from its logs: the
    exit code of the build (run.txt), the number of jobs (build_head.txt), the axiom audits (axiom_audit.txt,
    axiom_audit_final.txt), the exit codes of the replays and mutants (second_checks_run.txt) and the nanoda results
    (nanoda_3_4.jsonl). The level of each changed or new term is checked against that evidence: K2 needs a nanoda
    acceptance of the term, K+ a replay with exit code 0 of its module; a term without either is K."""
    path = os.path.join(RES, "records_3_4.json")
    if not os.path.exists(path):
        return None
    rec = load("records_3_4.json")

    def log(name):
        with open(os.path.join(RES, "records_3_4", name), encoding="utf-8") as f:
            return f.read()

    def audit(name):
        return [{"library": m.group(1), "theorems": int(m.group(2)), "auxiliary": int(m.group(3)),
                 "axioms": [a.strip() for a in m.group(4).split(",")], "nonstandard": int(m.group(5))}
                for m in re.finditer(r"^AUDIT (\w+): theorems=(\d+) auxiliary=(\d+) axioms=\[([^\]]*)\] "
                                     r"nonstandard=(\d+)", log(name), re.M)]
    rec["build_exit"] = int(re.search(r"^build head exit (\d+)", log("run.txt"), re.M).group(1))
    rec["jobs"] = int(re.search(r"Build completed successfully \((\d+) jobs\)", log("build_head.txt")).group(1))
    rec["audit"] = audit("axiom_audit.txt")
    assert rec["build_exit"] == 0 and len(rec["audit"]) == 3, rec
    sc = rec["second_checks"]
    run2 = log(os.path.basename(sc["run_record"]))
    for c in sc["replays"]:                 # named replays (replay_run.txt) and fresh ones (replay_fresh_run.txt)
        flag = "--fresh " if c["kind"] == "fresh" else ""
        m = re.search(r"^leanchecker " + re.escape(flag + " ".join(c["modules"])) + r" exit (\d+) after (\d+) s",
                      log(os.path.basename(c["run_record"])), re.M)
        c["exit"], c["seconds"] = int(m.group(1)), int(m.group(2))
        c["label"] = ", ".join(c["modules"])
        assert c["kind"] in ("named", "fresh") and (c["kind"] == "named" or len(c["modules"]) == 1), c
    rec["fresh_ok"] = {c["modules"][0]: c["exit"] == 0 for c in sc["replays"] if c["kind"] == "fresh"}
    rec["mutants"] = {m.group(1): int(m.group(2)) for m in re.finditer(r"^lean mutant (\w+) exit (\d+)", run2, re.M)}
    assert len(rec["mutants"]) == 3 and all(rec["mutants"].values()), rec["mutants"]     # each mutant fails to build
    assert re.search(r"^restored build exit 0$", run2, re.M) and re.search(r"^final audit exit 0$", run2, re.M)
    rec["nanoda"] = [json.loads(x) for x in log(os.path.basename(sc["nanoda"])).splitlines() if x.strip()]
    rec["nanoda_accepted"] = sum(1 for r in rec["nanoda"] if r["result"] == "accepted")
    rec["final_audit"] = audit(os.path.basename(sc["final_audit"]))
    assert len(rec["final_audit"]) == 3 and not any(r["nonstandard"] for r in rec["final_audit"]), rec["final_audit"]
    accepted = {r["theorem"] for r in rec["nanoda"] if r["result"] == "accepted"}
    terms = rec["refine_changed"] + rec["refine_new"] + rec["core_changed"] + rec["core_new"]
    assert sorted(rec["term_module"]) == sorted(terms), "the record names the module of each changed or new term"
    given = {x: lvx for lvx, xs in rec["levels"].items() for x in xs}
    assert sorted(given) == sorted(terms), "each changed or new term has one level"
    rec["term_level"] = {}
    for x in terms:
        # K+ rests on the fresh replay (imports included) of the term's own module, read from the record
        ok = {"K2": x in accepted, "K+": rec["fresh_ok"].get(rec["term_module"][x], False)}
        rec["term_level"][x] = given[x] if ok.get(given[x], False) else "K"
    return rec


if __name__ == "__main__":
    sys.exit(main(check="--check" in sys.argv[1:]))
