"""Numbers and tables for the applications and the exact layer, read from the latest E6 (if run), E7, E8, E9 and E10
records (CERTIFY_RESULTS or experiments/results). Writes MANUSCRIPT_DIR/numbers_apps.tex and
MANUSCRIPT_DIR/tables/apps_{aklt,e6,e7,e8}.tex and MANUSCRIPT_DIR/figures/fig_widths.pdf, and checks the statements the text makes. Sections whose
record is missing are skipped and reported.

usage: python3 make_numbers_apps.py [MANUSCRIPT_DIR]   (default: <results dir>/paper; `certify-ed numbers` and run.py pass it)"""
import glob, json, math, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MS = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ.get("CERTIFY_RESULTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")), "paper"))
RES = os.environ.get("CERTIFY_RESULTS", os.path.join(HERE, "results"))
os.makedirs(os.path.join(MS, "tables"), exist_ok=True)
M, CHECKS = {}, []
NOTES = {}        # macro -> provenance note, written as a LaTeX comment after the definition
PROVIDE = set()   # macros written with \providecommand: make_numbers.py owns them (environment block), this
                  # file only supplies them when numbers.tex is absent, so the two files never define one twice
PENDING = {}      # macros the manuscript uses whose value no record of this run contains -> numbers_todo.tex
check = lambda c, s: CHECKS.append((bool(c), s))
# the mode of the run whose records these are ('quick' or 'full'; None outside a run directory of `certify-ed reproduce`)
RUN_MODE = None
if os.path.exists(os.path.join(RES, "manifest.json")):
    with open(os.path.join(RES, "manifest.json")) as _f:
        RUN_MODE = json.load(_f).get("mode")


def macro(k, v, note=None, provide=False):
    M[k] = str(v)
    if note:
        NOTES[k] = " ".join(str(note).split())
    if provide:
        PROVIDE.add(k)


def pending(k, reason):
    """The manuscript uses \\k but this run has no record for it: numbers_todo.tex gets \\todo{reason}."""
    PENDING[k] = " ".join(str(reason).split())


def thin(n):
    """Integer with thin-space thousands separators (math-safe), as in make_numbers.py."""
    return f"{int(n):,}".replace(",", "\\,")


def read_log(prefix):
    """run.log of the latest record of an experiment ('' if missing): a few numbers live only in the log."""
    c = sorted(d for d in glob.glob(os.path.join(RES, prefix + "_2*")) if os.path.isdir(d))
    if not c:
        return ""
    try:
        with open(os.path.join(c[-1], "run.log"), encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def unreduced_block(log, lattice):
    """Largest bordered block of an E10 lattice before the symmetry reduction, from the run.log line
    'largest symmetry-adapted bordered blocks [...] (unreduced max N)' that follows the lattice's header
    (the data.json record stores only the reduced size, D-38 / MS-N11). None if not in the log."""
    import re
    m = re.search(r"^\[[^\]]*\]\s+" + re.escape(lattice) + r": floating-point eta.*$", log, re.M)
    if not m:
        return None
    m2 = re.search(r"\(unreduced max (\d+)\)", log[m.end():])
    nxt = re.search(r"^\[[^\]]*\]\s+\w+: floating-point eta", log[m.end():], re.M)
    if not m2 or (nxt and m2.start() > nxt.start()):
        return None
    return int(m2.group(1))


def symveig_outside_count(text):
    """'N of 64 true eigenvalues lie outside' from docs/symveig_audit.md (the project's audit of symveig
    1.0.0 under a staggered transverse field, RA-32); None if the sentence is missing."""
    import re
    m = re.search(r"(\d+) of (\d+) true eigenvalues lie outside", text or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


E6_VERDICT_CLASSES = ("equivalent", "benign", "test gap", "soundness-relevant")


def e6_verdict_table(text, record):
    """The verdict table of one E6 record in docs/results/E6_verdicts.md: (head, rows), where head holds the version
    named in the section heading and the source and tests hashes of the line under it ('tests_hash' None when the
    section says the tests hash is not recorded), and rows are the lines of the first table of the section as dicts
    with 'id', 'module', 'line', 'site', 'mutation', 'verdict' and 'tests' (test names, [] for 'none'). None when no
    section heading names the record."""
    import re
    m = re.search(r"^## Run \S+ \(([0-9.]+)\), record " + re.escape(record) + r"\s*$", text or "", re.M)
    if not m:
        return None
    rest = text[m.end():]
    nxt = re.search(r"^## ", rest, re.M)
    sec = rest[:nxt.start()] if nxt else rest
    st = re.search(r"Source `([0-9a-f]+)`, tests (?:`([0-9a-f]+)`|not recorded here)", sec)
    head = {"version": m.group(1), "source_hash": st.group(1) if st else None,
            "tests_hash": st.group(2) if st else None}
    rows, header = [], None
    for line in sec.splitlines():
        if not line.startswith("|"):
            if header is not None:
                break                       # the first table ends here
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if header is None:
            header = cells
            continue
        if not "".join(cells).strip("-: "):
            continue                        # the separator line
        r = dict(zip(header, cells))
        module, _, ln = r["site"].strip("`").rpartition(":")
        tests = [] if r["test"] == "none" else [t.strip().split(" ")[0].strip("`") for t in r["test"].split("<br>")]
        rows.append({"id": r["id"], "module": module, "line": int(ln), "site": int(r["site index"]),
                     "mutation": r["mutation"], "verdict": r["verdict"], "tests": tests})
    return head, rows


def e6_rows_closed(rows, version, pin):
    """The rows (of e6_verdict_table) that the pin-check record closes: rows whose verdict is 'test gap' or
    'soundness-relevant' and for which an entry of the same module that names '<version>:<line>' among its survivors
    was killed with at least one of the row's tests among its FAILED tests (named_failed; parameters ignored)."""
    out = []
    for r in rows:
        if r["verdict"] not in ("test gap", "soundness-relevant") or not r["tests"]:
            continue
        tok = f"{version}:{r['line']}"
        for m in (pin or {}).get("mutants", []):
            failed = {t.split("::")[-1].split("[")[0] for t in m.get("named_failed", [])}
            if (m.get("module") == r["module"] and tok in str(m.get("survivors", "")).split()
                    and m.get("outcome") == "killed" and failed & set(r["tests"])):
                out.append(r)
                break
    return out


def e6_pin_record_current(pin, tree):
    """True when the pin-check record ran on a clean tree whose source and tests hashes are those of tree (the
    source_fingerprint of the tree the numbers are produced from) and its baseline passed."""
    pv = (pin or {}).get("provenance") or {}
    return (bool(pv.get("source_hash")) and pv.get("source_hash") == (tree or {}).get("source_hash")
            and bool(pv.get("tests_hash")) and pv.get("tests_hash") == (tree or {}).get("tests_hash")
            and pv.get("source_dirty") is False and pv.get("tests_dirty") is False
            and ((pin or {}).get("baseline") or {}).get("returncode") == 0)


def write_pending(path, items):
    """generated/numbers_todo.tex: the macros still waiting for a record, each as \\todo{reason}; an empty
    file (comment only) when every macro of the manuscript is emitted. main.tex inputs it unconditionally."""
    with open(path, "w", encoding="utf-8") as f:
        f.write("% generated by experiments/make_numbers_apps.py -- do not edit\n")
        if not items:
            f.write("% no pending macros: every number of the manuscript is emitted from the run records\n")
        for k, reason in sorted(items.items()):
            f.write(f"\\newcommand{{\\{k}}}{{\\todo{{{reason}}}}}\n")


# literature values quoted next to our bounds (typed from the cited papers, not computed here); the
# comment in numbers_apps.tex says so for each
LITERATURE = {
    "CrownHalfReducedPaper": ("-0.550158(2)", "literature: Kranitz & Penc, arXiv:2601.07800, Table I, reduced model Crown* (c3 = c12, c5 = 0)"),
    "CrownHalfHeadlinePaper": ("-0.549832(8)", "literature: Kranitz & Penc, arXiv:2601.07800, abstract and Table I, nine-coupling headline bound"),
}


def dec_dir(x, d, up):
    """x with d decimals, rounded toward +inf (up=True) or -inf, computed exactly: for printing bounds."""
    from fractions import Fraction as _F
    q = _F(x) * 10 ** d
    n = math.ceil(q) if up else math.floor(q)
    sign = "-" if n < 0 else ""
    n = abs(n)
    return f"{sign}{n // 10 ** d}.{n % 10 ** d:0{d}d}" if d > 0 else f"{sign}{n}"


from fractions import Fraction as _F


def _sci_dir_parts(x, digits, up):
    e = int(math.floor(math.log10(abs(x))))
    for _ in range(2):
        q = _F(x) / _F(10) ** e * 10 ** digits
        n = math.ceil(q) if up else math.floor(q)
        if abs(n) >= 10 ** (digits + 1):
            e += 1
            continue
        break
    return n, e


def sci_dir(x, digits=1, up=True):
    """Like sci(), with the mantissa rounded toward +inf (up) or -inf, exactly: for printing bounds."""
    if x is None or not np.isfinite(x):
        return "\\ensuremath{\\infty}"
    if x == 0:
        return "0"
    n, e = _sci_dir_parts(x, digits, up)
    sign = "-" if n < 0 else ""
    n = abs(n)
    ms = f"{sign}{n // 10 ** digits}.{n % 10 ** digits:0{digits}d}" if digits > 0 else f"{sign}{n}"
    return ms if e == 0 else f"\\ensuremath{{{ms}\\times10^{{{e}}}}}"


def sci_dir_value(x, digits=1, up=True):
    """The exact rational value that sci_dir(x, digits, up) prints (for checks against the printed number)."""
    if x == 0:
        return _F(0)
    n, e = _sci_dir_parts(x, digits, up)
    return _F(n, 10 ** digits) * _F(10) ** e


ENVS = {}


def latest(prefix):
    c = sorted(d for d in glob.glob(os.path.join(RES, prefix + "_2*")) if os.path.isdir(d))
    if not c:
        return None
    try:
        with open(os.path.join(c[-1], "environment.json")) as f:
            ENVS[prefix] = json.load(f)
    except OSError:
        ENVS[prefix] = {}
    with open(os.path.join(c[-1], "data.json")) as f:
        return json.load(f)


SKIPPED = []

# ---------------------------------------------------------------- AKLT (E10)
e10 = latest("e10_aklt")
if e10 is None:
    SKIPPED.append("E10 (AKLT)")
else:
    lat = e10["lattices"]
    label = {"star": "star $[3.12.12]$", "square_octagon_perp": "square-octagon, $\\eta_\\perp$",
             "square_octagon_par": "square-octagon, $\\eta_\\parallel$", "cross": "cross $[4.6.12]$",
             "decorated_honeycomb": "decorated honeycomb", "decorated_square": "decorated square"}
    crit = {"star": "$\\eta<1/4$", "square_octagon_perp": "$4\\eta_\\perp+2\\eta_\\parallel<1$",
            "square_octagon_par": "", "cross": "$\\eta<1/3$", "decorated_honeycomb": "$\\eta<1/4$",
            "decorated_square": "$\\eta<1/4$"}
    def crit_value(name):
        """Left-hand side of the criterion, normalised so that the criterion reads 'value < 1'."""
        r = lat[name]
        if name == "square_octagon_perp" and "square_octagon" in e10:
            return e10["square_octagon"]["sum_upper"]
        return r["criterion_z"] * r["eta_upper"] if r.get("criterion_z") else None
    with open(os.path.join(MS, "tables", "apps_aklt.tex"), "w") as f:
        f.write("\\begin{tabular}{@{}l l r r r r@{}}\n\\toprule\nLattice & criterion & $\\eta$ published & "
                "$\\eta$ our float & $\\eta$ certified $\\le$ & criterion value\\\\\n\\midrule\n")
        for name in label:
            if name not in lat:
                continue
            r = lat[name]
            cv = crit_value(name)
            f.write(f"{label[name]} & {crit[name]} & {r['eta_published']:.10f} & {r['eta_float']:.10f} & "
                    f"{dec_dir(r['eta_upper'], 10, True)} & {'' if cv is None else dec_dir(cv, 5, True)}\\\\\n")
            # published values have 10 decimals (rounding error <= 5e-11)
            check(r["eta_upper"] >= r["eta_published"] - 5e-11, f"AKLT {name}: bound not below the published value")
            # the excess is the published rounding (<= 5e-11), the threshold margin (1e-9 relative on eta^2) and
            # the factorization term (t' - t, from beta/mu and beta/nu), which dominates on the largest lattices;
            # the statement check tests exactly the printed \AKLTMaxExcess (IMP-27 / SS-15), see below
            check(r["eta_upper"] >= r["eta_float"], f"AKLT {name}: certified bound above our floating-point eta")
            check(abs(r["eta_float"] - r["eta_published"]) < 1e-8, f"AKLT {name}: geometry reproduces published eta")
            if r.get("criterion_holds") is not None:
                check(r["criterion_holds"], f"AKLT {name}: criterion holds (exact comparison)")
        f.write("\\bottomrule\n\\end{tabular}\n")
    if "square_octagon" in e10:
        check(e10["square_octagon"]["criterion_holds"], "square-octagon: 4 eta_perp + 2 eta_par < 1")
        macro("SOsum", dec_dir(e10['square_octagon']['sum_upper'], 5, True))
    for key, name in (("Star", "star"), ("Cross", "cross"), ("DecHoney", "decorated_honeycomb"),
                      ("DecSquare", "decorated_square")):
        if name in lat:
            macro(f"Eta{key}", dec_dir(lat[name]['eta_upper'], 10, True))
    if "decorated_square" in lat:
        macro("DecSquareLargestBlock", lat["decorated_square"]["largest_block"])
        macro("DecSquareMinutes", f"{lat['decorated_square']['seconds'] / 60:.0f}")
    gaps = [lat[n]["eta_upper"] - lat[n]["eta_published"] for n in label if n in lat]
    _excess_txt, _excess_val = sci_dir(max(gaps), 0, True), sci_dir_value(max(gaps), 0, True)
    macro("AKLTMaxExcess", _excess_txt)
    # IMP-27 / SS-15: the check tests what the text prints, not a separate threshold
    check(all(_F(g) <= _excess_val for g in gaps),
          f"AKLT: certified bounds exceed the published eta by at most the printed AKLTMaxExcess ({float(_excess_val):.0e})")
    _worst = max((n for n in label if n in lat), key=lambda n: lat[n]["eta_upper"] - lat[n]["eta_published"])
    macro("AKLTMaxExcessObserved", sci_dir(max(gaps), 1, True),
          note=f"E10 lattices: max over lattices of eta_upper - eta_published ({_worst}), two digits, rounded up (IMP-27 / SS-15)")
    macro("AKLTExcessCheck", _excess_txt,
          note="the threshold of the statement check above: the printed AKLTMaxExcess itself, so text and check quote one number (RA-23)")
    cvs = [crit_value(n) for n in label if n in lat and crit_value(n) is not None]
    # IMP-28 / MS-N01: the lower end of a range is rounded DOWN, the upper end up, so the range contains every value
    macro("AKLTCritMin", dec_dir(min(cvs), 2, False))
    macro("AKLTCritMax", dec_dir(max(cvs), 2, True))
    macro("AKLTCritMinDown", dec_dir(min(cvs), 2, False),
          note="E10 lattices: smallest criterion value (criterion_z * eta_upper, or square_octagon.sum_upper), rounded down (MS-N01)")
    # D-38 / MS-N11: size of the decorated-square pencil before the symmetry reduction; the record stores the
    # reduced blocks in data.json and the unreduced size only in run.log
    if "decorated_square" in lat:
        _unred = unreduced_block(read_log("e10_aklt"), "decorated_square")
        if _unred is None:
            pending("DecSquareNoSymDim", "E10 record (data.json, run.log) does not give the unreduced decorated-square block size")
        else:
            macro("DecSquareNoSymDim", _unred,
                  note="E10 run.log, decorated_square: 'largest symmetry-adapted bordered blocks [...] (unreduced max N)'")
            check(_unred >= lat["decorated_square"]["largest_block"],
                  "AKLT decorated square: the unreduced block is at least the largest symmetry-adapted block")
    check(all(_F(dec_dir(min(cvs), 2, False)) <= _F(v) <= _F(dec_dir(max(cvs), 2, True)) for v in cvs),
          "AKLT: the printed range AKLTCritMin-AKLTCritMax contains every criterion value")
    check(max(cvs) < 1, "AKLT: every criterion value is below 1")
    for name, ks in e10.get("kernel", {}).items():
        check(all(k["kernel_equals_vbs_range"] for k in ks), f"kernel lemma confirmed exactly for {name}")

# ---------------------------------------------------------------- pyrochlore (E9)
e9 = latest("e9_pyrochlore")
if e9 is None:
    SKIPPED.append("E9 (pyrochlore)")
else:
    p = e9["spin1_printed"]
    macro("CrownOneEig", dec_dir(p['eigenvalue_upper'], 7, True))           # an upper bound: rounded up
    macro("CrownOnePublished", f"{p['published_bound']:.6f}")
    macro("CrownOneMargin", sci_dir(p['margin'], 1, False))                 # a lower bound: rounded down
    check(p["contradiction"], "spin-1 printed couplings: certified eigenvalue below the published bound")
    if "no_floating_point_assumption" in p:
        check(p["no_floating_point_assumption"], "spin-1 printed-coupling eigenvalue certified in exact arithmetic")
    # the quick mode of e9_pyrochlore.py evaluates only the classes with prod(2 S~ + 1) <= 125 (33 of the 92), which
    # hold neither the minimising nor the largest class of the full scan: the statements about the landscape's
    # minimum and largest class are skipped for a quick record, not failed or written from the partial scan (the
    # mode of the record decides; a record without one takes the mode of the run's manifest)
    _E9_QUICK = e9.get("mode", RUN_MODE) == "quick"
    # a full run whose E9 record is a quick one is an inconsistent directory (reviewer C, F37-C-3)
    if RUN_MODE == "full":
        check(e9.get("mode") != "quick", "E9 record of the full mode in a full run")
    if _E9_QUICK:
        SKIPPED.append("E9 landscape: the minimising and the largest class (full mode)")
        for _k in ("CrownOneLandscapeMin", "CrownOneMinClassDim", "CrownOneBigClassDim", "CrownOneBigClassAbove"):
            pending(_k, "E9 quick mode: the landscape holds the small classes only")
    else:
        macro("CrownOneLandscapeMin", f"{e9['spin1_landscape']['classes'][0]['energy']:.7f}")
    # the spin-1 ring behind the all-singlet eigenvalue (B3-1 / RA-09): run-stack value and the two radii
    macro("CrownOneRingEzero", f"{p['E0_ring']:.12f}", note="E9 spin1_printed.E0_ring (floating-point lowest eigenvalue of the spin-1 ring of 6; run-stack value)")
    macro("CrownOneRingRadiusFP", sci_dir(p["E0_radius_standard_model"], 1, True),
          note="E9 spin1_printed.E0_radius_standard_model, rounded up (RA-09)")
    if "E0_radius_exact" in p:
        macro("CrownOneRingRadiusExact", sci_dir(p["E0_radius_exact"], 1, True), note="E9 spin1_printed.E0_radius_exact, rounded up")
        check(p["E0_radius_exact"] <= p["E0_radius_standard_model"], "spin-1 ring: the exact radius is not larger than the floating-point one")
    else:
        pending("CrownOneRingRadiusExact", "E9 spin1_printed has no E0_radius_exact (exact re-check not run)")
    # the pair-spin landscape at the re-optimised couplings (MS-N09): dimensions of the minimising and of the
    # largest class, and how far the largest class lies above the minimum (floating point, rounded up)
    _cls = e9["spin1_landscape"]["classes"]
    _min_cls, _big_cls = _cls[0], max(_cls, key=lambda c: c["dim"])
    check(all(_cls[i]["energy"] <= _cls[i + 1]["energy"] for i in range(len(_cls) - 1)), "E9 landscape: classes are sorted by energy")
    if not _E9_QUICK:
        macro("CrownOneMinClassDim", thin(_min_cls["dim"]), note=f"E9 spin1_landscape.classes[0].dim (class {_min_cls['pair_spins2']}, S^z=0 block)")
        check(len(set(_big_cls["pair_spins2"])) == 1 and _big_cls["pair_spins2"][0] == max(max(c["pair_spins2"]) for c in _cls),
              "E9 landscape: the largest class is the all-S~=2 class")
        macro("CrownOneBigClassDim", thin(_big_cls["dim"]), note=f"E9 spin1_landscape: dim of the largest class ({_big_cls['pair_spins2']})")
        macro("CrownOneBigClassAbove", sci_dir(_big_cls["energy"] - _min_cls["energy"], 0, True),
              note="E9 spin1_landscape: energy of the largest class minus the minimising class, rounded up (floating point, MS-N09)")
        check(_big_cls["energy"] >= _min_cls["energy"], "E9 landscape: the largest class lies above the minimising class")
    # B3-2: the two pair-spin sectors the paper names, at the PRINTED couplings. Recorded by E9 only from the
    # named-sector step (spin1_printed.named_sectors); earlier records have the landscape at the re-optimised
    # couplings only, which is a different number, so nothing is substituted
    _named = {tuple(s["pair_spins2"]): s for s in p.get("named_sectors", [])}
    for key, cfg in (("CrownOneNamedSectorA", (0, 0, 0, 4, 0, 4)), ("CrownOneNamedSectorB", (0, 4, 4, 0, 4, 4))):
        if cfg in _named:
            macro(key, f"{_named[cfg]['energy']:.7f}",
                  note=f"E9 spin1_printed.named_sectors: lowest eigenvalue of the pair-spin class {[t // 2 for t in cfg]} at the printed couplings (floating point, S^z=0 block)")
        else:
            pending(key, "E9 named-sector step pending (3.1.0 final run)")
    if _named:
        check(all(abs(s["energy"] - p["published_bound"]) < 1e-5 for s in _named.values()),
              "E9 named sectors: both sectors the paper names reproduce its value to 1e-5")
        check(all(s["energy"] > p["eigenvalue_upper"] for s in _named.values()),
              "E9 named sectors: both lie above the certified all-singlet eigenvalue")
    for key, (val, src) in LITERATURE.items():
        macro(key, val, note=src)
    _apps_md = os.path.join(ROOT, "docs", "applications.md")
    if os.path.exists(_apps_md):
        with open(_apps_md, encoding="utf-8") as f:
            _apps_txt = f.read()
        check(LITERATURE["CrownHalfReducedPaper"][0].lstrip("-") in _apps_txt,
              "docs/applications.md quotes the same published reduced-model value as CrownHalfReducedPaper")
    # B2-4: the nine-coupling headline bound of the paper reproduced in floating point. No E9 step computes it
    # (certify_crown covers the reduced model); it is emitted from the record once one does
    if "headline_estimate" in e9.get("spin_half_nine_coupling", {}):
        macro("CrownHalfHeadlineFloat", f"{e9['spin_half_nine_coupling']['headline_estimate']:.8f}",
              note="E9 spin_half_nine_coupling.headline_estimate (floating point)")
    else:
        pending("CrownHalfHeadlineFloat", "E9 nine-coupling floating-point step not in this run (B2-4)")
    if "spin_half" in e9:
        macro("CrownHalfBound", e9["spin_half"]["lower_bound_rounded_down"])
        check(e9["spin_half"]["no_floating_point_assumption"], "crown S=1/2 bound certified in exact arithmetic")
        sh = e9["spin_half"]
        check(sh["lower_bound"] <= sh["e0_estimate"], "crown S=1/2: certified bound below the Lanczos estimate")
        check(sh["e0_estimate"] - sh["lower_bound"] < 2e-9, "crown S=1/2: certified bound within 2e-9 of lambda_min")
        check(sh["lower_bound"] >= -0.550158313, "crown S=1/2: at least as sharp as the 10-17 certificate (-0.550158313)")
        macro("CrownHalfEstimate", f"{sh['e0_estimate']:.10f}")
    else:
        SKIPPED.append("E9 S=1/2 crown (full mode)")

# ---------------------------------------------------------------- exact benchmarks (E7)
e7 = latest("e7_exact_benchmarks")
if e7 is None:
    SKIPPED.append("E7 (exact benchmarks)")
else:
    with open(os.path.join(MS, "tables", "apps_e7.tex"), "w") as f:
        f.write("\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{0.34\\textwidth} r r r r r@{}}\n\\toprule\n"
                "System & block dim & sectors & $E_0$ & exact radius & time (s)\\\\\n\\midrule\n")
        for r in e7["E7"]:
            f.write(f"{r['system']} & {r['block_dim']} & {len(r['sectors'])} & {r['E0']:.12f} & "
                    f"{sci_dir(r['exact_radius'])} & {r['exact_check_seconds']:.0f}\\\\\n")
            check(r["status"] == "CERTIFIED", f"E7 {r['system']} certified")
        f.write("\\bottomrule\n\\end{tabular}\n")
    ts7 = [r["exact_check_seconds"] for r in e7["E7"]]
    macro("EsevenMinSeconds", f"{min(ts7):.0f}")
    macro("EsevenMaxSeconds", f"{max(ts7):.0f}")

# ---------------------------------------------------------------- symveig comparison (E8)
e8 = latest("e8_symveig_comparison")
if e8 is None:
    SKIPPED.append("E8 (symveig comparison)")
else:
    rows = e8["E8"]
    with open(os.path.join(MS, "tables", "apps_e8.tex"), "w") as f:
        f.write("\\begin{tabular}{@{}l r r r r r r@{}}\n\\toprule\nModel & $L$ & dim & symveig max $h$ & ours max $h$ & "
                "symveig median & ours median\\\\\n\\midrule\n")
        for r in rows:
            f.write(f"{r['model']} & {r['L']} & {r['dim']} & {r['symveig_max_halfwidth']:.1e} & "
                    f"{r['certify_max_halfwidth']:.1e} & {r['symveig_median_halfwidth']:.1e} & "
                    f"{r['certify_median_halfwidth']:.1e}\\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    check(all(r["certify_complete"] for r in rows), "E8: every certify_ed whole-spectrum enclosure is complete")
    big = [r for r in rows if r["L"] == 12]
    if big:
        ratios = [r["symveig_median_halfwidth"] / r["certify_median_halfwidth"] for r in big]
        macro("EeightMedianRatioMin", f"{min(ratios):.0f}")
        macro("EeightMedianRatioMax", f"{max(ratios):.0f}")

    # figure: how the half-widths scale with the dimension, for the two rounding-bound forms
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # palette: reference categorical slots 1-2 (validated all-pairs, light mode); text in ink tokens
    BLUE, ORANGE, INK, INK2, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
                         "legend.frameon": False, "pdf.fonttype": 42})
    os.makedirs(os.path.join(MS, "figures"), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.1), sharey=True)
    dims = np.array([r["dim"] for r in rows], dtype=float)
    slopes = {}
    for ax, stat, title in ((axes[0], "median", "median half-width"), (axes[1], "max", "largest half-width")):
        for tool, key, color, mk, name in (("symveig", f"symveig_{stat}_halfwidth", BLUE, "o",
                                            "symveig 1.0.0 ($\\gamma_{4n}\\|A\\|_F\\|x\\|$)"),
                                           ("certify", f"certify_{stat}_halfwidth", ORANGE, "s",
                                            "certify-ed ($|A||x|$, counts certified)")):
            h = np.array([r[key] for r in rows])
            ax.plot(dims, h, mk, color=color, ms=4.5, ls="none", label=name, mec="white", mew=0.6)
            sel = dims >= 64       # the smallest blocks sit at the floor of a few ulps
            a, b = np.polyfit(np.log10(dims[sel]), np.log10(h[sel]), 1)
            slopes[(tool, stat)] = a
            xs = np.array([dims[sel].min(), dims.max()])
            ax.plot(xs, 10 ** (a * np.log10(xs) + b), "-", color=color, lw=1.2, alpha=0.7)
            ax.annotate(f"$\\propto d^{{{a:.2f}}}$", (xs[-1], 10 ** (a * np.log10(xs[-1]) + b)),
                        xytext=(6, -6 if tool == "certify" else 6), textcoords="offset points", va="center",
                        fontsize=7.5, color=INK2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("dimension of the matrix $d$")
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlim(10, 4096 * 3)
    axes[0].set_ylabel("eigenvalue half-width")
    hs, ls = axes[0].get_legend_handles_labels()
    fig.legend(hs, ls, loc="lower center", ncol=2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(MS, "figures", "fig_widths.pdf"))
    plt.close(fig)
    macro("EeightSlopeSymMedian", f"{slopes[('symveig', 'median')]:.2f}")
    macro("EeightSlopeOursMedian", f"{slopes[('certify', 'median')]:.2f}")
    macro("EeightSlopeSymMax", f"{slopes[('symveig', 'max')]:.2f}")
    macro("EeightSlopeOursMax", f"{slopes[('certify', 'max')]:.2f}")
    check(slopes[("certify", "median")] < slopes[("symveig", "median")],
          "E8: median half-widths grow more slowly with d for the |A||x| bound than for the gamma_4n ||A||_F form")
    ts = [r["certify_seconds"] / r["symveig_seconds"] for r in big] if big else []
    if ts:
        macro("EeightSlowdownMin", f"{min(ts):.1f}")
        macro("EeightSlowdownMax", f"{max(ts):.1f}")

# RA-32 / MS-N11: symveig 1.0.0 under a staggered transverse field (L = 6): eigenvalues outside its enclosures.
# The E8 record compares conserving models only; the count is the project's audit note (a repository
# document, named in the comment), until an E8 step records it
_audit = os.path.join(ROOT, "docs", "symveig_audit.md")
_outside = None
if os.path.exists(_audit):
    with open(_audit, encoding="utf-8") as f:
        _outside = symveig_outside_count(f.read())
if _outside is None:
    pending("SymveigPtwoOutside", "docs/symveig_audit.md does not state the count of eigenvalues outside symveig's enclosures")
else:
    macro("SymveigPtwoOutside", _outside[0],
          note=f"docs/symveig_audit.md: '{_outside[0]} of {_outside[1]} true eigenvalues lie outside' (audit of symveig 1.0.0, "
               f"staggered field 0.05 sigma^x, L = 6; not a run record)")
    check(_outside[1] == 64, "symveig audit: the staggered-field case is the L = 6 chain (64 eigenvalues)")

# ---------------------------------------------------------------- mutation analysis (E6, opt-in)
e6 = latest("e6_mutation")
if e6 is None:
    SKIPPED.append("E6 (mutation analysis; opt-in: --with-mutation)")
elif "summary" not in e6:
    # an E6 step that aborted (for example because the unmutated suite failed in the copy) wrote no summary: the run
    # fails here with a check instead of a KeyError (the 3.4.0 run, docs/results/RESULT_evidence_run_3.4.0.md)
    check(False, "E6 wrote its summary (the record says: " + str(e6.get("_aborted", "no summary")) + ")")
else:
    e6dir = sorted(d for d in glob.glob(os.path.join(RES, "e6_mutation_2*")) if os.path.isdir(d))[-1]
    sm = e6["summary"]
    macro("MutN", sm["n"])
    macro("MutKilled", sm["killed"])
    macro("MutTimeouts", sm["timeouts"])
    macro("MutSurvived", sm["survived"])
    macro("MutScore", f"{sm['score']:.2f}")
    env6 = ENVS.get("e6_mutation", {})
    if "tests_dirty" in env6:
        check(not env6["tests_dirty"], "E6 ran against the committed test suite (no uncommitted test changes)")
    cls_path = os.path.join(e6dir, "classification.json")
    insp_path = os.path.join(e6dir, "inspection.json")
    rck_path = os.path.join(e6dir, "recheck.json")

    STAMPS = {}

    def stamped(obj, what, key="provenance"):
        """MS-N03: post-run files in the E6 record must say which source and test suite they refer to."""
        pv = obj.get(key) or {}
        ok = bool(pv.get("source_hash")) and bool(pv.get("tests_hash"))
        check(ok, f"E6 {what} carries a provenance stamp (source_hash, tests_hash)")
        if pv.get("source_hash") and env6.get("source_hash"):
            same = pv["source_hash"] == env6["source_hash"]
            check(same, f"E6 {what} refers to the computational source of the E6 run ({env6['source_hash']})")
            ok = ok and same
        STAMPS[what] = ok
        return pv
    cats = {}
    if os.path.exists(cls_path):
        with open(cls_path) as f:
            cls = json.load(f)
        check(cls["run"] == os.path.basename(e6dir), "E6 classification belongs to this run")
        check(sum(cls["survivor_categories"].values()) == sm["survived"], "E6: every survivor is classified")
        cats = dict(cls["survivor_categories"])
        stamped(cls, "classification.json")
    else:
        SKIPPED.append("E6 classification (run e6_classify.py)")
    rechecked = {}
    if os.path.exists(rck_path):
        with open(rck_path) as f:
            rck = json.load(f)
        pv = stamped(rck, "recheck.json", key="_provenance")
        rechecked = {k: v for k, v in rck.items() if not k.startswith("_")}
        macro("MutRecheckTestsHash", pv.get("tests_hash", "unknown"))
        macro("MutRecheckKilled", sum(1 for v in rechecked.values() if v.get("recheck") not in (None, "survived")))
    verdicts = {}
    if os.path.exists(insp_path):
        with open(insp_path) as f:
            insp = json.load(f)
        verdicts = insp["summary"]
        check(insp["inspected"] == cats.get("needs inspection", -1),
              "E6: every survivor that needed inspection has a recorded verdict")
        stamped(insp, "inspection.json")
        closed = verdicts.get("test added, mutant now killed", 0)
        if closed:
            check(bool(rechecked) and closed <= sum(1 for v in rechecked.values() if v.get("recheck") not in (None, "survived")),
                  "E6: every 'test added, mutant now killed' verdict is backed by a recheck.json entry")
    elif cats.get("needs inspection"):
        # the verdicts of a run without inspection.json: its section of docs/results/E6_verdicts.md, whose line under
        # the heading names the run's source and tests hashes (the stamp of MS-N03 for a repository document), and
        # the pin-check record docs/results/e6_pin_check.json for 'test added, mutant now killed'
        vt = None
        vpath = os.path.join(ROOT, "docs", "results", "E6_verdicts.md")
        if os.path.exists(vpath):
            with open(vpath, encoding="utf-8") as f:
                vt = e6_verdict_table(f.read(), os.path.basename(e6dir))
        if vt is None:
            SKIPPED.append(f"E6 inspection ({cats['needs inspection']} survivors await a human verdict)")
        else:
            vhead, vrows = vt
            same = bool(vhead["source_hash"]) and vhead["source_hash"] == env6.get("source_hash")
            check(same, "E6 verdicts (docs/results/E6_verdicts.md) refer to the computational source of the E6 run "
                        f"({env6.get('source_hash')})")
            if vhead["tests_hash"] and env6.get("tests_hash"):
                check(vhead["tests_hash"] == env6["tests_hash"], "E6 verdicts refer to the test suite of the E6 run")
                same = same and vhead["tests_hash"] == env6["tests_hash"]
            want = sorted((r["module"], r["line"], r["mutation"]) for r in cls["survivors"]
                          if r["category"] == "needs inspection")
            check(sorted((r["module"], r["line"], r["mutation"]) for r in vrows) == want,
                  "E6: every survivor that needed inspection has a recorded verdict (docs/results/E6_verdicts.md)")
            check(all(r["verdict"] in E6_VERDICT_CLASSES for r in vrows),
                  "E6: every verdict is one of " + ", ".join(E6_VERDICT_CLASSES))
            verdicts = {c: sum(r["verdict"] == c for r in vrows) for c in E6_VERDICT_CLASSES}
            pin = {}
            ppath = os.path.join(ROOT, "docs", "results", "e6_pin_check.json")
            if os.path.exists(ppath):
                with open(ppath, encoding="utf-8") as f:
                    pin = json.load(f)
            gaps = [r for r in vrows if r["verdict"] in ("test gap", "soundness-relevant")]
            closed = len(e6_rows_closed(vrows, vhead["version"], pin))
            check(closed == len(gaps), "E6: every test gap and soundness-relevant survivor has a test that kills its "
                                       "mutant with a FAILED named test (docs/results/e6_pin_check.json)")
            verdicts["test added, mutant now killed"] = closed
            sys.path.insert(0, ROOT)
            from certify_ed.provenance import source_fingerprint
            current = e6_pin_record_current(pin, source_fingerprint(ROOT))
            check(current, "E6 pin-check record ran on this tree (source and tests hashes equal, both clean, baseline "
                           "passed)")
            STAMPS["E6_verdicts.md"] = same and current
            macro("MutVerdictEquivalent", verdicts["equivalent"])
            macro("MutVerdictBenign", verdicts["benign"])
            macro("MutVerdictTestGap", verdicts["test gap"])
            macro("MutVerdictSoundness", verdicts["soundness-relevant"])
    macro("MutNeedInspection", cats.get("needs inspection", 0))
    macro("MutGapsClosed", verdicts.get("test added, mutant now killed", 0))
    # MS-N03: the same count, emitted only when inspection.json and recheck.json carry provenance stamps that
    # name the source of the E6 run (so the number is tied to a test suite and a source), or when the verdict section
    # names that source and the pin-check record carries its stamp; otherwise pending
    if (STAMPS.get("inspection.json") and STAMPS.get("recheck.json")) or STAMPS.get("E6_verdicts.md"):
        macro("MutGapsClosedStamped", verdicts.get("test added, mutant now killed", 0),
              note="E6 inspection.json summary 'test added, mutant now killed', with inspection.json and "
                   "recheck.json stamped (source_hash, tests_hash), or docs/results/E6_verdicts.md with "
                   "docs/results/e6_pin_check.json made on this tree")
    else:
        pending("MutGapsClosedStamped", "E6 inspection.json / recheck.json of this run carry no provenance stamp, "
                "and no verdict section with a stamped pin-check record stands in for them (MS-N03)")
    with open(os.path.join(MS, "tables", "apps_e6.tex"), "w") as f:
        f.write("\\begin{tabular}{@{}l r@{}}\n\\toprule\nOutcome & mutants\\\\\n\\midrule\n")
        f.write(f"sampled & {sm['n']}\\\\\nkilled by the test suite & {sm['killed']}\\\\\n"
                f"timed out & {sm['timeouts']}\\\\\nsurvived & {sm['survived']}\\\\\n\\midrule\n")
        for c, n in sorted(cats.items(), key=lambda kv: -kv[1]):
            if c == "needs inspection":
                continue
            f.write(f"\\quad survivor: {c} & {n}\\\\\n")
        if cats.get("needs inspection"):
            f.write(f"\\quad survivor: needed inspection & {cats['needs inspection']}\\\\\n")
            for v, n in sorted(verdicts.items(), key=lambda kv: -kv[1]):
                f.write(f"\\qquad verdict: {v} & {n}\\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- run manifest (when RES is a run directory)
_man = os.path.join(RES, "manifest.json")
if os.path.exists(_man):
    with open(_man) as f:
        man = json.load(f)
    order = [k for k in ("tests", "E0", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10") if k in man["steps"]]
    with open(os.path.join(MS, "tables", "run_manifest.tex"), "w") as f:
        f.write("\\begin{tabular}{@{}l l r l l@{}}\n\\toprule\nStep & script & minutes & status & source\\\\\n\\midrule\n")
        for k in order:
            st = man["steps"][k]
            script = st.get("script", "pytest").replace("_", "\\_")
            mins = st.get("seconds", 0) / 60
            src = st.get("source_hash") or "---"
            status = st.get("status") or ("ok" if st.get("returncode") == 0 else "failed")
            f.write(f"{k} & \\texttt{{{script}}} & {mins:.0f} & {status} & \\texttt{{{src}}}\\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    exp = [man["steps"][k] for k in order if k != "tests"]
    if RUN_MODE == "quick":   # the steps of the full mode (E2, E4, E5) are skipped in a quick run, not failed
        exp = [st for st in exp if not (st.get("status") == "skipped" and st.get("reason") == "full mode only")]
    macro("RunStepMinutes", f"{sum(st.get('seconds', 0) for st in exp) / 60:.0f}")
    check(all(st.get("status") == "ok" for st in exp), "run manifest: every experiment step ok")
    srcs = {st.get("source_hash") for st in exp}
    check(len(srcs) == 1 and None not in srcs, f"run manifest: every step ran at one computational source {sorted(map(str, srcs))}")
    if "tests" in man["steps"]:
        macro("RunTestsSummary", man["steps"]["tests"].get("summary", "").split(" in ")[0].replace(",", ";"))

# ---------------------------------------------------------------- environment (MS-N12)
_flint_c = sorted({str(e.get("flint_c_library")) for e in ENVS.values() if e.get("flint_c_library")})
_flint_py = sorted({str(e.get("flint")) for e in ENVS.values() if e.get("flint") and e.get("flint") != "not installed"})
# make_numbers.py defines the environment block (E0 record) with \newcommand; these are fallbacks for a
# quick run without E0-E5 records, written with \providecommand so that LaTeX never sees two definitions
_ENV_NOTE = "E6-E10 environment.json; fallback (providecommand), make_numbers.py defines it from the E0 record"
macro("FlintCVersion", ", ".join(_flint_c) if _flint_c else "unknown", note=_ENV_NOTE, provide=True)
macro("FlintLibVersion", ", ".join(_flint_c) if _flint_c else "unknown", note=_ENV_NOTE + " (MS-N12)", provide=True)
macro("PythonFlintVersion", ", ".join(_flint_py) if _flint_py else "unknown", note=_ENV_NOTE, provide=True)
check(len(_flint_c) <= 1 and len(_flint_py) <= 1, "E6-E10 ran with one python-flint / FLINT version")
_cert_v = sorted({str(e.get("certify_ed")) for e in ENVS.values() if e.get("certify_ed")})
macro("CertifyEdVersion", ", ".join(_cert_v) if _cert_v else "unknown", note=_ENV_NOTE, provide=True)

# ---------------------------------------------------------------- provenance
_src = {k: (e.get("source_hash"), e.get("source_dirty")) for k, e in ENVS.items()}
if _src:
    check(len({h for h, _ in _src.values()}) == 1 and None not in {h for h, _ in _src.values()},
          f"E6-E10 ran with the same computational source ({sorted({str(h) for h, _ in _src.values()})})")
    check(not any(d for _, d in _src.values()), "E6-E10 ran without uncommitted changes to certify_ed/ or experiments/")
    macro("SourceHash", next(iter(_src.values()))[0])
    # IMP-26: the computational source the run's manifest names (the whole run, not one experiment); the
    # v4 text quotes it next to \SourceHash. Equal to the experiments' hash when the run was not extended
    # across a source change
    _man_src = (man.get("source") or {}).get("source_hash") if os.path.exists(_man) else None
    macro("SourceHashNew", _man_src or next(iter(_src.values()))[0],
          note="manifest.json source.source_hash (the run's computational source; the E6-E10 environment.json hash if the manifest is absent)")
    if _man_src:
        check(_man_src == next(iter(_src.values()))[0], "run manifest: the manifest's source hash is the experiments' source hash")

# ---------------------------------------------------------------- write
with open(os.path.join(MS, "numbers_apps.tex"), "w") as f:
    f.write("% generated by experiments/make_numbers_apps.py -- do not edit\n")
    for k, v in sorted(M.items()):
        cmd = "providecommand" if k in PROVIDE else "newcommand"
        f.write(f"\\{cmd}{{\\{k}}}{{{v}}}" + (f"  % {NOTES[k]}" if k in NOTES else "") + "\n")
write_pending(os.path.join(MS, "numbers_todo.tex"), PENDING)
for k in sorted(PENDING):
    print(f"pending {k}: {PENDING[k]}")
bad = [s for ok, s in CHECKS if not ok]
for ok, s in CHECKS:
    print(("ok    " if ok else "CHECK FAILED ") + s)
for s in SKIPPED:
    print("skipped " + s)
print(f"{len(CHECKS) - len(bad)}/{len(CHECKS)} checks pass")
sys.exit(1 if bad else 0)
