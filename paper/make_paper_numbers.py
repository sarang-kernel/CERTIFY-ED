"""Write the run-dependent numbers of the combined paper from the records of one evidence run.

usage: python paper/make_paper_numbers.py RUN_DIR [OUT_TEX]

RUN_DIR is the directory that `certify-ed reproduce` writes (results/run_full_<date>). OUT_TEX defaults to
paper/numbers_run.tex beside this script. The script copies every macro of RUN_DIR/paper/numbers.tex and
RUN_DIR/paper/numbers_apps.tex, which experiments/make_numbers.py and experiments/make_numbers_apps.py wrote in that
run, adds the macros listed in paper/NUMBERS.md that those files do not hold (computed from the data.json records,
classification.json and manifest.json of the run), and checks the statements the paper makes about the numbers. Each
statement that the records do not support is printed as a line starting with CHECK FAILED, and the exit code is then
1. Every printed certified bound is rounded outward at its last printed digit. Only the standard library is used.
"""

import glob
import json
import math
import os
import re
import sys
from datetime import datetime
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN, Decimal, localcontext
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
WORDS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
]
MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
MAC, NOTE, CHECKS = {}, {}, []


def macro(name, value, note):
    if not re.fullmatch(r"[A-Za-z]+", name):
        raise ValueError(f"bad macro name {name}")
    MAC[name] = str(value)
    NOTE[name] = " ".join(str(note).split())


def check(cond, statement):
    CHECKS.append((bool(cond), statement))


def word(n):
    return WORDS[n] if 0 <= n < len(WORDS) else thin(n)


def thin(n):
    return f"{int(n):,}".replace(",", "\\,")


def directed(x, digits, mode, fixed=False):
    """Decimal string of x rounded at `digits` significant digits (or decimals when fixed) in direction
    mode ('up' towards +inf, 'down' towards -inf, 'near')."""
    if isinstance(x, Fraction):
        # 80 significant digits; the quantization below then rounds in the requested direction (the inputs here
        # are binary64 values and short decimals, whose exact quotients do not need more digits to round correctly)
        with localcontext() as ctx:
            ctx.prec = 80
            d = Decimal(x.numerator) / Decimal(x.denominator)
    else:
        d = Decimal(x)
    rnd = {"up": ROUND_CEILING, "down": ROUND_FLOOR, "near": ROUND_HALF_EVEN}[mode]
    if fixed:
        q = Decimal(1).scaleb(-digits)
    else:
        if d == 0:
            return "0"
        e = d.adjusted()
        q = Decimal(1).scaleb(e - digits + 1)
    r = d.quantize(q, rounding=rnd)
    if not fixed and r != 0 and r.adjusted() != (d.adjusted()):
        q = Decimal(1).scaleb(r.adjusted() - digits + 1)
        r = d.quantize(q, rounding=rnd)
    return format(r, "f")


def sci(x, digits, mode):
    """LaTeX a.b\\times10^{e}, rounded at `digits` significant digits in direction `mode`."""
    s = directed(x, digits, mode)
    d = Decimal(s)
    if d == 0:
        return "0"
    e = d.adjusted()
    m = d.scaleb(-e)
    ms = format(m.quantize(Decimal(1).scaleb(-(digits - 1))), "f")
    return f"\\ensuremath{{{ms}\\times10^{{{e}}}}}"


def shortest(x):
    return repr(float(x))


def esc(s):
    return str(s).replace("_", "\\_")


def latest(run, prefix):
    c = sorted(d for d in glob.glob(os.path.join(run, prefix + "_*")) if os.path.isfile(os.path.join(d, "data.json")))
    if not c:
        return None, None
    with open(os.path.join(c[-1], "data.json"), encoding="utf-8") as f:
        return c[-1], json.load(f)


def parse_macros(path):
    """Macros of a generated numbers file: name -> (value, comment)."""
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path, encoding="utf-8"):
        m = re.match(r"\\(?:new|provide)command\{\\([A-Za-z]+)\}\{", line)
        if not m:
            continue
        i, depth = m.end(), 1
        while i < len(line) and depth:
            depth += {"{": 1, "}": -1}.get(line[i], 0)
            i += 1
        out[m.group(1)] = (line[m.end() : i - 1], line[i:].strip())
    return out


def main(run, out_tex):
    run = os.path.abspath(run)
    copied = {}
    for fn in ("numbers.tex", "numbers_apps.tex"):
        for k, v in parse_macros(os.path.join(run, "paper", fn)).items():
            copied.setdefault(k, (v[0], f"{fn}" + (f" {v[1]}" if v[1] else "")))
    if not copied:
        raise SystemExit(f"no paper/numbers.tex or numbers_apps.tex in {run}")
    with open(os.path.join(run, "manifest.json"), encoding="utf-8") as f:
        man = json.load(f)
    env = man.get("environment", {})

    # ---- the run
    macro("RunName", esc(os.path.basename(run)), "directory name of the run")
    macro("RunVersion", env.get("certify_ed", "?"), "manifest environment.certify_ed")
    st = datetime.fromisoformat(man["started"])
    macro("RunDateText", f"{st.day} {MONTHS[st.month - 1]} {st.year}", "manifest started")
    plat = str(env.get("platform", "")).lower()
    macro(
        "RunPlatform",
        "Windows" if plat.startswith("win") else ("Linux" if plat.startswith("linux") else plat),
        "manifest environment.platform",
    )
    if man.get("finished"):
        hrs = (datetime.fromisoformat(man["finished"]) - st).total_seconds() / 3600
        macro("RunHours", f"{hrs:.1f}", "manifest finished minus started, hours")
    e6s = man.get("steps", {}).get("E6", {}).get("seconds")
    if e6s is not None:
        macro("RunESixSeconds", thin(int(e6s)) + f"{e6s - int(e6s):.1f}"[1:], "manifest steps.E6.seconds")
    bad = [k for k, v in man.get("steps", {}).items() if isinstance(v, dict) and v.get("status", "ok") != "ok"]
    check(not bad, f"every step of the run is ok (not ok: {bad})")
    check(not man.get("git_dirty") and not man.get("source", {}).get("source_dirty"), "the run is from a clean tree")

    # ---- E0
    _, e0 = latest(run, "e0_verifier_validation")
    if e0:
        bmax = e0["b_inertia"]["beta_max"]
        orders = round(math.log10(5.4e-3 / bmax))
        macro(
            "VbOrdersWord",
            word(orders),
            "E0 b_inertia.beta_max against 5.4e-3 of the 3.1.0 run (E0_verifier_validation.md)",
        )
        check(
            e0["a_enclosures"]["violations_interval"] == 0 and e0["a_enclosures"]["violations_group_count"] == 0,
            "E0: no enclosure missed its eigenvalue",
        )
        check(e0["b_inertia"]["violations"] == 0, "E0: no inertia count was wrong")
        check(
            e0["d_jw_convention_episode"]["number_conserving_agree"]
            == e0["d_jw_convention_episode"]["number_conserving_models"],
            "E0: the number-conserving models all agree with QuSpin",
        )

    # ---- E1
    _, e1 = latest(run, "e1_failure_matrix")
    if e1:
        mech = {
            "F1": ("coupling sign", r"$J\to-J$ on one $zz$ bond"),
            "F2": ("Pauli/spin convention", r"couplings for $S=\sigma/2$ used with Pauli matrices"),
            "F3": ("site order", r"sites numbered right to left; field on site 0"),
            "F4": ("Jordan--Wigner sign", r"wrap-around hopping without the string"),
            "F5": ("sector as global", r"$S^z=0$ states reported as the model's lowest"),
            "F6": (r"$k=0$ as $S^z=0$", r"$k=0$ states reported as the $S^z=0$ lowest"),
            "F7": ("Lanczos ghosts", r"400 steps without reorthogonalisation"),
            "F8": ("loose convergence", r"tolerance $10^{-4}$ reported to 10 digits"),
            "F9": ("swapped vectors", r"vectors of levels 0 and 1 interchanged"),
            "F10a": ("phase, ground sector", r"sign error in one momentum-basis vector"),
            "F10b": ("phase, high sector", r"same error in a block with no state below the cut"),
            "F11a": ("missing ground sector", r"ground-state block omitted from the pooled list"),
            "F11b": ("missing high sector", r"fully polarised block omitted"),
        }
        wrong = [r for r in e1["rows"] if r["case"].split()[0] not in ("F0", "F12")]
        rows, p1, p2miss, inc, fail, loc = [], [], [], [], 0, 0
        for r in wrong:
            cid = r["case"].split()[0]
            lab, mtxt = mech.get(cid, (esc(r["case"]), esc(r["mechanism"])))
            p3 = r["P3_certify_ed"]
            if p3 == "FAILED":
                s3, fail = r"\FAIL", fail + 1
            elif "INCONCLUSIVE" in p3 and "CERTIFIED" not in p3.replace("INCONCLUSIVE", ""):
                s3 = r"\INC"
                inc.append(cid)
            else:
                s3 = esc(p3)
            if not r["P1_residual_only"]:
                p1.append(cid)
            if r["P2_recomputation"]:
                p2miss.append(cid)
            loc += bool(r["P3_localizes"])
            rows.append(
                f"{cid} {lab} & {mtxt} & {'passes' if r['P1_residual_only'] else 'flags'} & "
                f"{'passes' if r['P2_recomputation'] else 'flags'} & {s3} & {'yes' if r['P3_localizes'] else 'no'} \\\\"
            )

        def lst(xs):
            return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]

        macro(
            "EoneTableRows",
            " ".join(rows),
            "E1 data.json rows: P1_residual_only, P2_recomputation, P3_certify_ed, P3_localizes",
        )
        macro("EonePoneList", lst(p1) if p1 else "none", "E1 rows flagged by P1")
        macro("EonePtwoMissedList", lst(p2miss) if p2miss else "none", "E1 wrong rows that P2 accepts")
        macro("EonePtwoMissed", word(len(p2miss)), "E1 count of wrong rows that P2 accepts")
        macro("EoneIncList", lst(inc) if inc else "none", "E1 rows with P3 INCONCLUSIVE")
        macro("EoneLocated", str(loc), "E1 wrong rows with P3_localizes true")
        check(fail + len(inc) == len(wrong), "E1: P3 refuses every wrong result (FAILED or INCONCLUSIVE)")
        check(p1 == ["F8", "F9"], "E1: P1 flags exactly the accuracy errors F8 and F9")
        check(inc == ["F7"], "E1: the only INCONCLUSIVE case of P3 is F7")
        check(
            p2miss == ["F3", "F9", "F10b", "F11b"],
            "E1: P2 accepts exactly F3, F9, F10b and F11b (the text explains these four)",
        )
        check(
            loc == 11 and all(not r["P3_localizes"] for r in wrong if r["case"].split()[0] in ("F8", "F9")),
            "E1: P3 locates the error in every case except F8 and F9 (Figure fig:e1 of the 3.1.0 run)",
        )
        f12 = [r for r in e1["rows"] if r["case"].startswith("F12")]
        check(f12 and f12[0]["P3_certify_ed"] == "CERTIFIED", "E1: the control F12 is certified")

    # ---- E2
    _, e2 = latest(run, "e2_cost")
    if e2:
        macro("EtwoLimit", str(e2["settings"]["certifier_timeout_s"]), "E2 settings.certifier_timeout_s")
        refused, timeout, alloc, other = [], [], [], []
        sq = None
        for r in e2["rows"]:
            dim = r["producer"]["dim"]
            c = r["certifier"]
            lab = r["label"]
            if lab.startswith("square") and "J2=0.0" in lab:
                sq = r
            if "error" in c:
                (timeout if "timeout" in c["error"] else other).append(dim)
                continue
            s3 = c["statements"].get("S3.completeness", {})
            if s3.get("status") == "CERTIFIED":
                continue
            summ = s3.get("summary", "")
            if "estimated" in summ:
                refused.append(dim)
            elif "MemoryError" in summ or "memory" in summ.lower():
                alloc.append(dim)
            else:
                other.append(dim)

        def dims(xs):
            xs = [thin(x) for x in sorted(set(xs))]
            return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]

        parts = []
        if refused:
            parts.append(
                f"at dimension{'s' if len(set(refused)) > 1 else ''} {dims(refused)} S3 was not attempted, "
                "because the predicted memory of the factorization exceeded the cap"
            )
        if alloc:
            parts.append(
                f"at dimension{'s' if len(set(alloc)) > 1 else ''} {dims(alloc)} an allocation of the "
                "factorization failed"
            )
        if timeout:
            parts.append(
                f"at dimension{'s' if len(set(timeout)) > 1 else ''} {dims(timeout)} the certifier reached "
                f"the {e2['settings']['certifier_timeout_s']}~s limit"
            )
        if other:
            parts.append(
                f"at dimension{'s' if len(set(other)) > 1 else ''} {dims(other)} S3 was not certified for "
                "another recorded reason"
            )
        mom = [(r["certifier"]["statements"]["S1.model_fidelity"], r["producer"]["dim"]) for r in e2["rows"]
               if " k0 " in r["label"] and "statements" in r["certifier"]]
        done = [(s["seconds"], d) for s, d in mom if s["status"] == "CERTIFIED"]
        not_done = [d for s, d in mom if s["status"] == "NOT_CHECKED"]
        if done:
            macro("CSoneMomentumMax", f"{max(done)[0]:.1f}", "E2 momentum blocks: largest time of a certified S1")
            macro("CSoneMomentumMaxDim", thin(max(done)[1]), "E2 momentum blocks: dimension of that point")
        check(not_done == [112720], "E2: S1 is NOT_CHECKED for the momentum block of dimension 112,720 only")
        sent = "; ".join(parts) if parts else "S3 was certified at every point"
        macro("EtwoStops", sent[0].upper() + sent[1:], "E2 rows whose S3 is not CERTIFIED, by recorded reason")
        check(not other, "E2: every point without a certified S3 has a recorded reason of the three named")
        if sq:
            cs = sq["certifier"]
            if "statements" in cs:
                macro(
                    "EtwoSquareSthree",
                    f"{cs['statements']['S3.completeness']['seconds']:.1f}",
                    "E2 square N=16 J2=0.0: S3 seconds",
                )
                macro("EtwoSquareTotal", f"{cs['total']:.1f}", "E2 square N=16 J2=0.0: certifier total seconds")
                if cs.get("maxrss_mb"):
                    macro(
                        "EtwoSquareMiB",
                        thin(math.ceil(cs["maxrss_mb"])),
                        "E2 square N=16 J2=0.0: certifier maxrss_mb, rounded up",
                    )
                check(
                    cs["statements"]["S3.completeness"]["status"] == "CERTIFIED", "E2: S3 of the 4x4 block is certified"
                )

    # ---- E3
    _, e3 = latest(run, "e3_tightness")
    if e3:
        macro("TaCases", str(len(e3["a_tolerance_sweep"])), "E3 a_tolerance_sweep: number of tolerances")
        check(
            all(r.get("n_factorizations") == 1 and r.get("status") == "CERTIFIED" for r in e3["c_gap"]),
            "E3: the shift of S3 sufficed at the first factorization in every case",
        )
    for k in ("TaKTRatioMax", "TbRatioMaxUp"):
        if k in copied:
            try:
                check(float(copied[k][0]) <= 10, f"E3: {k} at most 10 (text: within a factor of ten)")
            except ValueError:
                pass

    # ---- E4 W4 and E7
    _, e4 = latest(run, "e4_workflows")
    _, e7 = latest(run, "e7_exact_benchmarks")

    def label(system):
        s = system
        if "Majumdar" in s:
            return r"Majumdar--Ghosh chain, $N=20$"
        if s.startswith("Heisenberg chain"):
            return r"Heisenberg chain, $N=20$"
        if s.startswith("Heisenberg square"):
            return r"$4\times4$ Heisenberg"
        if s.startswith("J1-J2 square"):
            return r"$4\times4$ $J_1$--$J_2$, $J_2=0.5$"
        return esc(s)

    def block(system):
        return r"$S^z=0$, $k=0$" if "k=0" in system else r"$S^z=0$"

    w4 = {}
    if e4:
        rows = []
        for w in e4["W4"]:
            w4[w["system"]] = w
            rows.append(
                f"{label(w['system'])} & {block(w['system'])}, {thin(w['dim'])} & ${shortest(w['E0'])}$ & "
                f"{directed(w['gap_lower_bound'], 6, 'down', fixed=True)} & {sci(w['radius'], 3, 'up')} \\\\"
            )
        macro("EfourTableRows", " ".join(rows), "E4 W4: system, dim, E0 (claimed), gap_lower_bound (down), radius (up)")
    if e7:
        rows, radii, secs, ratios = [], [], [], []
        mg = None
        for r in e7["E7"]:
            rows.append(
                f"{label(r['system'])} & {block(r['system'])}, {thin(r['block_dim'])} & ${shortest(r['E0'])}$ & "
                f"{sci(r['exact_radius'], 4, 'up')} \\\\"
            )
            radii.append(r["exact_radius"])
            secs.append(r["exact_check_seconds"])
            check(r["status"] == "CERTIFIED", f"E7: {r['system']} is CERTIFIED by S6")
            if r["system"] in w4:
                ratios.append(w4[r["system"]]["radius"] / r["exact_radius"])
            if "Majumdar" in r["system"]:
                mg = r
        macro("EsevenTableRows", " ".join(rows), "E7 E7: system, block_dim, E0 (claimed), exact_radius (up)")
        macro("EsevenRadiusMin", sci(min(radii), 3, "down"), "E7 smallest exact_radius, rounded down")
        macro("EsevenRadiusMax", sci(max(radii), 3, "up"), "E7 largest exact_radius, rounded up")
        if ratios:
            macro(
                "EsevenRatioMin",
                thin(int(directed(min(ratios), 2, "down"))) if min(ratios) >= 10 else directed(min(ratios), 2, "down"),
                "W4 radius over E7 exact radius, smallest, two digits rounded down",
            )
            macro(
                "EsevenRatioMax",
                thin(int(Decimal(directed(max(ratios), 2, "up")))),
                "W4 radius over E7 exact radius, largest, two digits rounded up",
            )
        if mg:
            e0 = Fraction(mg["E0"])
            k = (e0 + Fraction(15, 2)) / Fraction(1, 2**50)
            check(k.denominator == 1, "E7: the Majumdar-Ghosh claimed value is -7.5 plus an integer multiple of 2^-50")
            dist = abs(e0 + Fraction(15, 2))
            macro("EsevenMGk", str(int(k)), "E7 Majumdar-Ghosh E0 = -7.5 + k 2^-50")
            macro("EsevenMGEzero", shortest(mg["E0"]), "E7 Majumdar-Ghosh claimed E0")
            macro("EsevenMGDist", sci(dist, 4, "up"), "E7 |E0 + 7.5|, rounded up")
            macro("EsevenMGRadius", sci(mg["exact_radius"], 4, "down"), "E7 Majumdar-Ghosh exact_radius, rounded down")
            check(dist < Fraction(mg["exact_radius"]), "E7: -7.5 lies inside the exact Majumdar-Ghosh enclosure")

    # ---- E5
    if "EfTrunc" in copied and "EfPtwoFlagTrunc" in copied:
        a5, b5 = copied["EfPtwoFlagTrunc"][0], copied["EfTrunc"][0]
        phrase = f"all {b5}" if a5 == b5 else f"{a5} of the {b5}"
        macro("EfPtwoTruncPhrase", phrase, "E5: P2 flags among incomplete runs")
    if "EfTrunc" in copied and "EfPthreeFailed" in copied:
        check(
            copied["EfTrunc"][0] == copied["EfPthreeFailed"][0] and copied["EfTrunc"][0] not in ("0", ""),
            "E5: some runs were incomplete and S3 FAILED for every incomplete run",
        )
    if "EfCorrectSthree" in copied:
        check("INCONCLUSIVE" in copied["EfCorrectSthree"][0], "E5: S3 is INCONCLUSIVE for the correct runs")

    # ---- E6
    d6, e6 = latest(run, "e6_mutation")
    if e6 and "summary" not in e6:
        # an E6 step that aborted (its unmutated suite failed in the copy, as in the 3.4.0 run) wrote no summary: a
        # failed check names the reason instead of a KeyError
        check(False, "E6 wrote its summary (the record says: " + str(e6.get("_aborted", "no summary")) + ")")
    elif e6:
        macro("MutSites", thin(sum(e6["sites_per_module"].values())), "E6 sites_per_module, summed")
        s = e6["summary"]
        macro("MutScoreExact", repr(s["killed"] / s["n"]), "E6 summary killed / n")
        # kills whose first failing test is the check of the pin table (tests/test_e6_pin_table.py): it compares the
        # source text of the pinned lines, which E6's rewriting of a mutated module changes, not the behaviour
        pin = sum(
            1
            for m in e6.get("mutants", [])
            if m.get("status") == "killed"
            and str(m.get("first_failure") or "").startswith("tests/test_e6_pin_table.py")
        )
        macro("MutKilledPinTable", str(pin), "E6 mutants killed with first_failure in tests/test_e6_pin_table.py")
        cl = os.path.join(d6, "classification.json")
        if os.path.exists(cl):
            with open(cl, encoding="utf-8") as f:
                cat = json.load(f).get("survivor_categories", {})
            phr = []
            order = [
                ("needs inspection", ("{} needs inspection", "{} need inspection")),
                (
                    "rounding allowance",
                    (
                        "{} changes a rounding allowance in a worst-case bound",
                        "{} change a rounding allowance in a worst-case bound",
                    ),
                ),
                (
                    "strict vs non-strict",
                    (
                        "{} exchanges a strict and a non-strict comparison",
                        "{} exchange a strict and a non-strict comparison",
                    ),
                ),
                ("heuristic", ("{} changes a heuristic parameter", "{} change a heuristic parameter")),
                ("no effect", ("{} has no effect on any statement", "{} have no effect on any statement")),
            ]
            used = set()
            for key, fmt in order:
                for name, n in cat.items():
                    if name.startswith(key) or key in name:
                        if n:
                            phr.append(fmt[0 if n == 1 else 1].format(n))
                        used.add(name)
            for name, n in cat.items():
                if name not in used and n:
                    phr.append(f"{n} {'is' if n == 1 else 'are'} classed as {esc(name)}")
            sent = phr[0] if len(phr) == 1 else ", ".join(phr[:-1]) + " and " + phr[-1]
            macro("MutSurvivorClasses", sent, "E6 classification.json survivor_categories (classes assigned by rule)")

    # ---- E8
    _, e8 = latest(run, "e8_symveig_comparison")
    if e8:
        macro("EeightConfigs", str(len(e8["E8"])), "E8 number of configurations")
        macro("EeightDmax", thin(max(r["dim"] for r in e8["E8"])), "E8 largest dimension")
        small = min(r["dim"] for r in e8["E8"])
        q = [r["symveig_median_halfwidth"] / r["certify_median_halfwidth"] for r in e8["E8"] if r["dim"] == small]
        macro("EeightDmin", str(small), "E8 smallest dimension")
        macro("EeightRatioSmallMin", f"{min(q):.2f}", "E8 smallest dimension: median half-width of symveig over ours, min")
        macro("EeightRatioSmallMax", f"{max(q):.2f}", "E8 smallest dimension: median half-width of symveig over ours, max")
        check(all(r["certify_complete"] for r in e8["E8"]), "E8: the enclosure of CERTIFY-ED is complete in every case")

    # ---- E9
    _, e9 = latest(run, "e9_pyrochlore")
    if e9:
        h = e9["spin_half"]
        macro("CrownHalfSectors", str(h["n_sectors"]), "E9 spin_half.n_sectors")
        macro("CrownHalfLargest", thin(h["largest_sector"]), "E9 spin_half.largest_sector")
        macro(
            "CrownHalfExact",
            shortest(h["lower_bound"]),
            "E9 spin_half.lower_bound (exact count, rounded down to binary64)",
        )
        check(
            h.get("no_floating_point_assumption") is True,
            "E9: the reduced crown bound needs no floating-point hypothesis",
        )
        s1 = e9["spin1_printed"]
        E0 = Fraction(s1["E0_ring"])
        rad = Fraction(math.nextafter(s1["E0_radius"], math.inf))
        ups, margins = [], []
        for c1, c3, pub in (("0.053466", "0.082726", "-1.632985"), ("0.0534668", "0.0827261", "-1.6329858")):
            c1, c3, pub = Fraction(c1), Fraction(c3), Fraction(pub)
            c17 = (1 - 2 * c1 - 8 * c3) / 2
            v = -12 * c1 + c17 * (E0 + rad if c17 > 0 else E0 - rad)
            ups.append(v)
            margins.append(pub - v)
        check(
            abs(float(ups[0]) - s1["eigenvalue_upper"]) < 1e-15,
            "E9: the recomputed S = 1 bound of the first reading equals the record",
        )
        macro(
            "CrownOneEigUpper",
            directed(max(ups), 7, "up", fixed=True),
            "E9 spin1_printed: weaker upper bound of the two readings, 7 decimals up",
        )
        macro(
            "CrownOneEigUpperDropped",
            directed(ups[0], 16, "up", fixed=True),
            "E9 spin1_printed.eigenvalue_upper (digits in parentheses dropped), up",
        )
        macro(
            "CrownOneEigUpperAppended",
            directed(ups[1], 16, "up", fixed=True),
            "recomputed from E9 spin1_printed with the digits in parentheses appended, up",
        )
        macro(
            "CrownOneMarginMin",
            sci(min(margins), 4, "down"),
            "smaller margin below the published bound over the two readings, rounded down",
        )
        check(min(margins) > 0, "E9: under both readings the certified eigenvalue lies below the published S = 1 bound")
        land = e9.get("spin1_landscape", {}).get("couplings", {})
        if land:
            macro("CrownOneLandCone", f"{land['c1']:.11g}", "E9 spin1_landscape.couplings.c1")
            macro("CrownOneLandCthree", f"{land['c3']:.11g}", "E9 spin1_landscape.couplings.c3")
            macro("CrownOneClasses", str(len(e9["spin1_landscape"]["classes"])), "E9 spin1_landscape.classes")

    # ---- E10
    _, e10 = latest(run, "e10_aklt")
    if e10:
        lat = e10["lattices"]
        names = [
            ("star", "star"),
            ("cross", "cross"),
            ("decorated_honeycomb", "decorated honeycomb"),
            ("decorated_square", "decorated square"),
        ]
        rows, crit = [], []
        for key, lab in names:
            v = lat[key]
            c = Fraction(v["eta_upper"]) * v["criterion_z"]
            cs = directed(c, 5, "up", fixed=True)
            crit.append(cs)
            rows.append(f"{lab} & {shortest(v['eta_upper'])} & {shortest(v['eta_published'])} & {cs} \\\\")
            check(v["criterion_holds"] is True and c < Fraction(1), f"E10: the criterion holds for {lab}")
        so = (
            Fraction(lat["square_octagon_perp"]["eta_upper"]) * 4 + Fraction(lat["square_octagon_par"]["eta_upper"]) * 2
        )
        sos = directed(so, 5, "up", fixed=True)
        rows.append(
            f"square-octagon, $\\eta_\\parallel$ & {shortest(lat['square_octagon_par']['eta_upper'])} & "
            f"{shortest(lat['square_octagon_par']['eta_published'])} & \\multirow{{2}}{{*}}{{{sos}}} \\\\"
        )
        rows.append(
            f"square-octagon, $\\eta_\\perp$ & {shortest(lat['square_octagon_perp']['eta_upper'])} & "
            f"{shortest(lat['square_octagon_perp']['eta_published'])} & \\\\"
        )
        check(e10["square_octagon"]["criterion_holds"] is True and so < 1, "E10: the square-octagon criterion holds")
        macro(
            "EtenTableRows",
            " ".join(rows),
            "E10 lattices: eta_upper, eta_published, criterion rounded up at 5 decimals",
        )
        macro(
            "EtenCritList",
            ", ".join(crit) + " and " + sos,
            "E10 criterion values rounded up (star, cross, decorated honeycomb, decorated square, square-octagon)",
        )
        macro("EtenSOSum", shortest(e10["square_octagon"]["sum_upper"]), "E10 square_octagon.sum_upper")
        ker = e10.get("kernel", {})
        for key, nm in (
            ("star", "EtenKerStar"),
            ("square_octagon", "EtenKerSO"),
            ("decorated_honeycomb", "EtenKerDecHoney"),
        ):
            if ker.get(key):
                macro(nm, str(ker[key][0]["vbs_rank"]), f"E10 kernel.{key}[0].vbs_rank")
                check(
                    all(x.get("kernel_equals_vbs_range") for x in ker[key]),
                    f"E10: kernel equals the VBS range for {key}",
                )

    # ---- planted-error corpus (not a step of the evidence run: the repository's latest corpus report)
    rep = os.path.join(HERE, os.pardir, "corpus", "results", "certify-ed", "report.json")
    if os.path.exists(rep):
        with open(rep, encoding="utf-8") as f:
            cor = json.load(f)
        sm = cor["summary"]
        cd = datetime.fromisoformat(cor["started_utc"])
        macro(
            "CorpusDate",
            f"{cd.day} {MONTHS[cd.month - 1]} {cd.year}",
            "corpus/results/certify-ed/report.json started_utc",
        )
        macro("CorpusCases", str(len(cor["rows"])), "corpus report rows")
        macro("CorpusPlanted", str(sm["planted"]), "corpus report summary.planted")
        macro("CorpusDetected", str(sm["detected"]), "corpus report summary.detected")
        macro("CorpusRefused", str(sm["detected_by_refusal"]), "corpus report summary.detected_by_refusal")
        macro("CorpusControls", str(sm["controls"]), "corpus report summary.controls")
        classes = sorted(
            {r.get("error_class") for r in cor["rows"] if r.get("error_class") and r.get("error_class") != "correct"}
        )
        macro("CorpusClasses", str(len(classes)), "corpus report rows: distinct classes other than correct")
        check(
            sm["detected"] == sm["planted"] and sm["missed"] == 0 and sm["unsound"] == 0 and sm["silent"] == 0,
            "corpus: every planted case detected, none missed, unsound or silent",
        )
        check(
            sm["false_alarms"] == 0 and sm["controls_clean"] == sm["controls"],
            "corpus: no false alarm, every control clean",
        )
    else:
        print("note: no corpus report at", rep)

    clash = sorted(set(MAC) & set(copied))
    if clash:
        raise SystemExit(f"macro names defined twice: {clash}")
    lines = [
        "% generated by paper/make_paper_numbers.py -- do not edit",
        f"% run: {os.path.basename(run)}; version {MAC.get('RunVersion')}; source hash "
        f"{man.get('source', {}).get('source_hash', '?')}; commit {str(man.get('git_commit', '?'))[:12]}",
        "% copied from the run's paper/numbers.tex and paper/numbers_apps.tex:",
    ]
    for k in sorted(copied):
        v, note = copied[k]
        lines.append(f"\\providecommand{{\\{k}}}{{{v}}}  % {note}")
    lines.append("% computed by this script from the records of the run:")
    for k in sorted(MAC):
        lines.append(f"\\newcommand{{\\{k}}}{{{MAC[k]}}}  % {NOTE[k]}")
    failed = [s for ok, s in CHECKS if not ok]
    lines.append(f"% checks: {len(CHECKS) - len(failed)} of {len(CHECKS)} hold")
    for s in failed:
        lines.append(f"% CHECK FAILED: {s}")
    with open(out_tex, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(
        f"wrote {out_tex}: {len(copied)} copied and {len(MAC)} computed macros; "
        f"checks {len(CHECKS) - len(failed)}/{len(CHECKS)}"
    )
    for s in failed:
        print("CHECK FAILED:", s)
    return 1 if failed else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "numbers_run.tex")))
