"""Regenerate every run-dependent file of the combined paper from one evidence run, in one command.

usage: python paper/regenerate_numbers.py RUN_DIR --prev PREV_RUN [--prev-e6 PREV_E6_RUN] [--result-doc PATH]
                                          [--note TEXT] [--work DIR] [--build] [--tex-bin DIR]

1. paper/make_paper_numbers.py RUN_DIR writes paper/numbers_run.tex (its CHECK FAILED lines are passed on).
2. experiments/compare_runs.py compares PREV_RUN with RUN_DIR, and, when PREV_E6_RUN is given, PREV_E6_RUN with
   RUN_DIR; the E6 record is then taken from the second comparison and every other record from the first (for a
   previous run whose E6 aborted, such as run_full_20261215 of 3.4.0). The CSV files go to DIR (default: a folder
   <RUN_DIR>_paper beside the run).
3. paper/numbers_manual.tex is written with the sentence \\PrevRunComparison from the counts of the comparison;
   --result-doc names the result document of the run that reads each difference, and the sentence then cites it;
   --note appends sentences that read the mismatches (for a run whose result document is not yet written).
4. paper/NUMBERS.md is written: every macro of the text from the two number files, in the order of first use, with its
   line, experiment, value in the cited run and record (experiment and record are kept from the previous NUMBERS.md).
5. With --build, the PDF is built in paper/ (pdflatex, bibtex, pdflatex twice; --tex-bin puts a TeX bin folder first on
   the PATH) and the log is searched for undefined references and errors.

The exit code is 1 when a check of make_paper_numbers.py fails, when a comparison leaf is a MISMATCH and neither a
result document nor a note reads it, when a macro of the text is defined by neither number file, or when the build
fails; every file is written in any case. Only the standard library is used.
"""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TEX = os.path.join(HERE, "certify_ed_paper.tex")
NUMBERS_RUN = os.path.join(HERE, "numbers_run.tex")
NUMBERS_MANUAL = os.path.join(HERE, "numbers_manual.tex")
NUMBERS_HAND = os.path.join(HERE, "numbers_hand.tex")
NUMBERS_MD = os.path.join(HERE, "NUMBERS.md")
WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]


def thin(n):
    return f"{int(n):,}".replace(",", "\\,")


def count(n, noun, plural=None):
    plural = plural or noun + "s"
    if n < len(WORDS):
        return f"{WORDS[n]} {noun if n == 1 else plural}"
    return f"{thin(n)} {plural}"


def esc(s):
    return str(s).replace("_", "\\_")


def manifest(run):
    with open(os.path.join(run, "manifest.json"), encoding="utf-8") as f:
        return json.load(f)


def exp_key(e):
    m = re.fullmatch(r"e(\d+)", e)
    return int(m.group(1)) if m else 99


def exp_list(exps):
    """'E0 to E5 and E7 to E10' for the experiments e0..e5, e7..e10."""
    nums = sorted(exp_key(e) for e in exps)
    runs, start, prev = [], None, None
    for n in nums:
        if start is None:
            start = prev = n
        elif n == prev + 1:
            prev = n
        else:
            runs.append((start, prev))
            start = prev = n
    if start is not None:
        runs.append((start, prev))
    parts = [f"E{a}" if a == b else (f"E{a} and E{b}" if b == a + 1 else f"E{a} to E{b}") for a, b in runs]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def compare(prev, run, out_csv):
    cmd = [sys.executable, os.path.join(ROOT, "experiments", "compare_runs.py"), prev, run, out_csv]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if not os.path.exists(out_csv):
        raise SystemExit(f"compare_runs.py wrote no CSV:\n{r.stdout}\n{r.stderr}")
    with open(out_csv, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def tally(rows):
    n = len(rows)
    mis = [r for r in rows if r["class"] == "MISMATCH"]
    miss = [r for r in rows if r["class"] == "missing"]
    status = [r for r in rows if "status" in r["path"].lower()]
    differ = [r for r in status if r["class"] != "same"]
    return {
        "leaves": n,
        "mismatch": len(mis),
        "missing": len(miss),
        "mismatch_in": sorted({r["experiment"] for r in mis}, key=exp_key),
        "missing_in": sorted({r["experiment"] for r in miss}, key=exp_key),
        "status": len(status),
        "status_differ": len(differ),
    }


def where(exps):
    return f" (in {exp_list(exps)})" if exps else ""


def sentence(run, prev, prev_e6, rows, rows_e6, result_doc, note=None):
    """The sentence \\PrevRunComparison and the counts behind it."""
    mp = manifest(prev)
    pv = mp.get("environment", {}).get("certify_ed", "?")
    e6_prev = mp.get("steps", {}).get("E6", {}).get("status")
    if prev_e6:
        rows = [r for r in rows if r["experiment"] != "e6"]
        rows_e6 = [r for r in rows_e6 if r["experiment"] == "e6"]
    t = tally(rows)
    exps = sorted({r["experiment"] for r in rows}, key=exp_key)
    none = "none" if not t["mismatch"] else thin(t["mismatch"])
    s = (
        f"Against the previous evidence run, of version {pv} (\\code{{{esc(os.path.basename(prev))}}}), the comparison "
        f"script (\\code{{experiments/compare\\_runs.py}}) classed {none} of the {thin(t['leaves'])} leaves of the "
        f"records of {exp_list(exps)} as a mismatch{where(t['mismatch_in'])} and found "
        f"{count(t['missing'], 'leaf', 'leaves')} missing{where(t['missing_in'])}"
    )
    t6 = None
    if prev_e6:
        m6 = manifest(prev_e6)
        pv6 = m6.get("environment", {}).get("certify_ed", "?")
        t6 = tally(rows_e6)
        none6 = "none" if not t6["mismatch"] else thin(t6["mismatch"])
        since = "since E6 aborted in that run, " if e6_prev and e6_prev != "ok" else ""
        s += (
            f"; {since}the E6 record was compared with that of the {pv6} run "
            f"(\\code{{{esc(os.path.basename(prev_e6))}}}), with {none6} of its {thin(t6['leaves'])} leaves a mismatch "
            f"and {count(t6['missing'], 'leaf', 'leaves')} missing"
        )
    s += "."
    scope = "Outside E6, " if prev_e6 else ""
    if t["status_differ"]:
        n, d = t["status"], t["status_differ"]
        s += (
            f" {scope}of the {count(n, 'status leaf', 'status leaves')} of the two runs, "
            f"{count(d, 'differs', 'differ')}."
        )
    else:
        s += f" {scope}every status leaf of the two runs is the same ({count(t['status'], 'leaf', 'leaves')})."
    s = s.replace(". every", ". Every").replace(". of the", ". Of the")
    if note:
        s += " " + " ".join(note.split())
    if result_doc:
        s += f" The result document of the run reads each difference (\\code{{{esc(result_doc)}}})."
    return s, t, t6


def write_manual(s, args):
    src = (
        f"\\PrevRunComparison: experiments/compare_runs.py of {os.path.basename(args.prev)} against "
        f"{os.path.basename(args.run)}"
    )
    src += f", and of {os.path.basename(args.prev_e6)} for E6." if args.prev_e6 else "."
    if args.note:
        src += " The last sentences of the macro are the reading of the mismatches given with --note."
    head = [
        "% Values of the paper that no evidence run writes. Written by paper/regenerate_numbers.py; do not edit them",
        "% by hand, rerun it when the cited run changes (NUMBERS.md lists these macros with the generated ones).",
        "%",
    ] + ["% " + x for x in textwrap.wrap(src, 118, break_long_words=False, break_on_hyphens=False)]
    words, lines, cur = ("\\newcommand{\\PrevRunComparison}{" + s + "}").split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > 118:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}" if cur else w
    lines.append(cur)
    body = "\n".join(lines)
    with open(NUMBERS_MANUAL, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(head) + "\n" + body + "\n")


def parse_macros(path):
    out = {}
    if not os.path.exists(path):
        return out
    text = open(path, encoding="utf-8").read()
    for m in re.finditer(r"\\(?:new|provide)command\{\\([A-Za-z]+)\}\{", text):
        i, depth = m.end(), 1
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        eol = text.find("\n", i)
        comment = text[i : eol if eol >= 0 else len(text)].strip()
        out[m.group(1)] = (text[m.end() : i - 1], comment.lstrip("% ").strip())
    return out


def strip_cmd(s, cmd):
    while True:
        k = s.find("\\" + cmd + "{")
        if k < 0:
            return s
        i, depth = k + len(cmd) + 2, 1
        while i < len(s) and depth:
            depth += {"{": 1, "}": -1}.get(s[i], 0)
            i += 1
        s = s[:k] + s[k + len(cmd) + 2 : i - 1] + s[i:]


def plain(v):
    """The value of a macro as text for the table."""
    s = " ".join(v.split())
    for cmd in ("ensuremath", "code", "st", "status", "textsf", "texttt", "emph"):
        s = strip_cmd(s, cmd)
    s = re.sub(r"([-\d.]+)\\times ?10\^\{?(-?\d+)\}?", r"\1e\2", s)
    s = s.replace("\\,", ",").replace("\\_", "_").replace("~", " ").replace("{}", "")
    if len(s) > 60 or "\\" in s:
        return f"(text of {len(s)} characters)"
    return s.replace("|", "\\|")


def old_table():
    rows = {}
    if not os.path.exists(NUMBERS_MD):
        return rows
    for line in open(NUMBERS_MD, encoding="utf-8"):
        m = re.match(r"\| `\\([A-Za-z]+)` \|(.*)\|\s*$", line)
        if m:
            cells = [c.strip() for c in m.group(2).split(" | ")]
            rows[m.group(1)] = {"experiment": cells[1], "record": cells[-1]}
    return rows


def experiment_of(note):
    m = re.match(r"(E\d+)\b", note)
    if m:
        return m.group(1)
    if note.startswith("manifest"):
        return "run (manifest)"
    if note.startswith("corpus"):
        return "corpus"
    return "run"


def write_numbers_md(run, nr_text, args, t, t6, hand=()):
    run_m, man_m, hand_m = parse_macros(NUMBERS_RUN), parse_macros(NUMBERS_MANUAL), parse_macros(NUMBERS_HAND)
    tex = open(TEX, encoding="utf-8").read().split("\n")
    first = {}
    old = old_table()
    known = set(run_m) | set(man_m) | set(hand_m)
    for name in list(run_m) + list(man_m) + list(hand_m) + [k for k in old if k not in known]:
        pat = re.compile(r"\\" + name + r"(?![A-Za-z])")
        for i, line in enumerate(tex):
            if not line.lstrip().startswith("%") and pat.search(line):
                first[name] = i + 1
                break
    man = manifest(run)
    version = man.get("environment", {}).get("certify_ed", "?")
    checks = re.search(r"% checks: (\d+) of (\d+) hold", nr_text)
    failed = re.findall(r"% CHECK FAILED: (.*)", nr_text)
    rows, undefined = [], []
    for name in sorted(first, key=lambda k: (first[k], k)):
        if name in man_m:
            value, note = "(sentence)", "numbers_manual.tex (regenerate_numbers.py): " + man_m[name][1]
            exp = "comparison"
        elif name in hand_m:
            value, note = plain(hand_m[name][0]), "numbers_hand.tex (by hand): " + hand_m[name][1]
            exp = "E6 re-run" if name.startswith("Mut") else "by hand"
            rows.append(f"| `\\{name}` | {first[name]} | {exp} | {value} | {note} |")
            continue
        elif name not in run_m:
            value, note, exp = "(NOT DEFINED)", "", "?"
            undefined.append(name)
        else:
            value, note = plain(run_m[name][0]), run_m[name][1]
            exp = experiment_of(note)
        o = old.get(name, {})
        rows.append(f"| `\\{name}` | {first[name]} | {o.get('experiment', exp)} | {value} | {o.get('record', note)} |")
    head = f"""# Numbers of the combined paper that come from an evidence run

The paper `certify_ed_paper.tex` reads every number of the cited evidence run from `numbers_run.tex`, which
`make_paper_numbers.py` writes from the run directory, and the comparison of the cited run with the previous runs from
`numbers_manual.tex`. This file and both number files are written by one command:

```
python paper/regenerate_numbers.py results/run_full_<date> --prev <previous run> [--prev-e6 <run for E6>] [--build]
```

`make_paper_numbers.py` copies the macros of the run's `paper/numbers.tex` and `paper/numbers_apps.tex` (written by
`experiments/make_numbers.py` and `experiments/make_numbers_apps.py` in the run), computes the others from the run's
`data.json` records, `classification.json` and `manifest.json`, and from the repository's latest corpus report
`corpus/results/certify-ed/report.json`, and checks statements of the text against the records. A failed check is
printed as `CHECK FAILED` and written as a comment into `numbers_run.tex`; the sentence it names must then be reworded
by hand. `regenerate_numbers.py` then compares the previous run with the cited run (`experiments/compare_runs.py`) and
writes the sentence `\\PrevRunComparison` of `numbers_manual.tex` from the counts; a previous run whose E6 aborted is
replaced for E6 by the run named with `--prev-e6`. `numbers_hand.tex` holds the values that the generator cannot read
from the run: the counts of the E6 re-run without the check of the pin table, whose record
(`docs/results/e6_recheck_pin_20261216.json`) is on the post-release branch. They are typed by hand with a pointer to
that record, and the command checks that they agree with the E6 record of the cited run. The table below lists every
macro the text uses, in the order of first use: its line in the source, the experiment it comes from, its value in the
committed file and its record.

This file was written from the {version} run `results/{os.path.basename(run)}`
(source hash {man.get("source", {}).get("source_hash", "?")}, commit {str(man.get("git_commit", "?"))[:12]});
checks: {checks.group(1) + " of " + checks.group(2) + " hold" if checks else "not recorded"}.
"""
    if hand:
        bad = [st for st, ok in hand if not ok]
        head += (
            f"\nHand-kept values of `numbers_hand.tex`: {len(hand) - len(bad)} of {len(hand)} checks against the E6 "
            "record of the run hold.\n"
        )
        head += "".join(f"- failed: {st}\n" for st in bad)
    if undefined:
        msg = "Macros of the text that neither number file defines: " + ", ".join(undefined) + "."
        head += "\n" + "\n".join(textwrap.wrap(msg, 120, break_long_words=False, break_on_hyphens=False)) + "\n"
    if failed:
        head += "\nChecks that failed (reword the sentence each names):\n\n"
        head += "\n".join(f"- {s}" for s in failed) + "\n"
    comp = (
        f"Comparison: {os.path.basename(args.prev)} against {os.path.basename(run)}, {t['mismatch']} MISMATCH and "
        f"{t['missing']} missing leaves of {t['leaves']}"
    )
    if t6:
        comp += (
            f"; E6 from {os.path.basename(args.prev_e6)}, {t6['mismatch']} MISMATCH and {t6['missing']} "
            "missing of "
            f"{t6['leaves']}"
        )
    comp += " (CSV files in the work folder of the command)."
    head += "\n" + "\n".join(textwrap.wrap(comp, 120, break_long_words=False, break_on_hyphens=False)) + "\n"
    head += """
Besides these macros, three things depend on the run and are not generated. First, the data figures
(`fig_failure_matrix`, `fig_corpus_detection`, `fig_crown_sectors`, `fig_aklt_eta`) were drawn from the 3.1.0 run and
the corpus run of 29 October 2026; their captions say so, and `make_paper_numbers.py` checks that the E1 outcomes of the
cited run are those of the figure. They can be redrawn from the cited run with `experiments/figures/*.py`. Second, the
static row of Table `tab:e6` for the 3.3.0 run is printed only when the cited run is not 3.3.0; the run of 3.4.0 has no
E6 record and no row. Third, the corpus numbers come from the corpus report in the repository, which
`python corpus/run_corpus.py` rewrites; the corpus is not a step of the evidence run.
"""
    table = [f"| macro | line | experiment | value ({version} run) | record |", "|---|---|---|---|---|"] + rows
    with open(NUMBERS_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write(head + "\n" + "\n".join(table) + "\n")
    return undefined


def check_hand(run_m, hand_m):
    """Checks of the hand-kept E6 re-run counts against the E6 record of the cited run: (statement, holds)."""
    names = (
        "MutRecheckRun",
        "MutRecheckKilled",
        "MutRecheckSurvived",
        "MutRecheckTimeouts",
        "MutBehaviourKilled",
        "MutBehaviourSurvived",
        "MutBehaviourScore",
    )
    if not all(n in hand_m for n in names):
        return []
    try:
        h = {n: hand_m[n][0].replace("\\,", "") for n in names}
        r = {n: int(run_m[n][0].replace("\\,", "")) for n in ("MutN", "MutKilled", "MutKilledPinTable", "MutTimeouts")}
        run_, kill, surv, tout = (int(h[n]) for n in names[:4])
        bk, bs = int(h["MutBehaviourKilled"]), int(h["MutBehaviourSurvived"])
    except (KeyError, ValueError) as e:
        return [(f"the hand-kept E6 values can be read with the run macros ({e})", False)]
    return [
        ("the re-run covers the kills by the pin-table check", run_ == r["MutKilledPinTable"]),
        ("the re-run counts add up", kill + surv + tout == run_),
        (
            "behavioural kills = recorded kills - pin-table kills + re-run kills",
            bk == r["MutKilled"] - r["MutKilledPinTable"] + kill,
        ),
        (
            "behavioural survivors = mutants - behavioural kills - time-outs",
            bs == r["MutN"] - bk - r["MutTimeouts"] - tout,
        ),
        ("behavioural score = behavioural kills / mutants", h["MutBehaviourScore"] == repr(bk / r["MutN"])),
    ]


def build(tex_bin):
    env = dict(os.environ)
    if tex_bin:
        env["PATH"] = tex_bin + os.pathsep + env.get("PATH", "")
    steps = [
        ["pdflatex", "-interaction=nonstopmode", "certify_ed_paper"],
        ["bibtex", "certify_ed_paper"],
        ["pdflatex", "-interaction=nonstopmode", "certify_ed_paper"],
        ["pdflatex", "-interaction=nonstopmode", "certify_ed_paper"],
    ]
    for cmd in steps:
        r = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"BUILD FAILED at {' '.join(cmd)} (exit {r.returncode}); see paper/certify_ed_paper.log")
            return False
    log = open(os.path.join(HERE, "certify_ed_paper.log"), encoding="latin-1").read()
    bad = re.findall(r"^(?:LaTeX Warning: (?:Reference|Citation).*undefined.*|! .*)$", log, re.M)
    for b in bad:
        print("BUILD WARNING:", b)
    pages = re.search(r"Output written on certify_ed_paper.pdf \((\d+) pages", log)
    print(f"built paper/certify_ed_paper.pdf ({pages.group(1) if pages else '?'} pages)")
    return not bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run")
    ap.add_argument("--prev", required=True)
    ap.add_argument("--prev-e6")
    ap.add_argument("--result-doc")
    ap.add_argument("--note", help="LaTeX sentences appended to the comparison sentence: the reading of its mismatches")
    ap.add_argument("--work")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--tex-bin")
    args = ap.parse_args(argv)
    args.run, args.prev = os.path.abspath(args.run), os.path.abspath(args.prev)
    args.prev_e6 = os.path.abspath(args.prev_e6) if args.prev_e6 else None
    if args.result_doc and not os.path.exists(os.path.join(ROOT, args.result_doc)):
        raise SystemExit(f"no result document {args.result_doc} in the repository")
    work = os.path.abspath(args.work or args.run.rstrip("/\\") + "_paper")
    os.makedirs(work, exist_ok=True)
    rc = 0

    r = subprocess.run(
        [sys.executable, os.path.join(HERE, "make_paper_numbers.py"), args.run, NUMBERS_RUN],
        capture_output=True,
        text=True,
    )
    print(r.stdout.strip())
    if r.returncode != 0:
        print(r.stderr.strip()[-2000:])
        rc = 1
    nr_text = open(NUMBERS_RUN, encoding="utf-8").read()

    rows = compare(args.prev, args.run, os.path.join(work, f"compare_{os.path.basename(args.prev)}.csv"))
    rows_e6 = (
        compare(args.prev_e6, args.run, os.path.join(work, f"compare_{os.path.basename(args.prev_e6)}.csv"))
        if args.prev_e6
        else []
    )
    s, t, t6 = sentence(args.run, args.prev, args.prev_e6, rows, rows_e6, args.result_doc, args.note)
    write_manual(s, args)
    print(
        "wrote",
        NUMBERS_MANUAL,
        f"(MISMATCH {t['mismatch']}, missing {t['missing']} of {t['leaves']}"
        + (f"; E6: MISMATCH {t6['mismatch']}, missing {t6['missing']} of {t6['leaves']})" if t6 else ")"),
    )
    if (t["mismatch"] or (t6 and t6["mismatch"])) and not (args.result_doc or args.note):
        print(
            "NOTE: the comparison has MISMATCH leaves; read them in the CSV files of",
            work,
            "and name the result document that reads them with --result-doc",
        )
        rc = 1
    hand = check_hand(parse_macros(NUMBERS_RUN), parse_macros(NUMBERS_HAND))
    for statement, holds in hand:
        if not holds:
            print("HAND CHECK FAILED:", statement)
            rc = 1
    undefined = write_numbers_md(args.run, nr_text, args, t, t6, hand)
    print("wrote", NUMBERS_MD)
    for name in undefined:
        print("MACRO NOT DEFINED by the number files:", name)
        rc = 1
    if args.build and not build(args.tex_bin):
        rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
