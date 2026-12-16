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
   --note appends sentences that read the mismatches (for a run whose result document is not yet written). The file
   also defines \\MutRecheckSurvivorModules, the modules of the survivors of the E6 re-run record that
   paper/numbers_hand.tex names on its line '% Record:'.
4. paper/NUMBERS.md is written: every macro of the text from the three number files, in the order of first use, with its
   line, experiment, value in the cited run and record (the record is the note of the cited run's number file where
   it has one; the experiment, and a record without such a note, are kept from the previous NUMBERS.md).
5. With --build, the PDF is built in paper/ (pdflatex, bibtex, pdflatex twice; --tex-bin puts a TeX bin folder first on
   the PATH) and the log is searched for undefined references and errors.

The exit code is 1 when a check of make_paper_numbers.py fails, when a comparison leaf is a MISMATCH and neither a
result document nor a note reads it, when a hand-kept value of numbers_hand.tex disagrees with the E6 record of the
run or with the re-run record that the file names (HAND CHECK FAILED), when a macro of the text is defined by neither
number file, or when the build fails; every file is written in any case. Only the standard library is used.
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
PIN_TABLE_TEST = "tests/test_e6_pin_table.py"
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


def wrap_macro(name, value, comment=""):
    """The definition of a macro, wrapped at 118 characters, with a comment after the closing brace when it fits."""
    words, lines, cur = ("\\newcommand{\\" + name + "}{" + value + "}").split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > 118:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}" if cur else w
    lines.append(cur)
    if comment:
        if len(lines[-1]) + 4 + len(comment) <= 120:
            lines[-1] += "  % " + comment
        else:
            lines.append("% " + comment)
    return "\n".join(lines)


def write_manual(s, args, extra=()):
    """numbers_manual.tex: the sentence on the previous runs and the EXTRA macros, (name, value, source, comment)."""
    src = (
        f"\\PrevRunComparison: experiments/compare_runs.py of {os.path.basename(args.prev)} against "
        f"{os.path.basename(args.run)}"
    )
    src += f", and of {os.path.basename(args.prev_e6)} for E6." if args.prev_e6 else "."
    if args.note:
        src += " The last sentences of the macro are the reading of the mismatches given with --note."
    for name, _value, source, _comment in extra:
        src += f" \\{name}: {source}."
    head = [
        "% Values of the paper that no evidence run writes. Written by paper/regenerate_numbers.py; do not edit them",
        "% by hand, rerun it when the cited run changes (NUMBERS.md lists these macros with the generated ones).",
        "%",
    ] + ["% " + x for x in textwrap.wrap(src, 118, break_long_words=False, break_on_hyphens=False)]
    body = [wrap_macro("PrevRunComparison", s)] + [wrap_macro(n, v, c) for n, v, _src, c in extra]
    with open(NUMBERS_MANUAL, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(head) + "\n" + "\n".join(body) + "\n")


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
    hand_text = open(NUMBERS_HAND, encoding="utf-8").read() if os.path.exists(NUMBERS_HAND) else ""
    rec_path = hand_record(hand_text)[0] or "none"
    checks = re.search(r"% checks: (\d+) of (\d+) hold", nr_text)
    failed = re.findall(r"% CHECK FAILED: (.*)", nr_text)
    rows, undefined = [], []
    for name in sorted(first, key=lambda k: (first[k], k)):
        if name in man_m and name != "PrevRunComparison":
            value, note = plain(man_m[name][0]), "numbers_manual.tex (regenerate_numbers.py): " + man_m[name][1]
            rows.append(f"| `\\{name}` | {first[name]} | E6 re-run | {value} | {note} |")
            continue
        if name in man_m:
            value, c = "(sentence)", man_m[name][1]
            note, exp = ("numbers_manual.tex (regenerate_numbers.py): " + c) if c else "", "comparison"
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
        record = note.replace("|", "\\|") if note else o.get("record", "")
        rows.append(f"| `\\{name}` | {first[name]} | {o.get('experiment', exp)} | {value} | {record} |")
    head = f"""# Numbers of the combined paper that come from an evidence run

The paper `certify_ed_paper.tex` reads every number of the cited evidence run from `numbers_run.tex`, which
`make_paper_numbers.py` writes from the run directory, and the comparison of the cited run with the previous runs from
`numbers_manual.tex`, which also names the modules of the survivors of the E6 re-run record. This file and both number
files are written by one command:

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
from the run directory: the counts of the E6 re-run without the check of the pin table, whose record (`{rec_path}`,
named in the file) was made after the tag. They are typed by hand, and the command checks them against the E6 record of
the cited run and against the re-run record: its commit, its mutants, its counts and its survivors. The table below
lists every macro the text uses, in the order of first use: its line in the source, the experiment it comes from, its
value in the committed file and its record.

This file was written from the {version} run `results/{os.path.basename(run)}`
(source hash {man.get("source", {}).get("source_hash", "?")}, commit {str(man.get("git_commit", "?"))[:12]});
checks: {checks.group(1) + " of " + checks.group(2) + " hold" if checks else "not recorded"}.
"""
    parts = head.split("\n\n")
    for k, p in enumerate(parts):
        if p.startswith("`make_paper_numbers.py` copies"):
            parts[k] = textwrap.fill(" ".join(p.split()), 120, break_long_words=False, break_on_hyphens=False)
    head = "\n\n".join(parts)
    if hand:
        bad = [st for st, ok in hand if not ok]
        head += (
            f"\nHand-kept values of `numbers_hand.tex`: {len(hand) - len(bad)} of {len(hand)} checks against the E6 "
            "record of the run and the re-run record hold.\n"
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
E6 score (E6 aborted before its first mutant) and no row. Third, the corpus numbers come from the corpus report in the
repository, which `python corpus/run_corpus.py` rewrites; the corpus is not a step of the evidence run.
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
        r = {n: int(run_m[n][0].replace("\\,", "")) for n in ("MutN", "MutKilled", "MutKilledPinTable")}
        run_, kill, surv, tout = (int(h[n]) for n in names[:4])
        bk, bs = int(h["MutBehaviourKilled"]), int(h["MutBehaviourSurvived"])
    except (KeyError, ValueError) as e:
        return [(f"the hand-kept E6 values can be read with the run macros ({e})", False)]
    return [
        ("the re-run covers the kills by the pin-table check", run_ == r["MutKilledPinTable"]),
        ("the re-run counts add up", kill + surv + tout == run_),
        (
            "behavioural kills = recorded kills - pin-table kills + re-run kills + re-run time-outs "
            "(E6 counts a time-out as killed)",
            bk == r["MutKilled"] - r["MutKilledPinTable"] + kill + tout,
        ),
        ("behavioural survivors = mutants - behavioural kills", bs == r["MutN"] - bk),
        ("behavioural score = behavioural kills / mutants", h["MutBehaviourScore"] == repr(bk / r["MutN"])),
    ]


def hand_record(hand_text):
    """The re-run record named in numbers_hand.tex (`% Record: PATH`) and its survivors (`% Survivors: m.py:L ...`)."""
    rec = re.search(r"^% Record: (\S+)\s*$", hand_text, re.M)
    surv = " ".join(re.findall(r"^% Survivors: (.*)$", hand_text, re.M)).split()
    return (rec.group(1) if rec else None), surv


def check_record(run, hand_m, hand_text, root=ROOT):
    """Checks of the hand-kept E6 re-run values against the re-run record they name: (statement, holds)."""
    path, surv = hand_record(hand_text)
    if not path:
        return []
    full = os.path.join(root, path)
    if not os.path.exists(full):
        return [(f"the re-run record {path} is in the repository", False)]
    try:
        rec = json.load(open(full, encoding="utf-8"))
        h = {
            n: int(hand_m[n][0])
            for n in ("MutRecheckRun", "MutRecheckKilled", "MutRecheckSurvived", "MutRecheckTimeouts")
        }
        e6 = [d for d in sorted(os.listdir(run)) if d.startswith("e6_mutation_")]
        mutants = json.load(open(os.path.join(run, e6[-1], "data.json"), encoding="utf-8"))["mutants"]
    except (OSError, KeyError, ValueError, IndexError, TypeError) as e:
        return [(f"the re-run record {path} and the E6 record of the run can be read ({e})", False)]
    man = manifest(run)
    prov = rec.get("provenance", {})
    results = rec.get("results", [])
    key = lambda x: (x.get("module"), x.get("site"), x.get("line"), x.get("mutation"))  # noqa: E731
    pinned = {key(x) for x in mutants if PIN_TABLE_TEST in (x.get("first_failure") or "")}
    status = [x.get("status") for x in results]
    alive = sorted(f"{x.get('module')}:{x.get('line')}" for x in results if x.get("status") == "survived")
    return [
        (
            "the re-run record names the commit and source hash of the run",
            prov.get("git_commit") == man.get("git_commit")
            and prov.get("source_hash") == man.get("source", {}).get("source_hash"),
        ),
        (
            "the re-run record holds the kills of the run first detected by the pin-table check",
            {key(x) for x in results} == pinned,
        ),
        (
            "killed, survived and time-outs of the re-run record are those of numbers_hand.tex",
            (rec.get("killed"), rec.get("survived"), rec.get("timeouts"), len(results))
            == (h["MutRecheckKilled"], h["MutRecheckSurvived"], h["MutRecheckTimeouts"], h["MutRecheckRun"]),
        ),
        (
            "the statuses of the re-run mutants give the counts of the record",
            (status.count("killed"), status.count("survived"), status.count("timeout"))
            == (rec.get("killed"), rec.get("survived"), rec.get("timeouts")),
        ),
        ("the survivors listed in numbers_hand.tex are those of the re-run record", sorted(surv) == alive),
        (
            "every kill of the re-run names a first failing test outside the pin-table file",
            all(
                x.get("first_failure") and PIN_TABLE_TEST not in x["first_failure"]
                for x in results
                if x.get("status") == "killed"
            ),
        ),
    ] + (
        [
            (
                "the repetition of the re-run gave the same status for every mutant and the same counts",
                rep.get("same_status_for_all") is True
                and (rep.get("killed"), rep.get("survived"), rep.get("timeouts"))
                == (rec.get("killed"), rec.get("survived"), rec.get("timeouts")),
            )
        ]
        if (rep := rec.get("repeated")) is not None
        else []
    )


def survivor_modules(record):
    """The modules of the survivors of a re-run record in words: 'five in fp.py, ... and one each in a.py and b.py'."""
    n = {}
    for x in record.get("results", []):
        if x.get("status") == "survived":
            n[x["module"]] = n.get(x["module"], 0) + 1
    groups = []
    for c in sorted(set(n.values()), reverse=True):
        mods = [f"\\code{{{esc(m)}}}" for m in sorted(m for m in n if n[m] == c)]
        word = WORDS[c] if c < len(WORDS) else str(c)
        where_ = mods[0] if len(mods) == 1 else ", ".join(mods[:-1]) + " and " + mods[-1]
        groups.append(f"{word} {'each ' if len(mods) > 1 else ''}in {where_}")
    return groups[0] if len(groups) == 1 else ", ".join(groups[:-1]) + " and " + groups[-1]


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
    extra = []
    hand_text = open(NUMBERS_HAND, encoding="utf-8").read() if os.path.exists(NUMBERS_HAND) else ""
    rec_path = hand_record(hand_text)[0]
    if rec_path and os.path.exists(os.path.join(ROOT, rec_path)):
        rec = json.load(open(os.path.join(ROOT, rec_path), encoding="utf-8"))
        extra.append(
            (
                "MutRecheckSurvivorModules",
                survivor_modules(rec),
                f"the modules of the survivors of {rec_path}",
                "E6 re-run: modules of its survivors",
            )
        )
    write_manual(s, args, extra)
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
    hand_m = parse_macros(NUMBERS_HAND)
    hand_text = open(NUMBERS_HAND, encoding="utf-8").read() if os.path.exists(NUMBERS_HAND) else ""
    hand = check_hand(parse_macros(NUMBERS_RUN), hand_m) + check_record(args.run, hand_m, hand_text)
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
