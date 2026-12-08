"""Check that pinning tests kill their mutants (3.2.2, roadmap N-02; extended for the E6 verdicts).

For each (module, site index) the mutant of e6_mutation.apply_mutation is written into a scratch copy of certify_ed,
and the entry's test files run against that copy. The expected mutation and line are compared with the recorded
ones first, so a site index that no longer points at the recorded node is reported as 'site moved', not run.

The default table PINNED lists, at the head of branch fix/e6-verdicts, every mutant whose survivor received the verdict
'test gap' or 'soundness-relevant' in docs/results/E6_verdicts.md (and the benign and rule-classified survivors that
have tests), with the site the survivor's change has in the current code, the test files that pin it, and the runs
and lines of the survivor.
--set 3.2 runs the table of 3.2.2 instead: the eight survivors of the 3.2 sample at their site indices in
v3.2.0 (they report 'site moved' at later commits). The copies are made in CERTIFY_ED_E6_COPY_DIR when it is set.

usage: python experiments/e6_pin_check.py [--set head|3.2] [--tests FILE ...] [--out e6_pin_check.json]
The record (JSON) holds the outcome per mutant and the source and test fingerprints of the tree (provenance).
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

# (module, site index, mutation, line at the head of fix/e6-verdicts, test files, survivors as run:line)
PINNED = [
    ("construct.py", 41, "constant 0->1", 222, (V,), "3.2.1:220 3.2.3:220 3.3.0:222"),
    ("construct.py", 96, "constant 1->2", 140, (V,), "3.2.1:139 3.2.3:139 3.3.0:140"),
    ("certify.py", 42, "And->Or", 700, (V,), "3.2.1:640"),
    ("certify.py", 194, "Eq->NotEq", 700, (V,), "3.2.3:650"),
    ("checker.py", 498, "Add->Sub", 553, (P,), "3.2.1:535"),
    ("checker.py", 168, "constant 0->1", 236, (V,), "3.2.1:234"),
    ("certify.py", 478, "Mult->Div", 577, (V,), "3.2.1:519"),
    ("sectors.py", 1, "Or->And", 62, (P,), "3.2.1:57"),
    ("certify.py", 602, "constant 0->1", 551, (V,), "3.2.1:493"),
    ("sectors.py", 16, "drop Not", 196, (V,), "3.2.1:179"),
    ("checker.py", 295, "constant 4->5", 461, (V,), "3.2.1:443"),
    ("sectors.py", 68, "Mult->Div", 137, (V,), "3.2.1:120"),
    ("exact_sectors.py", 27, "FloorDiv->Mult", 203, (P,), "3.2.1:202"),
    ("certify.py", 346, "constant 16->17", 616, (V,), "3.1.0:403 3.2.1:558"),
    ("localops.py", 232, "constant 0.0->1.0", 189, (P,), "3.2.1:189"),
    ("certify.py", 642, "IsNot->Is", 1310, (V,), "3.2.1:1054"),
    ("spectrum.py", 38, "And->Or", 104, (P,), "3.2.1:103"),
    ("certify.py", 931, "Add->Sub", 1634, (V,), "3.2.3:1393"),
    ("fp.py", 338, "constant 2->3", 562, (V,), "3.2.3:292"),
    ("certify.py", 538, "constant 1.0->2.0", 1337, (V,), "3.2.3:1109"),
    ("checker.py", 35, "constant 0->1", 421, (V,), "3.2.3:403"),
    ("eigenspace.py", 123, "constant 2->3", 258, (V,), "3.2.3:169"),
    ("eigenspace.py", 119, "Div->Mult", 257, (V,), "3.2.3:168"),
    ("checker.py", 292, "Mult->Div", 456, (V,), "3.2.3:438"),
    ("exact_sectors.py", 92, "Add->Sub", 142, (V,), "3.1.0:141"),
    ("checker.py", 370, "constant 2->3", 476, (V,), "3.2.3:458"),
    ("exact_sectors.py", 114, "drop USub", 290, (V,), "3.2.3:289"),
    ("certify.py", 680, "constant 2->3", 267, (V,), "3.2.3:257"),
    ("eigenspace.py", 51, "Sub->Add", 68, (V,), "3.2.3:60 3.3.0:65"),
    ("certify.py", 201, "And->Or", 782, (V,), "3.3.0:780"),
    ("certify.py", 212, "And->Or", 851, (V,), "3.3.0:849"),
    ("fp.py", 232, "Sub->Add", 694, (V,), "3.3.0:597"),
    ("exact_sectors.py", 149, "Add->Sub", 349, (V,), "3.3.0:349"),
    ("basis.py", 26, "Mult->Div", 155, (V,), "3.1.0:154"),
    ("checker.py", 157, "constant 0->1", 122, (V,), "3.1.0:120"),
    ("sectors.py", 45, "constant 0->1", 191, (V,), "3.1.0:171"),
    ("certify.py", 747, "Mult->Div", 1759, (V,), "3.1.0:1018"),
    ("compose.py", 12, "constant 0.0->1.0", 193, (V,), "3.1.0:62"),
    ("certify.py", 425, "Or->And", 1598, (V,), "3.1.0:911"),
    ("sectors.py", 27, "constant 1->2", 70, (V,), "3.1.0:64"),
    ("checker.py", 263, "constant 0->1", 219, (V,), "3.1.0:217"),
    ("eigenspace.py", 94, "Mult->Div", 141, (P,), "3.2.1:129"),
    ("certify.py", 265, "Eq->NotEq", 1396, (V,), "3.1.0:809 (rewritten; the head's method test)"),
    ("compose.py", 91, "Mult->Div", 236, (Q,), "3.3.0:235 (power replaced by a product)"),
    ("spec.py", 59, "constant 2->3", 201, (V,), "3.3.0:201"),
    ("fp.py", 314, "Add->Sub", 426, (V,), "3.3.0:329"),
    ("fp.py", 438, "constant 1->2", 427, (V,), "3.3.0:330"),
    ("eigenspace.py", 77, "Sub->Add", 145, (V,), "3.3.0:142"),
]


def _record(mod, idx, want_desc, want_line):
    src = open(os.path.join(ROOT, "certify_ed", mod), encoding="utf-8").read()
    kind, node = mutation_sites(ast.parse(src))[idx]
    desc, line = describe(kind, node), getattr(node, "lineno", None)
    rec = {"module": mod, "site": idx, "mutation": desc, "line": line}
    if (desc, line) != (want_desc, want_line):
        rec.update(outcome="site moved", expected={"mutation": want_desc, "line": want_line})
    return src, rec


def check(tests=None, mutants=None, timeout=3600):
    """Run each mutant against its test files (or against `tests` when given). mutants: entries of PINNED, or
    4-tuples as in SURVIVORS_3_2 (then `tests` is used)."""
    mutants = PINNED if mutants is None else mutants
    out = []
    for m in mutants:
        mod, idx, want_desc, want_line = m[:4]
        files = list(tests) if tests else list(m[4]) if len(m) > 4 else [P]
        src, rec = _record(mod, idx, want_desc, want_line)
        rec["tests"] = files
        if len(m) > 5:
            rec["survivors"] = m[5]
        if rec.get("outcome") == "site moved":
            out.append(rec)
            print(f"{mod}:{want_line} {want_desc}: site moved", flush=True)
            continue
        with tempfile.TemporaryDirectory(prefix="e6pin_", dir=os.environ.get("CERTIFY_ED_E6_COPY_DIR")) as scratch:
            shutil.copytree(os.path.join(ROOT, "certify_ed"), os.path.join(scratch, "certify_ed"),
                            ignore=shutil.ignore_patterns("__pycache__"))
            os.makedirs(os.path.join(scratch, "tests"))
            for f in ["tests/conftest.py"] + files:
                shutil.copy(os.path.join(ROOT, f), os.path.join(scratch, "tests", os.path.basename(f)))
            mutated, _, _ = apply_mutation(src, idx)
            with open(os.path.join(scratch, "certify_ed", mod), "w", encoding="utf-8", newline="\n") as fh:
                fh.write(mutated)
            env = dict(os.environ, PYTHONPATH=scratch, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1")
            env.pop("PYTHONSAFEPATH", None)
            t0 = time.time()
            args = [os.path.join("tests", os.path.basename(f)) for f in files]
            p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--basetemp",
                                os.path.join(scratch, "bt")] + args,
                               cwd=scratch, capture_output=True, text=True, env=env, timeout=timeout)
            rec.update(outcome="killed" if p.returncode != 0 else "survived", returncode=p.returncode,
                       failed_tests=[l.split()[1] for l in p.stdout.splitlines() if l.startswith(("FAILED", "ERROR"))],
                       summary=(p.stdout.strip().splitlines() or [""])[-1], seconds=round(time.time() - t0, 1))
        out.append(rec)
        print(f"{mod}:{rec['line']} {rec['mutation']}: {rec['outcome']}", flush=True)
    return out


def provenance():
    """The commit and the source and test fingerprints of the tree the check ran on (MS-N03)."""
    sys.path.insert(0, ROOT)
    from certify_ed.provenance import source_fingerprint
    return dict(source_fingerprint(ROOT), written=datetime.datetime.now().isoformat(timespec="seconds"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", choices=("head", "3.2"), default="head")
    ap.add_argument("--tests", nargs="+", default=None, help="test files for every mutant (default: per entry)")
    ap.add_argument("--out", default="e6_pin_check.json")
    a = ap.parse_args(argv)
    if a.set == "3.2":
        res = check(a.tests or [P], SURVIVORS_3_2)
    else:
        res = check(a.tests, PINNED)
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"set": a.set, "tests": a.tests, "provenance": provenance(), "mutants": res}, fh, indent=1)
        fh.write("\n")
    return 0 if all(r["outcome"] == "killed" for r in res) else 1


if __name__ == "__main__":
    sys.exit(main())
