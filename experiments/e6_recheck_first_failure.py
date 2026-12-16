"""Re-run the E6 mutants of one record whose first failing test lies in a given test file, with the tests that read
source text left out (e6_mutation.TEXT_TESTS), each in its own copy of the tracked files.

E6 runs `pytest -x`, so a mutant's record names only the first failing test. When that test is one that a mutant kills
by its formatting alone (the pin table's site check in the 3.4.1 run, which ast.unparse defeats), the record does not
say whether a test of behaviour would have killed it; this script answers that.

usage: python experiments/e6_recheck_first_failure.py E6_RECORD_DIR TEST_FILE OUT.json [workers] [--repo DIR]

E6_RECORD_DIR is a record of e6_mutation.py (its data.json is read); TEST_FILE is matched against the start of each
mutant's first failing test; --repo is the checkout whose tracked files are copied and mutated (default: this one; give
the checkout of the run's commit to reproduce the run's tree). The baseline (no mutant) runs first in its own copy.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e6_mutation import TEXT_TESTS, apply_mutation, run_tests  # noqa: E402


def main(argv):
    args = list(argv)
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if "--repo" in args:
        k = args.index("--repo")
        repo = os.path.abspath(args[k + 1])
        del args[k:k + 2]
    rec_dir, test_file, out = args[0], args[1], args[2]
    workers = int(args[3]) if len(args) > 3 else 2
    with open(os.path.join(rec_dir, "data.json"), encoding="utf-8") as fh:
        d = json.load(fh)
    todo = [m for m in d["mutants"] if (m.get("first_failure") or "").startswith(test_file)]
    tracked = subprocess.run(["git", "ls-files"], cwd=repo, capture_output=True, text=True, check=True).stdout.split()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
    base = tempfile.mkdtemp(prefix="e6re_", dir=os.environ.get("CERTIFY_ED_E6_COPY_DIR") or os.path.dirname(repo))
    timeout = max(120, 4 * d["baseline"]["seconds"])

    def job(m):
        c = tempfile.mkdtemp(dir=base)
        try:
            for rel in tracked:
                os.makedirs(os.path.dirname(os.path.join(c, rel)) or c, exist_ok=True)
                shutil.copy2(os.path.join(repo, rel), os.path.join(c, rel))
            if m is not None:
                path = os.path.join(c, "certify_ed", m["module"])
                with open(path, encoding="utf-8") as fh:
                    mutated, desc, line = apply_mutation(fh.read(), m["site"])
                if (desc, line) != (m["mutation"], m["line"]):
                    raise SystemExit(f"site {m['module']}:{m['site']} is {desc} at line {line} here, not as recorded")
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(mutated)
            status, first, secs = run_tests(c, timeout)
        finally:
            shutil.rmtree(c, ignore_errors=True)
        r = {"mutation": "baseline"} if m is None else {k: m[k] for k in ("module", "site", "line", "mutation")}
        r.update(status=status, first_failure=first, seconds=round(secs, 1))
        print(json.dumps(r), flush=True)
        return r

    t0 = time.time()
    try:
        with ThreadPoolExecutor(workers) as ex:
            res = list(ex.map(job, [None] + todo))
    finally:
        shutil.rmtree(base, ignore_errors=True)
    muts = res[1:]
    rec = {"record": os.path.basename(os.path.normpath(rec_dir)), "first_failure_in": test_file,
           "left_out": list(TEXT_TESTS), "timeout": timeout, "git_commit": commit, "workers": workers,
           "seconds": round(time.time() - t0, 1), "baseline": res[0],
           "killed": sum(r["status"] == "killed" for r in muts), "survived": sum(r["status"] == "survived" for r in muts),
           "timeouts": sum(r["status"] == "timeout" for r in muts), "results": muts}
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
        fh.write("\n")
    print(f"{rec['killed']} killed, {rec['survived']} survived, {rec['timeouts']} timeouts of {len(muts)}; "
          f"baseline {res[0]['status']}")
    return 0 if res[0]["status"] == "survived" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
