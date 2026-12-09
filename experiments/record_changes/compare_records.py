"""Compare two capture files of experiments/record_changes/capture_plugin.py: the records present on both sides
(matched by test, function and call index), status changes, and per leaf the floating-point changes in units in the
last place, split into the normal and the subnormal range. Writes a summary CSV (one row per function, leaf and range)
and prints the counts.

Usage: python experiments/record_changes/compare_records.py capture_main.jsonl capture_branch.jsonl summary.csv

A record present on one side only (a test renamed or rewritten, or a call added) is not compared: the measurement
covers the records of tests whose calls are the same on both sides.
"""
import collections
import csv
import json
import math
import re
import statistics
import struct
import sys

NORMAL_MIN = 2.0 ** -1022


def load(path):
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if "leaves" in r:
                out[(r["test"], r["func"], r["i"])] = r["leaves"]
    return out


def ordinal(x):
    """The position of a binary64 number on the line of all binary64 numbers (so differences count ulps)."""
    b = struct.unpack("<q", struct.pack("<d", x))[0]
    return b if b >= 0 else -(b & 0x7FFFFFFFFFFFFFFF)


def as_float(v):
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return None
    return None


def compare(main, branch):
    common = sorted(set(main) & set(branch))
    res = {"common": common, "status": [], "floats": [], "other": [], "new_keys": collections.Counter()}
    for k in common:
        a, b = main[k], branch[k]
        if a.get("/status") != b.get("/status"):
            res["status"].append((k, a.get("/status"), b.get("/status")))
        for p in set(a) | set(b):
            leaf = re.sub(r"\[\d+\]", "[]", p)
            if p not in a or p not in b:
                res["new_keys"][(k[1], leaf, "branch" if p in b else "main")] += 1
                continue
            if a[p] == b[p]:
                continue
            fa, fb = as_float(a[p]), as_float(b[p])
            if fa is None or fb is None or math.isnan(fa) or math.isnan(fb):
                res["other"].append((k, p, a[p], b[p]))
                continue
            ulps = ordinal(fb) - ordinal(fa) if math.isfinite(fa) and math.isfinite(fb) else None
            res["floats"].append((k, leaf, fa, fb, ulps, min(abs(fa), abs(fb)) < NORMAL_MIN))
    return res


def summary_rows(res):
    groups = collections.defaultdict(list)
    for k, leaf, _fa, _fb, ulps, sub in res["floats"]:
        groups[(k[1], leaf, sub)].append((k, ulps))
    rows = []
    for (func, leaf, sub), v in sorted(groups.items()):
        us = [u for _, u in v if u is not None]
        down, up = [-u for u in us if u < 0], [u for u in us if u > 0]
        stats = lambda xs: (min(xs), statistics.median(xs), max(xs)) if xs else ("", "", "")  # noqa: E731
        rows.append({"function": func, "leaf": leaf, "range": "subnormal" if sub else "normal",
                     "changed_leaves": len(v), "records": len({k for k, _ in v}),
                     "lower": len(down), "lower_ulps_min": stats(down)[0], "lower_ulps_median": stats(down)[1],
                     "lower_ulps_max": stats(down)[2], "higher": len(up), "higher_ulps_min": stats(up)[0],
                     "higher_ulps_median": stats(up)[1], "higher_ulps_max": stats(up)[2],
                     "non_finite_or_sign": sum(1 for _, u in v if u is None or u == 0)})
    return rows


def main(argv):
    main_path, branch_path, out_csv = argv[1:4]
    res = compare(load(main_path), load(branch_path))
    per_func = collections.Counter(k[1] for k in res["common"])
    print(f"records on both sides: {len(res['common'])} {dict(per_func)}")
    print(f"status changes: {len(res['status'])}")
    for k, a, b in res["status"][:20]:
        print("  status", k, a, "->", b)
    rows = summary_rows(res)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["function"])
        w.writeheader()
        w.writerows(rows)
    print(f"float leaves changed: {len(res['floats'])}; other leaves changed: {len(res['other'])}; "
          f"keys on one side: {sum(res['new_keys'].values())}; summary rows: {len(rows)} -> {out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
