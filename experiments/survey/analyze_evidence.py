"""The evidence fields of the practice survey, each code supported by a quoted passage of the article.

survey_evidence.csv has one row per article of the analysis set: six codes on the evidence given for the ED numbers and,
for every positive code, the passage that supports it. The coding rules are in PREREG_practice_survey.md, version 0.4.
This script checks the table (every positive code has a quote, no article twice, the articles are those of the analysis
set of survey_coded.csv) and prints the counts with Wilson 95 % intervals. With --texts DIR, the output folder of
fetch_passages.py, it also checks that every quote occurs in the LaTeX source of its article.

Usage: python experiments/survey/analyze_evidence.py [--texts DIR] [--macros FILE]
"""
import argparse
import csv
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = ("code", "analytic", "literature", "symmetry", "residual")
LABEL = {"code": "comparison with another code or method", "analytic": "comparison with an analytic result",
         "literature": "comparison with published values", "symmetry": "symmetry or sum-rule check",
         "residual": "residual, tolerance or precision of the diagonalization"}


def squash(s):
    return re.sub(r"\s+", " ", s).strip()


def wilson(k, n, z=1.959964):
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts")
    ap.add_argument("--macros")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(os.path.join(HERE, "survey_evidence.csv"), encoding="utf-8")))
    coded = {r["arxiv_id"] for r in csv.DictReader(open(os.path.join(HERE, "survey_coded.csv"), encoding="utf-8"))
             if r["in_analysis_set"] == "1"}
    bad = []
    if {r["arxiv_id"] for r in rows} != coded or len(rows) != len(coded):
        bad.append("the articles are not those of the analysis set")
    for r in rows:
        pos = [f for f in FIELDS if r[f] == "yes"] + (["data"] if r["data"] != "none" else [])
        text = None
        if a.texts:
            text = squash(open(os.path.join(a.texts, r["arxiv_id"].replace("/", "_") + ".txt"), encoding="utf-8").read())
        for f in pos:
            q = squash(r[f + "_quote"])
            if not q:
                bad.append(f"{r['arxiv_id']} {f}: no quote")
            elif text is not None and q not in text:
                bad.append(f"{r['arxiv_id']} {f}: quote not found")
    n = len(rows)
    counts = {f: sum(r[f] == "yes" for r in rows) for f in FIELDS}
    counts["none"] = sum(all(r[f] == "no" for f in FIELDS) for r in rows)
    counts["public"] = sum(r["data"] == "public" for r in rows)
    counts["request"] = sum(r["data"] == "request" for r in rows)
    names = dict(LABEL, none="none of these", public="data or code public", request="data or code on request")
    print(f"| Evidence | k of {n} | % | 95 % interval |\n|---|---:|---:|---|")
    for f, k in counts.items():
        lo, hi = wilson(k, n)
        print(f"| {names[f]} | {k} | {100 * k / n:.0f} | [{100 * lo:.0f}, {100 * hi:.0f}] |")
    print("\nchecks:", "passed" if not bad else "; ".join(bad))
    if a.macros:
        m = {"SurveyN": n, "SurveyCode": counts["code"], "SurveyAnalytic": counts["analytic"], "SurveyNone": counts["none"],
             "SurveyResidual": counts["residual"], "SurveyData": counts["public"], "SurveyRequest": counts["request"],
             "SurveyLiterature": counts["literature"], "SurveySymmetry": counts["symmetry"]}
        with open(a.macros, "w", encoding="utf-8") as fh:
            for k, v in m.items():
                fh.write(f"\\providecommand{{\\{k}}}{{{v if k == 'SurveyN' else round(100 * v / n)}}}\n")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
