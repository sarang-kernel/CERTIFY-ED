"""Fetch the LaTeX sources of the coded subsample and extract the passages that bear on the survey's evidence fields.

For every paper of survey_coded.csv: the arXiv source of the coded version, all .tex files joined (comments removed), and
every sentence that contains one of the search terms, with its neighbours. The texts stay in the output folder and are not
part of the repository (they are the authors'); survey_evidence.csv quotes at most one short passage per code.

Usage: python experiments/survey/fetch_passages.py OUT_DIR
"""
import csv
import gzip
import io
import json
import os
import re
import sys
import tarfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
TERMS = (r"exact(?:ly)? diagonali[sz]|\bED\b|full diagonali[sz]|numerical(?:ly)? diagonali[sz]|Lanczos|Arnoldi|ARPACK|QuSpin|ALPS\b|DiagHam|"
         r"benchmark|cross-?check|validat|verif|agree(?:s|ment)?\b|consisten(?:t|cy) with|compar(?:e|ed|ing|ison)|"
         r"reproduc|coincid|residual|toleranc|converg|machine precision|sum rule|github|gitlab|zenodo|data avail|"
         r"code avail|available (?:at|from|upon|on)|upon (?:reasonable )?request|supplementary data|repository")


def read_source(blob):
    out = []
    try:
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:*") as t:
            for m in t.getmembers():
                if m.isfile() and m.name.lower().endswith((".tex", ".bbl")) and not m.name.lower().endswith(".bbl"):
                    out.append(t.extractfile(m).read().decode("utf-8", "replace"))
    except tarfile.ReadError:
        out.append(gzip.decompress(blob).decode("utf-8", "replace"))
    text = "\n".join(out)
    text = re.sub(r"(?<!\\)%.*", "", text)
    return re.sub(r"\s+", " ", text)


def passages(text):
    sent = re.split(r"(?<=[.!?])\s+(?=[A-Z\\$])", text)
    keep = set()
    for i, s in enumerate(sent):
        if re.search(TERMS, s, flags=re.I if not re.search(r"\bED\b", s) else 0) or re.search(TERMS, s):
            keep |= {i}
    return [(i, sent[i][:700]) for i in sorted(keep)]


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    rows = list(csv.DictReader(open(os.path.join(HERE, "survey_coded.csv"), encoding="utf-8")))
    index = []
    for r in rows:
        a = r["arxiv_id"]
        path = os.path.join(out, a.replace("/", "_") + ".txt")
        if not os.path.exists(path):
            req = urllib.request.Request(f"https://export.arxiv.org/e-print/{a}", headers={"User-Agent": "certify-ed survey"})
            for k in range(4):
                try:
                    blob = urllib.request.urlopen(req, timeout=90).read()
                    break
                except OSError as exc:
                    print(a, exc, flush=True)
                    time.sleep(20 * (k + 1))
            else:
                continue
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(read_source(blob))
            time.sleep(3.5)
        text = open(path, encoding="utf-8").read()
        p = passages(text)
        index.append({"arxiv_id": a, "title": r["title"], "in_analysis_set": r["in_analysis_set"], "chars": len(text),
                      "abstract": (re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", text) or [None, text[:1500]])[1][:1800],
                      "passages": p})
        print(a, len(text), len(p), sum(len(x) for _, x in p), flush=True)
    with open(os.path.join(out, "passages.json"), "w", encoding="utf-8") as fh:
        json.dump(index, fh, indent=0)


if __name__ == "__main__":
    main()
