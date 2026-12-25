"""Writes the macros numbers_e13.tex and the result tables of docs/project/experiments/E13_bounds.md from data.json.

python mk.py          prints the Markdown tables and writes numbers_e13.tex beside this file
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "data.json"), encoding="utf-8") as f:
    d = json.load(f)
with open(os.path.join(HERE, "environment.json"), encoding="utf-8") as f:
    env = json.load(f)
A, T, B, S = d["error_bars"], d["error_bar_table"], d["degeneracy"], d["degeneracy_summary"]


def sci(x, tex=True):
    if x == 0:
        return "0"
    e = math.floor(math.log10(abs(x)))
    m = f"{x / 10 ** e:.1f}"
    if m == "10.0":
        m, e = "1.0", e + 1
    return rf"\ensuremath{{{m}\times10^{{{e}}}}}" if tex else f"{m}e{e}"


# ---- the counts are formed again from the rows
def fails(sel, bar):
    return sum(r["true_error"] > r[bar] for r in sel)


for t in T:
    sel = [r for r in A if r["producer"] == t["producer"]]
    assert len(sel) == t["n"] and all(fails(sel, b) == t[b + "_fails"] for b in ("residual", "difference", "radius"))
split = [r for r in B if r["truth"] == "split"]
assert all(r["m"] is None for r in B if r["truth"] == "degenerate") and all(r["m"] is not None for r in split)
tol = S["tolerances"]
best = max(t["right"] for t in tol)
rows = [(t["producer"], t["n"], t["median_true_error"], t["residual_fails"], t["residual_median"], t["difference_fails"],
         t["difference_median"], t["radius_fails"], t["radius_median"]) for t in T]
M = {"Models": len(A) // len(T), "Bars": len(A), "ResFails": fails(A, "residual"), "DiffFails": fails(A, "difference"),
     "RadFails": fails(A, "radius"), "DimMin": min(r["dim"] for r in A), "DimMax": max(r["dim"] for r in A),
     "Levels": len(B), "Split": len(split), "Degenerate": len(B) - len(split), "Smallest": sci(min(r["true_split"] for r in split)),
     "Largest": sci(max(r["true_split"] for r in split)), "Tolerances": len(tol), "Best": best,
     "Eight": next(t["right"] for t in tol if t["tolerance"] == 1e-8), "Cert": S["certificate_right"],
     "CertWrong": S["certificate_wrong"], "CertUndecided": S["certificate_undecided"], "Seconds": f"{S['median_seconds']:.1f}",
     "Commit": env["git_commit"][:7]}
M["BarRows"] = " ".join(f"{p.replace('tol ', 'tolerance ').replace('1e-10', '$10^{-10}$').replace('1e-6', '$10^{-6}$')} & {n} & {sci(e)} & "
                        f"{rf} & {sci(rm)} & {df} & {sci(dm)} & {cf} & {sci(cm)} \\\\" for p, n, e, rf, rm, df, dm, cf, cm in rows)
M["LevelRows"] = " ".join(f"tolerance $10^{{{round(math.log10(t['tolerance']))}}}$ & {t['right']} & {t['split_called_degenerate']} & "
                          f"{t['degenerate_called_split']} \\\\" for t in tol)
wrong = [r for r in B if r["certificate"] not in (None, r["truth"])]
M["LevelRows"] += (rf" certificate & {S['certificate_right']} & {sum(r['truth'] == 'split' for r in wrong)} & "
                   rf"{sum(r['truth'] == 'degenerate' for r in wrong)} \\")
with open(os.path.join(HERE, "numbers_e13.tex"), "w", encoding="utf-8", newline="\n") as f:
    f.write("% written by results/e13_350/mk.py from data.json; do not edit\n")
    for k, v in M.items():
        f.write(f"\\newcommand{{\\Thirteen{k}}}{{{v}}}\n")
print("| Solver | Results | Median true error | Residual norm: fails | median | Difference: fails | median | Certified radius: fails | median |")
print("|---|---|---|---|---|---|---|---|---|")
for p, n, e, rf, rm, df, dm, cf, cm in rows:
    print(f"| {p} | {n} | {sci(e, 0)} | {rf} | {sci(rm, 0)} | {df} | {sci(dm, 0)} | {cf} | {sci(cm, 0)} |")
print("\n| Rule | Right | Split level called degenerate | Degenerate level called split |\n|---|---|---|---|")
for t in tol:
    print(f"| tolerance {t['tolerance']:g} | {t['right']} | {t['split_called_degenerate']} | {t['degenerate_called_split']} |")
print(f"| certificate | {S['certificate_right']} | {sum(r['truth'] == 'split' for r in wrong)} | {sum(r['truth'] == 'degenerate' for r in wrong)} |")
print({k: v for k, v in M.items() if not k.endswith("Rows")})
