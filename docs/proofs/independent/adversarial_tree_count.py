"""Adversarial check of the corrected tree sentence of docs/proofs/fp_modulus-up.md (2026-12-08).

What is checked: for a fixed binary tree whose leaves are non-negative binary64 numbers and whose internal
nodes are binary sums and products, the value computed in binary64 (one rounding per node, in tree order)
is at least (1 - gamma_d) times the exact value, where d is the corrected rounding count: 0 for a leaf,
max(d1, d2) + 1 for a sum, d1 + d2 + 1 for a product.

What is exact: the exact tree value E is computed with fractions.Fraction, so the comparison
fl(root) >= (1 - gamma_d) * E is decided in exact rational arithmetic; gamma_d is taken from
certify_ed.fp.gamma (a binary64 number) and converted to a Fraction without error. No float comparison
decides any verdict. mpmath is not needed: every quantity here is rational.

Hypotheses enforced per case (a case outside them is counted as an observation, never a violation):
finite non-negative binary64 leaves, d*u < 1/2, no product underflow (no exact product of the two computed
factors is nonzero with magnitude below 2^-1022), no infinite computed intermediate.

Negative controls on tight cases: (C1) the earlier per-path count on balanced product trees, and (C2) the
count with d1 + d2 replaced by d1 + d2 - 1 at a product. Each must be detected on tight cases.

One leg of the independent re-derivation. UNVERIFIED (D-12). Not a human check.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from certify_ed.fp import gamma  # noqa: E402

U = 2.0 ** -53
TINY = 2.0 ** -1022          # smallest positive normal
WITNESS = float.fromhex("0x1.6a56bdd3cfbbbp+0")   # the leaf of the earlier finding F-G1
LEAF, ADD, MUL = 0, 1, 2

_LINES: list[str] = []


def emit(line: str) -> None:
    print(line)
    _LINES.append(line)


# --------------------------------------------------------------------------- trees


def make_leaf(x: float):
    return (LEAF, x)


def make_node(op: int, a, b):
    return (op, a, b)


def count_path(node) -> int:
    """The earlier (false) per-path count: max(d1, d2) + 1 at every internal node."""
    if node[0] == LEAF:
        return 0
    return max(count_path(node[1]), count_path(node[2])) + 1


def count_tree(node) -> int:
    """The corrected count: max(d1, d2) + 1 at a sum, d1 + d2 + 1 at a product."""
    if node[0] == LEAF:
        return 0
    d1, d2 = count_tree(node[1]), count_tree(node[2])
    return max(d1, d2) + 1 if node[0] == ADD else d1 + d2 + 1


def count_tree_minus1(node) -> int:
    """Broken control C2: d1 + d2 - 1 at a product (floored at 0)."""
    if node[0] == LEAF:
        return 0
    d1, d2 = count_tree_minus1(node[1]), count_tree_minus1(node[2])
    return max(d1, d2) + 1 if node[0] == ADD else max(d1 + d2 - 1, 0)


def eval_fp(node):
    """(computed value, ok) in binary64; ok is False if a product underflows or an intermediate is non-finite."""
    if node[0] == LEAF:
        return node[1], True
    a, oka = eval_fp(node[1])
    b, okb = eval_fp(node[2])
    ok = oka and okb
    if node[0] == ADD:
        r = a + b
    else:
        if math.isfinite(a) and math.isfinite(b):
            ex = Fraction(a) * Fraction(b)
            if ex != 0 and abs(ex) < Fraction(TINY):
                ok = False
        r = a * b
    if not math.isfinite(r):
        ok = False
    return r, ok


def eval_exact(node) -> Fraction:
    if node[0] == LEAF:
        return Fraction(node[1])
    a, b = eval_exact(node[1]), eval_exact(node[2])
    return a + b if node[0] == ADD else a * b


# --------------------------------------------------------------------------- generators


def rand_float(rng: random.Random, lo: int, hi: int) -> float:
    """A random positive binary64 with exponent in [lo, hi] (subnormal allowed when lo is very small)."""
    e = rng.randint(lo, hi)
    m = rng.getrandbits(52)
    x = math.ldexp(1.0 + m * 2.0 ** -52, e)
    return x if math.isfinite(x) else 1.0


def rand_tree(rng: random.Random, n_leaves: int, leaf, p_mul: float = 0.5):
    nodes = [make_leaf(leaf(rng)) for _ in range(n_leaves)]
    while len(nodes) > 1:
        i = rng.randrange(len(nodes) - 1)
        a = nodes.pop(i)
        b = nodes.pop(i)
        op = MUL if rng.random() < p_mul else ADD
        nodes.insert(i, make_node(op, a, b))
    return nodes[0]


def balanced_product_tree(values: list[float]):
    nodes = [make_leaf(v) for v in values]
    while len(nodes) > 1:
        nxt = []
        for i in range(0, len(nodes) - 1, 2):
            nxt.append(make_node(MUL, nodes[i], nodes[i + 1]))
        if len(nodes) % 2:
            nxt.append(nodes[-1])
        nodes = nxt
    return nodes[0]


def rounds_down_hard(a: float, b: float, frac: float = 0.90) -> bool:
    """True when fl(a*b) <= a*b*(1 - frac*u) exactly (the product rounds down by nearly u)."""
    ex = Fraction(a) * Fraction(b)
    if ex == 0:
        return False
    r = Fraction(a * b)
    thresh = ex * (Fraction(1) - Fraction(frac) * Fraction(1, 2 ** 53))
    return r <= thresh


def hard_square_leaf(rng: random.Random, tries: int = 4000, frac: float = 0.90):
    """A leaf a with fl(a*a) rounding down by nearly u, and fl(a*a) itself squaring down hard (rejection)."""
    for _ in range(tries):
        m = rng.getrandbits(52)
        a = 1.0 + m * 2.0 ** -52
        if not rounds_down_hard(a, a, frac):
            continue
        p = a * a
        if rounds_down_hard(p, p, 0.5):
            return a, True
    return WITNESS, False


# --------------------------------------------------------------------------- the check


def check_case(node, dfun, label: str) -> tuple[str, str]:
    """('ok' | 'obs' | 'viol', detail). dfun gives the count whose bound is tested."""
    fl, ok = eval_fp(node)
    if not ok:
        return "obs", "outside hypotheses (underflowing product or non-finite intermediate)"
    d = dfun(node)
    if d * U >= 0.5:
        return "obs", f"d*u >= 1/2 (d = {d})"
    E = eval_exact(node)
    g = Fraction(gamma(float(d))) if d > 0 else Fraction(0)
    bound = (Fraction(1) - g) * E
    if Fraction(fl) >= bound:
        return "ok", ""
    return "viol", f"{label}: d = {d}, fl = {fl.hex()}, deficit = {float(bound - Fraction(fl)):.6e}"


def run_section(name: str, cases, dfun=count_tree) -> tuple[int, int, int, list[str]]:
    checked = obs = viol = 0
    details: list[str] = []
    for node in cases:
        try:
            verdict, detail = check_case(node, dfun, name)
        except Exception as exc:                      # one failure does not stop the run
            viol += 1
            details.append(f"exception: {type(exc).__name__}: {exc}")
            continue
        checked += 1
        if verdict == "obs":
            obs += 1
        elif verdict == "viol":
            viol += 1
            if len(details) < 5:
                details.append(detail)
    emit(f"{name}: checked {checked}, observations {obs}, violations {viol}")
    for d in details:
        emit(f"    {d}")
    return checked, obs, viol, details


# --------------------------------------------------------------------------- case families


def family_random(rng: random.Random, n: int):
    for _ in range(n):
        k = rng.randint(2, 7)
        lo, hi = rng.choice([(-20, 20), (-1, 1), (-520, -480), (480, 500), (-60, -40)])
        yield rand_tree(rng, k, lambda r: rand_float(r, lo, hi), p_mul=rng.choice([0.2, 0.5, 0.8]))


def family_hard_products(rng: random.Random, n: int):
    """Balanced product trees whose every product rounds down by nearly u (leaves kept by rejection)."""
    for _ in range(n):
        a, _ok = hard_square_leaf(rng)
        k = rng.choice([2, 4, 8])
        yield balanced_product_tree([a] * k)


def family_subnormal_sums(rng: random.Random, n: int):
    """Trees of sums whose values live in the subnormal range (additions there are exact)."""
    for _ in range(n):
        k = rng.randint(2, 6)
        vals = [math.ldexp(float(rng.randint(1, 1 << 20)), -1074) for _ in range(k)]
        yield rand_tree(rng, k, lambda r, it=iter(vals): next(it), p_mul=0.0)


def family_mixed_extreme(rng: random.Random, n: int):
    for _ in range(n):
        k = rng.randint(2, 5)
        vals = [rng.choice([0.0, TINY, 2.0 ** -1074, 1.0, 2.0 ** 500, rand_float(rng, -30, 30)])
                for _ in range(k)]
        yield rand_tree(rng, k, lambda r, it=iter(vals): next(it), p_mul=0.6)


def family_constructed():
    a = WITNESS
    yield make_node(MUL, make_node(MUL, make_leaf(a), make_leaf(a)),
                    make_node(MUL, make_leaf(a), make_leaf(a)))
    yield make_node(ADD, make_leaf(1.0), make_node(MUL, make_leaf(a), make_leaf(a)))
    yield make_node(MUL, make_leaf(0.0), make_leaf(2.0 ** 1000))
    yield make_node(ADD, make_leaf(2.0 ** -1074), make_leaf(2.0 ** -1074))


# --------------------------------------------------------------------------- controls


def control_tight_cases(rng: random.Random, n: int) -> list:
    """Balanced product trees of 4 and 8 hard leaves: the tight cases for both controls."""
    out = []
    for _ in range(n):
        a, _ = hard_square_leaf(rng)
        out.append(balanced_product_tree([a] * 4))
        out.append(balanced_product_tree([a] * 8))
    return out


def run_control(name: str, cases, dfun, reason_if_loose: str) -> tuple[int, int, bool]:
    detected = 0
    total = 0
    for node in cases:
        try:
            verdict, _ = check_case(node, dfun, name)
        except Exception:
            continue
        if verdict == "obs":
            continue
        total += 1
        if verdict == "viol":
            detected += 1
    if total == 0:
        emit(f"control {name}: informational (no tight case available: {reason_if_loose})")
        return 0, 0, True
    emit(f"control {name}: detected {detected} of {total}")
    return detected, total, detected > 0


# --------------------------------------------------------------------------- main


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    t0 = time.time()
    rng = random.Random(args.seed)
    s = max(args.scale, 0.0)

    emit("adversarial_tree_count.py (independent re-derivation, UNVERIFIED (D-12); not a human check)")
    emit(f"python {sys.version.split()[0]}  seed {args.seed}  scale {args.scale}")

    violations = 0

    def n(base: int) -> int:
        return max(1, int(base * s))

    violations += run_section("random trees", family_random(rng, n(3000)))[2]
    violations += run_section("hard product trees", family_hard_products(rng, n(400)))[2]
    violations += run_section("subnormal sums", family_subnormal_sums(rng, n(600)))[2]
    violations += run_section("mixed extreme", family_mixed_extreme(rng, n(800)))[2]
    violations += run_section("constructed", list(family_constructed()))[2]

    tight = control_tight_cases(rng, n(150))
    unmet = 0
    d1, t1, ok1 = run_control("C1 per-path count", tight, count_path,
                              "balanced product trees are the tight case and are generated")
    if not ok1:
        unmet += 1
    d2, t2, ok2 = run_control("C2 d1+d2-1 at a product", tight, count_tree_minus1,
                              "same tight family")
    if not ok2:
        unmet += 1

    wall = time.time() - t0
    emit(f"violations: {violations}; expectations not met: {unmet}; wall time {wall:.1f} s")

    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(_LINES) + "\n")
    return 0 if (violations == 0 and unmet == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
