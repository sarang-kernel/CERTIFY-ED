"""Readers for SPINPACK text output (J. Schulenburg, Uni Magdeburg), roadmap F-02.

STATUS OF THE LAYOUT: no SPINPACK file specification exists (the package's documentation describes the model
definition file `daten.def` and the results only by example), and no file written by a SPINPACK run was
available when this reader was last changed. The reader implements three text layouts and names the one used in
the Claim's `producer` record, so that a certificate says which assumption it rests on:

  * `layout="output"`: the result lines of the `spin` program as printed in the examples of the SPINPACK 2.58a
    documentation (doc/example_lc5.html, doc/example_lc2-3.html), for instance
    `# nud=1,4 a4 eigenvals=  -0.55901699  -0.55901699  +0.55901699  +0.55901699` and
    `# nud=1,1 n1=2 hnz/n1=3.00(double entries) J1=1 E0= -1.50000  0.50000`: every number of the run that
    follows `eigenvals=` or `E0=` is an eigenvalue, in file order, and so is every number of the lines right
    after it that hold numbers only (`#                        +1.25000000`, a wrapped list); the leading `#`
    of these lines is accepted, and the `nud=` token (up and down spins) is kept as the sector label. A result line
    without a `nud=` token, such as the k sub-block line `#a4 sym_k= 0 0  eigenvals=  -0.75000000  +1.25000000` of
    example_lc5, is read too, with the sector label None; its values can repeat values of a sector listed before.
    `claim_from_spinpack` therefore refuses a file of this layout that holds more than one sector label, or a line
    without one, unless `sector=` picks one sector; lines without `nud=` are never part of a claim, so a file of such
    lines only is refused whatever `sector=` says (read it with `read_spinpack_energies`, or as a table). A token nan
    or inf among the eigenvalues makes the file refused.
    Checked against those documentation examples (tests/fixtures/ed_codes_real/spinpack_doc), not against a run.

  * `layout="table"` (default): a whitespace-separated text table with optional `#` comment lines; one line per
    eigenvalue; the energy in the column `energy_column` (default: the last column); the other columns are
    sector labels (Sz, momentum, symmetry index) and are copied to the producer record. Lines are kept in file
    order; `select={column_index: value}` keeps one sector.
  * `layout="keyvalue"`: lines containing tokens `E=<value>` or `E<n>=<value>` (also `E0=`, `E1=`), one energy
    per token in file order; everything else is ignored.

`read_spinpack_def(path)` parses a `daten.def`-style model file into a dictionary of `key = value` / `key value`
pairs (sites, spin, couplings as text) for the provenance record only; nothing is derived from it.

When a real SPINPACK run is at hand the layouts above should be checked against it; if they are wrong, the
energy file can always be imported through `claim_from_file` / a producer bundle after a one-line conversion.
SPINPACK eigenvectors are not read (no layout available); S2-S4 need vectors from another route.
"""
from __future__ import annotations

import os
import re
from typing import Dict, List, Optional

import numpy as np

from .formats import FormatError

__all__ = ["read_spinpack_energies", "read_spinpack_def", "claim_from_spinpack", "SPINPACK_LAYOUT_STATUS"]

SPINPACK_LAYOUT_STATUS = ("assumed: no file specification was available; table = energy in a text column, "
                          "keyvalue = E=<value> tokens, output = eigenvals=/E0= result lines as in the "
                          "SPINPACK 2.58a documentation examples")
_OUTPUT_KEY = re.compile(r"(?<![A-Za-z0-9_])(?:eigenvals|E0)\s*=")
_NUD = re.compile(r"nud\s*=\s*(\d+)\s*,\s*(\d+)")
_CONTINUATION = re.compile(r"^\s*#?(\s+[-+]?(\d+\.?\d*|\.\d+)([eEdD][-+]?\d+)?)+\s*$")


def read_spinpack_energies(path: str, layout: str = "table", energy_column: int = -1) -> Dict[str, object]:
    """Energies from a SPINPACK text output file under one of the assumed layouts (module docstring).
    Returns {'energies': array, 'labels': (n x m) float array of the other columns (table layout) or None,
    'layout': str}."""
    if layout not in ("table", "keyvalue", "output"):
        raise ValueError("layout must be 'table', 'keyvalue' or 'output'")
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    if layout == "output":
        return _read_output_layout(path, lines)
    if layout == "keyvalue":
        rx = re.compile(r"(?<![A-Za-z])E\d*\s*=\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][-+]?\d+)?)")
        vals: List[float] = []
        for line in lines:
            if line.strip().startswith("#"):
                continue
            for v in rx.findall(line):
                vals.append(float(v.replace("d", "e").replace("D", "E")))
        if not vals:
            raise FormatError(f"{path}: no 'E=<value>' tokens found (keyvalue layout)")
        return {"energies": np.array(vals, dtype=float), "labels": None, "layout": "keyvalue"}
    rows: List[List[float]] = []
    for ln, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("%"):
            continue
        toks = line.replace(",", " ").split()
        try:
            rows.append([float(t.replace("d", "e").replace("D", "E")) for t in toks])
        except ValueError as e:
            raise FormatError(f"{path}:{ln}: non-numeric entry in {raw!r} ({e}); the table layout expects "
                              f"numeric columns (comment lines start with '#')") from e
    if not rows:
        raise FormatError(f"{path}: no data lines (table layout)")
    width = {len(r) for r in rows}
    if len(width) != 1:
        raise FormatError(f"{path}: lines have different numbers of columns {sorted(width)} (table layout)")
    table = np.array(rows, dtype=float)
    col = energy_column if energy_column >= 0 else table.shape[1] + energy_column
    if not (0 <= col < table.shape[1]):
        raise FormatError(f"{path}: energy_column {energy_column} out of range for {table.shape[1]} columns")
    labels = np.delete(table, col, axis=1)
    return {"energies": table[:, col].copy(), "labels": labels, "layout": "table"}


def _numbers(text: str) -> List[float]:
    run = []
    for tok in text.split():
        try:
            run.append(float(tok.replace("d", "e").replace("D", "E")))
        except ValueError:
            break
    return run


def _read_output_layout(path: str, lines: List[str]) -> Dict[str, object]:
    vals: List[float] = []
    sectors: List[Optional[str]] = []
    label: Optional[str] = None
    open_run = False
    for line in lines:
        m = _OUTPUT_KEY.search(line)
        if m:
            nud = _NUD.search(line[:m.start()])
            label = f"nud={nud.group(1)},{nud.group(2)}" if nud else None
            run = _numbers(line[m.end():])
            open_run = True
        elif open_run and _CONTINUATION.match(line):
            run = _numbers(line.lstrip().lstrip("#"))      # a wrapped eigenvalue list: '#   +1.25000000'
        else:
            open_run = False
            continue
        vals += run
        sectors += [label] * len(run)
    if not vals:
        raise FormatError(f"{path}: no 'eigenvals=' or 'E0=' result lines found (output layout)")
    w = np.array(vals, dtype=float)
    if not np.all(np.isfinite(w)):
        raise FormatError(f"{path}: non-finite eigenvalue tokens (nan or inf) in the result lines (output layout)")
    return {"energies": w, "labels": None, "sectors": sectors, "layout": "output"}


def read_spinpack_def(path: str) -> Dict[str, str]:
    """`key = value` / `key value` pairs of a daten.def-style file as strings (comments after '#' dropped)."""
    out: Dict[str, str] = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            if "=" in line:
                k, v = line.split("=", 1)
            else:
                parts = line.split(None, 1)
                if len(parts) != 2:
                    continue
                k, v = parts
            out[k.strip()] = v.strip()
    if not out:
        raise FormatError(f"{path}: no key/value lines")
    return out


def claim_from_spinpack(energies: str, layout: str = "table", energy_column: int = -1, select: Optional[Dict[int, float]] = None,
                        definition: Optional[str] = None, operator=None, states=None, kind: str = "subset", window=None,
                        n_states: Optional[int] = None, sector: Optional[str] = None, **claim_kw):
    """Claim (eigenvalues only) from a SPINPACK energy file under an assumed layout; `select` maps a label column
    index (in the table without the energy column) to a value; `sector` (output layout) keeps the eigenvalues
    of one `nud=` sector, for instance sector="nud=1,4". The default kind is 'subset' because without a
    documented layout the file is not known to list the lowest states in order; pass kind='lowest' when it does."""
    from ..certify import Claim
    r = read_spinpack_energies(energies, layout=layout, energy_column=energy_column)
    w, labels = r["energies"], r["labels"]
    sectors = r.get("sectors")
    if sectors is not None and all(x is None for x in sectors):
        raise FormatError(f"{energies}: no result line has a nud= sector label; claim_from_spinpack does not read "
                          f"lines without nud= (sym_k= sub-block lines can repeat values of other blocks): read them "
                          f"with read_spinpack_energies(layout='output'), or write a table (layout='table')")
    if sector is None and sectors is not None and (len(set(sectors)) > 1 or None in sectors):
        found = sorted({str(x) for x in sectors})
        raise FormatError(f"{energies}: result lines of more than one sector or lines without nud= ({found}); "
                          f"pass sector='nud=a,b' to pick one sector (lines without nud= are not read)")
    if sector is not None:
        if sectors is None:
            raise FormatError("sector= needs the output layout (nud= sector labels)")
        keep = np.array([x == sector.replace(" ", "") for x in sectors], dtype=bool)
        if not keep.any():
            raise FormatError(f"no eigenvalues in sector {sector!r} (sectors: {sorted(set(map(str, sectors)))})")
        w, sectors = w[keep], [x for x, k in zip(sectors, keep) if k]
    if select:
        if labels is None:
            raise FormatError("select= needs the table layout (label columns)")
        mask = np.ones(w.size, dtype=bool)
        for c, v in select.items():
            if not (0 <= int(c) < labels.shape[1]):
                raise FormatError(f"select column {c} out of range for {labels.shape[1]} label columns")
            mask &= labels[:, int(c)] == float(v)
        w, labels = w[mask], labels[mask]
        if w.size == 0:
            raise FormatError(f"no lines match {select}")
    if n_states is not None:
        w = w[:n_states]
        labels = None if labels is None else labels[:n_states]
        sectors = None if sectors is None else sectors[:n_states]
    producer = {"name": "SPINPACK", "energy_file": os.path.abspath(energies), "layout": r["layout"],
                "layout_status": SPINPACK_LAYOUT_STATUS,
                "labels": None if labels is None else labels.tolist()}
    if sectors is not None:
        producer["sectors"] = sectors
    if definition is not None:
        producer["definition"] = read_spinpack_def(definition)
    producer.update(claim_kw.pop("producer", {}) or {})
    return Claim(w, None, operator=operator, kind=kind, window=window, states=states, producer=producer, **claim_kw)
