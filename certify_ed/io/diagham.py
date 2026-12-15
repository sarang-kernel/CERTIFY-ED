"""Readers for DiagHam output (nick-ux.org/diagham), roadmap F-02.

Layouts (DiagHam wiki "Binary vectors", and the writer code of the DiagHam source: GitHub mirror
guysoft/DiagHam, commit ed78a30e2ec1ae013c6115fc6c9700854acaf0a5, files src/Vector/RealVector.cc,
src/Vector/ComplexVector.cc, src/GeneralTools/Endian.h, src/MainTask/GenericRealMainTask.cc and
Spin/src/Programs/GenericPeriodicSpinChain.cc; no file written by a DiagHam run was available):

  * Binary vectors `*.vec` (`RealVector::WriteVector`, `ComplexVector::WriteVector`): little endian; a 4-byte
    int, the dimension, then the components: dimension doubles for a real vector, 2 * dimension doubles with
    real and imaginary parts interleaved for a complex one (the source writes the block starting at
    `Components[0].Re` with length 2 * Dimension). A vector with 2^31 components or more has the int -1 and then
    an 8-byte long (LP64) with the dimension. The reader decides real against complex from the file size and
    refuses files whose size matches neither; `complex=True/False` forces the interpretation (still size
    checked).
  * Spectrum text files `*.dat` (`GenericRealMainTask::ExecuteMainTask` and `WriteResult`): a first `#` line
    with the program's comment (for the periodic spin chain `# periodic spin 1/2 chain with 8 sites`), a second
    `#` line with the column names (`# 2Sz K SzSym InvSym  E`, followed by ` <H>` when the program also wrote
    <H> = x^T H x for each vector), then one line per eigenvalue: the sector's quantum numbers, the energy at
    14 significant digits, and <H> when present. Later `#` lines (`# Lanczos terminated at step ...`) are
    comments. `read_diagham_spectrum` takes the column names from the last `#` line before the first data
    line whose number of names equals the number of columns, and the energy from the column named `E`
    (the last column when there are no names); `claim_from_diagham(..., select={"2Sz": 0})` keeps one sector.

The state order of a DiagHam basis relative to a certify-ed encoding is not established: as for HPhi, the
caller supplies the operator in DiagHam's order (`operator=`) and, for a U(1) block, the state list.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence

import numpy as np

from .formats import FormatError

__all__ = ["read_diagham_vector", "read_diagham_spectrum", "claim_from_diagham"]


def read_diagham_vector(path: str, complex: Optional[bool] = None, header_bytes: int = 4) -> np.ndarray:
    """Read a DiagHam binary vector. `header_bytes` is 4 (the int header of the source; the int -1 followed by
    an 8-byte dimension marks a vector with 2^31 components or more); 8 reads a bare 8-byte dimension (not a
    DiagHam layout; kept for files converted that way, size checked like the rest)."""
    if header_bytes not in (4, 8):
        raise ValueError("header_bytes must be 4 or 8")
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(header_bytes)
        if len(head) < header_bytes:
            raise FormatError(f"{path}: file too short ({size} bytes) for a {header_bytes}-byte dimension header")
        dim = int(np.frombuffer(head, dtype="<i4" if header_bytes == 4 else "<i8")[0])
        if dim == -1 and header_bytes == 4:
            large = f.read(8)
            if len(large) < 8:
                raise FormatError(f"{path}: dimension -1 (large vector) without the 8-byte dimension that follows")
            dim = int(np.frombuffer(large, dtype="<i8")[0])
            header_bytes = 12
        if dim <= 0:
            raise FormatError(f"{path}: dimension header {dim} (not a DiagHam vector header)")
        n_real = header_bytes + 8 * dim
        n_cplx = header_bytes + 16 * dim
        if complex is None:
            if size == n_real:
                complex = False
            elif size == n_cplx:
                complex = True
            else:
                raise FormatError(f"{path}: size {size} bytes is neither {n_real} (real, dimension {dim}) nor "
                                  f"{n_cplx} (complex, dimension {dim}); not a DiagHam vector, or truncated")
        else:
            want = n_cplx if complex else n_real
            if size != want:
                raise FormatError(f"{path}: size {size} bytes, expected {want} for a {'complex' if complex else 'real'} "
                                  f"vector of dimension {dim}")
        data = np.frombuffer(f.read(size - header_bytes), dtype="<f8")
    if complex:
        v = data[0::2] + 1j * data[1::2]
    else:
        v = np.array(data, dtype=np.float64)
    if not np.all(np.isfinite(v)):
        raise FormatError(f"{path}: non-finite components")
    return v


def read_diagham_spectrum(path: str) -> Dict[str, object]:
    """Parse a DiagHam spectrum text file: {'columns': [names or None], 'table': (n_lines x n_columns) float
    array, 'energy_column': index, 'energies': that column}. All data lines must have the same number of
    columns. The names come from the last `#` line before the first data line that has one name per column;
    the energy column is the one named `E`, else the last."""
    heads: List[List[str]] = []
    rows: List[List[float]] = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for ln, raw in enumerate(f, 1):
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                toks = line.lstrip("#").split()
                if toks and not rows and not all(_is_number(t) for t in toks):
                    heads.append(toks)
                continue
            toks = line.split()
            try:
                rows.append([float(t) for t in toks])
            except ValueError as e:
                raise FormatError(f"{path}:{ln}: non-numeric entry in {raw!r} ({e})") from e
    if not rows:
        raise FormatError(f"{path}: no data lines")
    width = {len(r) for r in rows}
    if len(width) != 1:
        raise FormatError(f"{path}: lines have different numbers of columns {sorted(width)}")
    table = np.array(rows, dtype=float)
    names = next((h for h in reversed(heads) if len(h) == table.shape[1]), None)
    ecol = names.index("E") if names is not None and "E" in names else table.shape[1] - 1
    return {"columns": names, "table": table, "energy_column": ecol, "energies": table[:, ecol].copy()}


def _is_number(t: str) -> bool:
    try:
        float(t)
        return True
    except ValueError:
        return False


def claim_from_diagham(spectrum: str, vectors: Optional[Sequence[str]] = None, select: Optional[Dict] = None,
                       operator=None, states=None, kind: str = "lowest", window=None, n_states: Optional[int] = None,
                       complex: Optional[bool] = None, **claim_kw):
    """Claim from a DiagHam spectrum file and optional binary vectors (one file per eigenvalue, in the order of
    the selected lines). `select` maps a column name (from the `#` header) or a 0-based column index to the value
    to keep, e.g. {"Sz": 0}; the lines are kept in file order (DiagHam writes them sorted by energy within a
    sector; `kind='lowest'` needs that order and `certify()` checks it)."""
    from ..certify import Claim
    sp_ = read_diagham_spectrum(spectrum)
    table, names, ecol = sp_["table"], sp_["columns"], sp_["energy_column"]
    mask = np.ones(table.shape[0], dtype=bool)
    for key, val in (select or {}).items():
        if isinstance(key, str):
            if names is None or key not in names:
                raise FormatError(f"{spectrum}: no column named {key!r} (header: {names})")
            col = names.index(key)
        else:
            col = int(key)
        if col >= ecol:
            raise FormatError(f"{spectrum}: column {col} is the energy column or beyond")
        mask &= table[:, col] == float(val)
    w = table[mask, ecol]
    if w.size == 0:
        raise FormatError(f"{spectrum}: no lines match {select}")
    if n_states is not None:
        w = w[:n_states]
    X = None
    if vectors is not None:
        vectors = list(vectors)
        if n_states is not None:
            vectors = vectors[:n_states]
        if len(vectors) != w.size:
            raise FormatError(f"{len(vectors)} vector files for {w.size} selected eigenvalues")
        cols = [read_diagham_vector(p, complex=complex) for p in vectors]
        dims = {c.size for c in cols}
        if len(dims) != 1:
            raise FormatError(f"vector dimensions differ between files: {sorted(dims)}")
        X = np.column_stack(cols)
    producer = {"name": "DiagHam", "spectrum_file": os.path.abspath(spectrum), "columns": names,
                "select": {str(k): v for k, v in (select or {}).items()},
                "quantum_numbers": table[mask][: w.size, :ecol].tolist()}
    if vectors is not None:
        producer["vector_files"] = [os.path.basename(p) for p in vectors]
    producer.update(claim_kw.pop("producer", {}) or {})
    return Claim(w, X, operator=operator, kind=kind, window=window, states=states, producer=producer, **claim_kw)
