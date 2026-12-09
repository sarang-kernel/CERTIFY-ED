# File importers for other ED codes: HPhi, DiagHam, SPINPACK, ALPS

`certify_ed.claim_from_hphi`, `claim_from_diagham`, `claim_from_spinpack` and `claim_from_alps` read the output
files of these codes into a `Claim`. They live in `certify_ed/io/{hphi,diagham,spinpack,alps}.py`; each
module's docstring states which parts of the layout come from documentation and which are assumptions, and
every reader checks the file against the layout (header against file size, column counts, state numbering) and
raises `certify_ed.io.FormatError` naming the observed and the expected quantity when they disagree.

What none of the readers knows is the order of the code's basis states relative to a certify-ed `ModelSpec`
encoding (digit k of site i, site 0 most significant). The vectors are returned in the code's order; to run
S1 you supply the code's matrix in the same order (`operator=`) and, for a U(1) block, the state list in the
spec's encoding (`states=`). The ALPS reader is the exception: when the file carries the basis table written by
`SAVE_EIGENVECTORS=1`, the vectors are reordered into the spec encoding and the Claim gets the block's
`StateSet`. Without an operator, S2-S4 run against the spec's own matrix only when the vectors are in the spec
encoding; otherwise pass the operator.

| code | files | layout source | reader |
|---|---|---|---|
| HPhi | `##_energy.dat` (Lanczos/LOBCG keyword blocks), `Eigenvalue.dat` (full diagonalization), `##_eigenvec_&&_rank_$$.dat` (binary) | HPhi manual 3.5, file specification: energy.dat, Eigenvalue.dat, eigenvec.dat (the C `fwrite` sequence: `int` iterations, `unsigned long` local_size, `complex double` x (local_size + 1), first component unused), compared with the writer code of HPhi 3.7.2 (Eigenvalue.dat carries 10 decimals) | `read_hphi_energy`, `read_hphi_eigenvalue_file`, `read_hphi_eigenvec`, `claim_from_hphi(energy, eigenvectors="output/zvo_eigenvec_{state}_rank_{rank}.dat", operator=, states=)` |
| DiagHam | `*.vec` (binary), spectrum `*.dat` (text) | DiagHam wiki "Binary vectors" and the writer code (GitHub mirror guysoft/DiagHam, commit ed78a30e): little endian `int` dimension, then the doubles (Re, Im interleaved for a complex vector); the int -1 and an 8-byte dimension for vectors with 2^31 components or more. Spectrum: a comment line, a `#` line of column names ending in `E` (and `<H>` when written), one line per eigenvalue with the quantum numbers first | `read_diagham_vector`, `read_diagham_spectrum`, `claim_from_diagham(spectrum, vectors=[...], select={"2Sz": 0}, operator=, states=)` |
| SPINPACK | result lines of `spin`, energy text output, `daten.def` | No file specification exists. `layout="output"`: the `eigenvals=` and `E0=` result lines as printed in the SPINPACK 2.58a documentation examples (wrapped lists continue on lines of numbers only; `nud=` is the sector; a result line without `nud=`, such as a `sym_k=` sub-block line, has the sector None, and a claim from a file with more than one sector or such a line needs `sector=`; `claim_from_spinpack` does not read lines without `nud=`, so for a file of such lines only use `read_spinpack_energies` or the table layout). ASSUMED: `layout="table"` (energy in a text column, other columns are sector labels) and `layout="keyvalue"` (`E=<value>` tokens). `daten.def` parsed as key/value text for provenance only. Eigenvectors are not read | `read_spinpack_energies`, `read_spinpack_def`, `claim_from_spinpack(energies, layout=, select=, sector=, definition=)` |
| ALPS | `*.task*.out.h5` | pyalps layout `/spectrum/sectors/<n>/energies` and `quantumnumbers/<name>`; eigenvectors and basis tables (`eigenvectors/{shape,values}`, `basis/{shape,values}`) from the `SAVE_EIGENVECTORS` addition (ALPSim/ALPS PR 168) | `read_alps_spectrum`, `states_from_alps_basis`, `claim_from_alps(path, sector=0, spec=, operator=)` |

The Claim's `producer` record names the code, the files, the selected sector or lines, and for SPINPACK the
layout assumption (`layout_status`), so the certificate says what the import rested on.

## HPhi

```python
import certify_ed as ce
spec = ce.heisenberg_chain(16)                      # the model HPhi was given (standard mode: model = "Spin", L = 16)
claim = ce.claim_from_hphi("output/zvo_energy.dat", "output/zvo_eigenvec_{state}_rank_{rank}.dat",
                           operator=H_hphi, states=states, kind="lowest")
cert = ce.certify(claim, spec)
```

`H_hphi` is HPhi's matrix in HPhi's state order (for instance from `OutputHam=1`, read with
`certify_ed.io.read_operator` as Matrix Market) and `states` the `StateSet` of the block in the spec's encoding.
With MPI output the rank files of one state concatenate in rank order; `ranks=` pins their number. `n_states=`
keeps the first n of the `exct` states. The energies of the Lanczos / LOBCG output are the states HPhi
converged, in HPhi's order (`kind="lowest"` claims they are the lowest; S3 checks that).

## DiagHam

```python
claim = ce.claim_from_diagham("spin_1_2_periodicchain_n_6.dat",
                              vectors=[f"spin_1_2_periodicchain_n_6_sz_0_k_0.{i}.vec" for i in range(3)],
                              select={"2Sz": 0, "K": 0}, n_states=3, operator=H_diagham, states=states)
```

`select` keys are column names from the `#` header line or 0-based column indices; the energy is the column
named `E`, and a `<H>` column after it is not read as the energy. Without a line of names the energy is the last
column, so a file that has a `<H>` column and no names line gives <H> as the energy: keep the names line that
DiagHam writes. `read_diagham_spectrum` returns the index of the energy column as `energy_column`, and
`claim.producer["quantum_numbers"]` holds the columns before it (before 3.4.0 it held every column but the last,
which included `E` when `<H>` followed). One `.vec` file per selected eigenvalue, in order. `complex=True/False` forces the interpretation of a
vector file whose size would be ambiguous (it never is for dimension >= 1; the option exists for the record).

## SPINPACK

```python
claim = ce.claim_from_spinpack("ev.dat", layout="table", select={0: 0}, definition="daten.def", kind="subset")
claim = ce.claim_from_spinpack("spin.out", layout="output", sector="nud=2,3", states=ce.u1_state_set(spec, 2))
```

The default `kind` is `subset` because the assumed layout does not say that the file lists the lowest states in
order. The certificate's `claim.producer.layout_status` records that the layout is assumed. When a real SPINPACK
run is at hand, check the two layouts against it; the energy file can always be converted by one line into a
producer bundle (`docs/producer_bundle.md`) if neither matches.

## ALPS

```python
claim = ce.claim_from_alps("parm.task1.out.h5", sector=0, spec=spec)      # SAVE_EIGENVECTORS=1 output
cert = ce.certify(claim, spec)
```

The sector index is the position under `/spectrum/sectors`; `claim.producer.all_sector_quantumnumbers` lists
the quantum numbers of every sector so the right one can be chosen. `states_from_alps_basis` maps the basis
table assuming ALPS's local-state index equals the spec digit (spin-S sites listed Sz = -S .. S; occupation
numbers for bosons and fermions). Files without the basis table need `operator=` and `states=` as for HPhi.

## Tests

`tests/test_io_ed_codes.py` writes each format with the generators in `tests/fixtures/ed_codes.py` (which follow
the layouts above, including the assumed ones), round-trips a 6-site Heisenberg chain through `certify()` with
S1, S2, S3 CERTIFIED, checks the rejection of truncated and inconsistent files, and carries negative controls
(a planted energy or a swapped vector written into the producer's files is not certified). A test passing here
shows that reader and generator agree on the documented layout; it is not a test against the codes' own output.

`tests/test_io_ed_codes_real.py` reads files that come from the codes themselves; each folder under
`tests/fixtures/ed_codes_real` has a PROVENANCE.md with the program version, the input and the sha256 of each
file. What each reader was checked against in 3.4.0 (roadmap F-02):

| code | checked against | not checked |
|---|---|---|
| ALPS | output files of the ALPS 3.0.0 applications `fulldiag` and `sparsediag` (pyalps 3.0.0 wheel, Linux x86_64), a periodic spin 1/2 Heisenberg chain of 8 sites in the Sz = 0 block, eight momentum sectors: the energies of `fulldiag` are the block spectrum that certify-ed computes (to 1e-12), those of `sparsediag` the lowest of each sector; the quantum numbers (stored as text) and the `/parameters` group are read | eigenvectors and basis tables: ALPS 3.0.0 wrote neither although `SAVE_EIGENVECTORS = 1` was set, so `states_from_alps_basis` and the reordering are tested only on the synthetic layout |
| SPINPACK | the result lines printed in the SPINPACK 2.58a documentation (doc/example_lc5.html, doc/example_lc2-3.html): the eigenvalues of the three sectors of the periodic N = 5 chain agree with certify-ed's spectra to the 8 printed decimals | a run of `spin` (the build stopped at the compiler step); the `table` and `keyvalue` layouts remain assumptions |
| HPhi | the file specification of the manual and the writer code of HPhi 3.7.2 (the `fprintf` and `fwrite` calls); the synthetic files follow both | a run of HPhi (the build stopped at the configure step: the source archive lacks the StdFace submodule) |
| DiagHam | the wiki page on binary vectors and the writer code (GitHub mirror guysoft/DiagHam, commit ed78a30e): the spectrum header of two `#` lines, the `E` and `<H>` columns, the header of large vectors; the tests write files the way that code does | a run of DiagHam (only the base library was built) |

For HPhi, DiagHam and SPINPACK this is a test against the documented format and the writer code only; a
certificate made from their files rests on that, and the producer record names the layout used.
