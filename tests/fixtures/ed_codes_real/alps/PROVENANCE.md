# ALPS 3.0.0 output files (real, roadmap F-02)

Produced on 3 December 2026 on the Linux host of the project (Ubuntu 24.04, x86_64) with the ALPS 3.0.0 applications
of the `pyalps` 3.0.0 wheel from PyPI (`pyalps-3.0.0-cp312-cp312-manylinux_2_28_x86_64.whl`, installed with
`uv pip install pyalps==3.0.0` into a Python 3.12 environment), by the script below (`run_alps.py`), which writes the
input files with `pyalps.writeInputFiles` and runs `sparsediag` and `fulldiag` through `pyalps.runApplication`. The
model is the spin-1/2 Heisenberg chain of 8 sites (ALPS `chain lattice`, periodic, J = 1) with Sz conserved and
Sz_total = 0, the block of certify-ed's `heisenberg_chain(8)` with 4 up spins. Both applications split the block by
momentum: 8 sectors. `sparsediag` writes the 4 lowest energies of each sector, `fulldiag` all 70 energies of the
block. `SAVE_EIGENVECTORS = 1` was given; the 3.0.0 applications accept it and write no eigenvector or basis datasets.

| file | bytes | SHA-256 |
|---|---|---|
| `parm_sparsediag.task1.out.h5` | 29978 | `b57af0ed0a0c7fd365cb44b359aadd45b7c955f1764b81c54b1a3b43b5834729` |
| `parm_fulldiag.task1.out.h5` | 30302 | `8a89edca285e8049fb9446da7159f89f5f76d5e8df111a5ed41bed835fee28fa` |

`run_alps.py` (SHA-256 `fa7a509536f9a2929b365328c851948ef78618a747bddf852740fe1d57e5203e`):

```python
import pyalps, sys
for app, extra in (("sparsediag", {"NUMBER_EIGENVALUES": 4, "SAVE_EIGENVECTORS": 1}), ("fulldiag", {"SAVE_EIGENVECTORS": 1})):
    parms = [dict({"LATTICE": "chain lattice", "MODEL": "spin", "local_S": 0.5, "J": 1, "L": 8,
                   "CONSERVED_QUANTUMNUMBERS": "Sz", "Sz_total": 0}, **extra)]
    f = pyalps.writeInputFiles("parm_" + app, parms)
    try:
        r = pyalps.runApplication(app, f)
        print(app, "returned", r)
    except Exception as e:
        print(app, "FAILED", repr(e))
```

`tests/test_io_ed_codes_real.py` reads both files with `certify_ed.io.alps`, compares the energies with the spectrum
of the same block built by certify-ed, and certifies the lowest energies of the file (with eigenvectors of the block
from a second route, since the files hold none).
