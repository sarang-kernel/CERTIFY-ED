code: certify-ed 3.5.0, commit 1fbe8c2
host: Linux, 208 logical CPUs, shared; ring OMP/OPENBLAS threads 1, square lattice 8; run 2026-12-24
commands: experiments/m6_spectral_bounds.py ring --N 8 10 12 14 16 --K 32 64 128 256
          experiments/m6_square_lattice.py sq0 --J2 0.0 ; experiments/m6_square_lattice.py sq05 --J2 0.5
mk.py writes numbers_m6.tex from the three records
