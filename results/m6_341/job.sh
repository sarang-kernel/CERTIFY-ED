set -u
W=/data/ruchita-v2/runs/m6r341; cd $W/repo
PY=/data/ruchita-v2/runs/certify-ed-ev341-20261216/venv311/bin/python
export PYTHONPATH=$W/repo; unset PYTHONSAFEPATH
( export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; $PY experiments/m6_spectral_bounds.py $W/ring --N 8 10 12 14 16 --K 32 64 128 256 > $W/ring.log 2>&1; echo "ring exit $?" >> $W/ring.log ) &
( export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8; $PY experiments/m6_square_lattice.py $W/sq0 --J2 0.0 > $W/sq0.log 2>&1; echo "sq0 exit $?" >> $W/sq0.log ) &
( export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8; $PY experiments/m6_square_lattice.py $W/sq05 --J2 0.5 > $W/sq05.log 2>&1; echo "sq05 exit $?" >> $W/sq05.log ) &
wait; echo ALLDONE > $W/done.txt
