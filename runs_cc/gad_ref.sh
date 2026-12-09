#!/bin/bash
# 2026-12-09: wB97X/def2-TZVP reference densities for the GAD65 site states (CPU), after the Zundel CCSD(T) references.
R=/Users/cgjoh/Development/H2O/runs_cc; M=/Users/cgjoh/Development/H2O/molecules/gad
until [ $(ls $R/ref_zundel/*.out 2>/dev/null | wc -l) -ge 22 ]; do sleep 60; done
mkdir -p $R/ref_gad
for n in gad65_quin_A gad65_quin_B gad65_ald_A gad65_ket_A gad65_ald_B gad65_ket_B gad67_quin_A gad67_quin_B gad67_ald_A gad67_ket_A gad67_ald_B gad67_ket_B; do
  [ -f $R/ref_gad/${n}_dm.npy ] || OMP_NUM_THREADS=6 python3 $R/ref_protein.py $M/$n.json $R/ref_gad/$n def2-tzvp wb97x 2>&1 | grep -v Warn | tail -1
done
echo GADREFDONE
