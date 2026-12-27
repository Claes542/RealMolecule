#!/bin/bash
# 167 (2026-12-27): after queue166 (RealQM peptide pieces): charges fitted to RealQM's potential on the points of the HF fit
#  (pep_rq_charges.py, with HF on the same pieces and whole as references), then the encounter rates of queue165 with them.
#  Same seed, trajectories and salts as queue165, so the HF and uncharged rows there are the comparison.
cd /Users/cgjoh/Development/H2O; R=runs_cc
until grep -q Q166DONE $R/queue166.out 2>/dev/null; do sleep 30; done
for k in ptr tyr; do OMP_NUM_THREADS=4 python3 -W ignore $R/pep_rq_charges.py $k || { echo "charges $k FAILED"; echo Q167DONE; exit 1; }; done
python3 -W ignore $R/bd_prep_sh2.py; cd $R
for I in 0.15 0.05; do for s in ptr_rq tyr_rq; do ./bd/bd_pair bd/sh2_$s.txt $I 20000 80 200 11; done; done
echo Q167DONE
