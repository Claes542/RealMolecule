#!/bin/bash
# 165 (2026-12-26): does ONE PHOSPHATE change the encounter rate? Src SH2 domain (1SPS chain C, AMBER charges) and its
# peptide QpYEEIP (chain F -1..4) with and without the phosphate, HF/6-31G* ESP charges on the peptide (bd_prep_sh2.py).
# Same encounter criterion for both forms: 37 native polar pairs that do not involve the phosphate.
# Four sets x two salts, 20000 trajectories each; then a step and sphere-size check on the phosphorylated form.
cd /Users/cgjoh/Development/H2O/runs_cc
for I in 0.15 0.05; do for s in ptr_hf tyr_hf ptr_none tyr_none; do ./bd/bd_pair bd/sh2_$s.txt $I 20000 80 200 11; done; done
BD_DT=0.5 ./bd/bd_pair bd/sh2_ptr_hf.txt 0.15 10000 80 200 12 | sed 's/^/dt0.5 /'
./bd/bd_pair bd/sh2_ptr_hf.txt 0.15 20000 100 300 13 | sed 's/^/b100 /'
echo Q165DONE
