#!/bin/bash
# 164 (2026-12-26): barnase-barstar rate with ALPHAFOLD structures, AMBER charges and no charges (bd_prep_af.py), as queue163. After Q163DONE.
cd /Users/cgjoh/Development/H2O/runs_cc; until grep -q Q163DONE queue163.out; do sleep 20; done
for I in 0.15 0.05; do for s in af_none af_amber; do ./bd/bd_pair bd/$s.txt $I 12000 80 200 11; done; done
echo Q164DONE
