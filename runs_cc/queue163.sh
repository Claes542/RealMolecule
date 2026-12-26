#!/bin/bash
# 163 (2026-12-26): association rate of barnase-barstar by Brownian dynamics (bd_pair.c) with five charge sets, 0.05 and 0.15 M salt.
# Then: step 0.5 ps against 1 ps, and start/escape spheres 100/300 A against 80/200 A, for the AMBER set (does the method depend on them?).
cd /Users/cgjoh/Development/H2O/runs_cc
for I in 0.15 0.05; do for s in none net amber ref rq; do ./bd/bd_pair bd/$s.txt $I 12000 80 200 11; done; done
BD_DT=0.5 ./bd/bd_pair bd/amber.txt 0.15 6000 80 200 12 | sed 's/^/dt0.5 /'
./bd/bd_pair bd/amber.txt 0.15 12000 100 300 13 | sed 's/^/b100 /'
echo Q163DONE
