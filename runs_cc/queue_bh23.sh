#!/bin/bash
# 2026-12-29: BORON AS 2+3 -- three ONE-ELECTRON valence cells (splitType 14), against the same construction
# with the two non-bonding electrons as ONE 2hom cell. Same solid angles in both, so the only difference is
# whether those two electrons share a domain. frame14 makes the atom's sectors type-14 cells; lpsplit splits the
# 2e lone-pair sector into two one-electron halves; ld=60 is the value that makes the three cells EQUIVALENT
# (the lone-pair sector sits opposite the only bond, so halves at 180 +- 60 land at 120 and 240) -- geometry,
# not a fit. WALL: the CONSTANT Pauli wall beta = sqrt(-2 eps) per domain, reset every 250 steps. The per-cell
# form was refuted on water, ammonia and CH4 (2026-12-29): it charges nothing where V < eps, which is most of an
# interior wall. betanowall=1: walls move by density continuity, the adopted law. normint=1 and pc: without them
# the direct-path V_ee sits ~1 % high at convergence (project_vee_lag_psi_hold).
# r_c 1.08 is carried from the PLANE-split atom and is wrong for this partition -- refit against
# -(IE1+IE2+IE3) = -2.6233 before quoting any boron energy. The dipole is the observable this run is for.
R=/Users/cgjoh/Development/H2O/runs_cc
# wait for EVERY other queue to finish, not just for a gap between two of its runs
while pgrep -f "queue6.sh" >/dev/null || pgrep -f "queue_bcone.sh" >/dev/null || pgrep -f "run.sh mode=" >/dev/null; do sleep 30; done
CC() { echo "inner=1&win=2000&conv=0.00003&blog=120&nmax=400&reset&box=16&h=0.1&beta=1&betasc=250&betamix=0.5&betaiso=1&betanowall=1&freezeat=250&mg=1&dv=1.2&pc=5&normint=1&pot=direct"; }
rep() { echo "== $1 $(grep -E 'CONVERGED [a-z]' $R/$1.log | grep -o 'E=[-0-9.]*' | head -1) | $(grep 'CONVERGED h2_' $R/$1.log | grep -oE 'mu_x=[^\"]*' | tail -1)"; grep -h -i -o '"[^"]*rror[^"]*' $R/$1.log | head -2; }
run() { $R/run.sh "$1&$(CC)&dump=$2" $R/$2.log $3; rep $2; }
run "mode=gen&frame14=1&lpsplit=1&ld=60&mol=bh&rcB=1.08" bh23_split 30000   # three one-electron cells
run "mode=gen&frame14=1&mol=bh&rcB=1.08"                 bh23_ctrl  30000   # same sectors, one 2hom lone pair
echo BH23DONE
