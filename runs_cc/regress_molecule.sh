#!/bin/bash
# regress_molecule.sh (2026-12-19): REGRESSION AND CORRECTNESS SUITE for molecule.js (via h2_beta.html), served from the
# production worktree (.claude/worktrees/pcmg, http://127.0.0.1:8770, dumps by tools/dump_server.py to runs_cc/dumps).
# Each test is a run + (where it matters) tools/check_energy.py on its dump. regress_summary.py then prints PASS / FAIL / DIAG
# per check and compares every number with regress_baseline.json (written on the first run; later runs flag changes).
#   exact limits      : H atom h ladder -> -0.5 (error must shrink with h)
#   exact properties  : size consistency He2(R=10) = 2 He, H2(R=10) = 2 H on the same mesh; formaldehyde invariant under a
#                       shift off the grid and under rotation
#   two paths agree   : formaldehyde pot=direct vs pot=local
#   independent check : check_energy.py (T, V_eK, V_ee, V_KK from psi and labels only) against the solver's E
#   reproducibility   : formaldehyde -22.518502 (realqm_bench, M4 reference)
#   diagnostics       : He h ladder against HF -2.8617 (softened kernel, known gap); H2 2split R ladder and E(R) slope
# usage: bash regress_molecule.sh [quick]     quick = h 0.1 only (about 30 min); full about 2-3 h of GPU.
R=/Users/cgjoh/Development/H2O/runs_cc; T=/Users/cgjoh/.claude/jobs/0aa8f264/tmp; WT=/Users/cgjoh/Development/H2O/.claude/worktrees/pcmg
L=$R/logs_regress; mkdir -p $L; D=$R/dumps
cp $R/../molecules/formaldehyde*.json $WT/molecules/
SMALL="nmax=200&inner=1&win=2000&conv=0.00003&blog=120&reset&curv=0"
G="mode=gen&betanowall=1&rcC=0.684&rcN=0.549&rcO=0.453&inner=1&conv=0.00003&blog=300&nmax=400&reset&beta=1&betaiso=1&betasc=250&betamix=0.5&chg=250&freezeat=250&win=100000&dv=1.2&stopdrho=3e-5&h=0.1&box=16&pc=5&normint=1&mg=1"
run() {   # run <name> <query> <timeout s>: fresh log, dump=rg_<name>, then the independent energy check
  local n=rg_$1; rm -f $L/$n.log* $D/$n.*
  $T/run_wt.sh "$2&dump=$n" $L/$n.log $3
  [ -f $D/$n.meta ] && python3 $R/../tools/check_energy.py $n $D > $L/$n.chk 2>&1
  echo "== $n $(grep -oE '<E>=[-0-9.]+' $L/$n.log | tail -1) $(grep -c DUMPED $L/$n.log) dump $(grep -oE 'diff [-+0-9.]+' $L/$n.chk 2>/dev/null)"; }
HS="0.1 0.07 0.05"; [ "$1" = quick ] && HS="0.1"
for hh in $HS; do
  run h_h$hh  "mode=h&h=$hh&box=10&$SMALL" 6000
  run he_h$hh "mode=h&Z=2&h=$hh&box=10&$SMALL" 6000
  run h2_R1.4_h$hh "mode=h2&R=1.4&h=$hh&box=12&$SMALL" 6000
done
# size consistency on one mesh (h 0.1, box 22; atoms at +-5 bohr, an integer number of cells from the centre)
run h_box22   "mode=h&h=0.1&box=22&$SMALL" 6000
run he_box22  "mode=h&Z=2&h=0.1&box=22&$SMALL" 6000
run h2_R10    "mode=h2&R=10&h=0.1&box=22&$SMALL" 6000
run he2_R10   "mode=he2&R=10&h=0.1&box=22&$SMALL" 6000
# E(R) slope of H2 at R 1.4 (h 0.1): finite difference against any force the page prints
run h2_R1.35  "mode=h2&R=1.35&h=0.1&box=12&$SMALL" 6000
run h2_R1.45  "mode=h2&R=1.45&h=0.1&box=12&$SMALL" 6000
# formaldehyde: reference, shifted, rotated, local path
run fa_ref    "$G&mol=formaldehyde&pot=direct" 6000
run fa_shift  "$G&mol=formaldehyde_shift&pot=direct" 6000
run fa_rot    "$G&mol=formaldehyde_rot&pot=direct" 6000
run fa_local  "$G&mol=formaldehyde&pot=local&locbox=1&locwall=1000" 6000
python3 $R/regress_summary.py $L $R/regress_baseline.json | tee $L/summary_$(date +%Y%m%d_%H%M).txt
echo REGRESSDONE
