#!/bin/bash
# 166 (2026-12-27): RealQM on the SH2 peptide QpYEEIP with (frag_pyeei, -4) and without (frag_yeei, -2) the phosphate.
#  11 MFCC pieces per form, AMBER embedding (pTyr fitted by the AMBER recipe, tools/fit_residue_pqr.py), direct path,
#  two-phase protocol of queue136/138 with betamix 0.3 (0.5 oscillated on 6 phospho-chignolin pieces). NOT whole on the
#  local path: that never converged for chignolin and fails its check against direct (project_local_path_plan).
#  Boxes: extent + 9 bohr, h 0.1; frag_r02 (the tyrosine; out of memory in box 32) turned along the cube diagonal
#  (rotate_piece.py, frag_r02R, same rotation in both forms), box 25.3 h 0.11 in BOTH forms so the difference is clean.
#  Dumps sy_<piece> (plain) and sp_<piece> (phospho). frag_r02 first: it carries the answer and is the largest.
R=/Users/cgjoh/Development/H2O/runs_cc; T=/Users/cgjoh/.claude/jobs/0aa8f264/tmp; WT=/Users/cgjoh/Development/H2O/.claude/worktrees/pcmg
S=$R; L=$R/logs166; mkdir -p $L
for f in yeei pyeei; do mkdir -p $WT/molecules/frag_$f; cp $R/../molecules/frag_$f/*.json $WT/molecules/frag_$f/; done
G0="mode=gen&betanowall=1&rcC=0.684&rcN=0.549&rcO=0.453&inner=1&conv=0.00003&blog=300&nmax=400&reset&beta=1&betaiso=1&win=100000&pc=5&normint=1&pot=direct&mg=1&betamix=0.3"
TOT=0
piece() { local fd=$1 pre=$2 p=$3 box=$4 hh=$5 n1=${2}1_$3 n2=${2}_$3 t0=$(date +%s)
  grep -q DUMPED $L/$n2.log 2>/dev/null && return
  while [ $(df -k / | awk 'NR==2{print $4}') -lt 3000000 ]; do sleep 300; done   # pause below 3 GB free
  local GG="$G0&h=$hh&box=$box&mol=$fd/$p&extq=$fd/${p}_envamb"
  rm -f $L/$n1.log* $L/$n2.log*
  $T/run_wt.sh "$GG&betasc=50&chg=50&dv=1.2&freezeat=250&stopdrho=1e-2&dump=$n1" $L/$n1.log 6000; local t1=$(( $(date +%s) - t0 ))
  if ! grep -q DUMPED $L/$n1.log; then echo "== $n1 NO DUMP after $t1 s, piece skipped"; return; fi
  mkdir -p $WT/runs_cc/seeds; for x in meta psi lab; do cp $S/dumps/$n1.$x $WT/runs_cc/seeds/$n1.$x; done
  $T/run_wt.sh "$GG&betasc=10&chg=10&pcmg=1&dv=10&mgcyc=1&seed=$n1&fixed=1&stopdrho=1e-4&stopref=1.2&dump=$n2" $L/$n2.log 6000
  if grep -q DUMPED $L/$n2.log; then rm -f $S/dumps/$n1.* $WT/runs_cc/seeds/$n1.* $S/dumps/$n2.K; fi
  local t=$(( $(date +%s) - t0 )); TOT=$((TOT + t))
  echo "== $n2 box $box h $hh $t s (phase 1 $t1 s) $(grep -oE 'CONVERGED[^\"]* at step [0-9]+: <E>=[-0-9.]+' $L/$n2.log | tail -1 | grep -oE 'step [0-9]+: <E>=[-0-9.]+') $(grep -c DUMPED $L/$n2.log) dump $(grep -oE 'drho [-0-9.e]+' $L/$n2.log | tail -1)"; }
both() { piece frag_pyeei sp $1 $2 $3 < /dev/null; piece frag_yeei sy $1 $2 $3 < /dev/null; }
both frag_r02R 25.3 0.11
both frag_r03 24 0.1; both frag_r04 24 0.1; both frag_r05 24 0.1; both frag_r01 22 0.1; both frag_r06 22 0.1
for c in 01_02 02_03 03_04 04_05 05_06; do both cap_r$c 18 0.1; done
echo "== PIECES TOTAL $TOT s"; echo Q166DONE
