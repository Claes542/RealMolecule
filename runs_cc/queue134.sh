#!/bin/bash
# 134 (2026-12-15): BARNASE-BARSTAR pieces for protein-pair Brownian dynamics. 1BRS (RCSB): barnase chain B (complete,
#  1727 atoms, +2), barstar chain F (all residues; 6 side chains rebuilt by PDB2PQR 3.6.2, AMBER, PROPKA pH 7; 1432 atoms, -6).
#  MFCC pieces (tools/mfcc_frag.py), embedded in AMBER charges (envamb), protocol of queue132 (two-phase, pcmg b680751).
#  Box = piece extent + 9 bohr (>= 18), the chignolin rule; h 0.1, h 0.12 for box >= 28 (as chignolin frag_r09).
#  Barstar first (177 pieces), then barnase (219). Waits for queue133 (CPU DFT timing) and queue135 (villin pieces, same GPU) to finish.
R=/Users/cgjoh/Development/H2O/runs_cc; T=/Users/cgjoh/.claude/jobs/0aa8f264/tmp; WT=/Users/cgjoh/Development/H2O/.claude/worktrees/pcmg
S=/Users/cgjoh/Development/H2O/runs_cc   # 2026-12-17 RERUN after the reboot wiped /private/tmp (260 dumps lost; old logs in logs134_lost, old summary queue134_lost.out)
until grep -q Q133DONE $R/queue133.out 2>/dev/null && grep -q Q135DONE $R/queue135.out 2>/dev/null; do sleep 60; done
G="mode=gen&betanowall=1&rcC=0.684&rcN=0.549&rcO=0.453&inner=1&conv=0.00003&blog=300&nmax=400&reset&beta=1&betaiso=1&betamix=0.5&win=100000&pc=5&normint=1&pot=direct&mg=1"
TOT=0
piece() { local prot=$1 p=$2 box=$3 hh=$4 n1=bb1_$1_$2 n2=bb_$1_$2 t0=$(date +%s)
  if grep -q DUMPED $R/logs134/$n2.log 2>/dev/null; then return; fi
  while [ -f $R/PAUSE_GPU ]; do sleep 60; done   # 2026-12-19: other GPU work (regress_molecule.sh) holds the GPU while this file exists
  while [ $(df -k / | awk 'NR==2{print $4}') -lt 3000000 ]; do sleep 300; done   # pause below 3 GB free
  local GG="$G&h=$hh&box=$box&mol=frag_$prot/$p&extq=frag_$prot/${p}_envamb"
  [ $prot/$p = barstar/cap_r58_59 ] && GG="${GG/betamix=0.5/betamix=0.3}"   # phase 1 oscillated at 0.5 (first run)
  $T/run_wt.sh "$GG&betasc=50&chg=50&dv=1.2&freezeat=250&stopdrho=1e-2&dump=$n1" $R/logs134/$n1.log 6000; local t1=$(( $(date +%s) - t0 ))
  mkdir -p $WT/runs_cc/seeds; for x in meta psi lab; do cp $S/dumps/$n1.$x $WT/runs_cc/seeds/$n1.$x; done
  $T/run_wt.sh "$GG&betasc=10&chg=10&pcmg=1&dv=10&mgcyc=1&seed=$n1&fixed=1&stopdrho=1e-4&stopref=1.2&dump=$n2" $R/logs134/$n2.log 6000
  local t=$(( $(date +%s) - t0 )); TOT=$((TOT + t))
  # 2026-12-16 disk (full at 08:27, a villin dump failed): after a phase-2 dump keep only meta, psi and lab.gz
  if grep -q DUMPED $R/logs134/$n2.log; then rm -f $S/dumps/$n1.* $WT/runs_cc/seeds/$n1.* $S/dumps/$n2.K; gzip -1 -f $S/dumps/$n2.lab; fi
  echo "== $n2 box $box h $hh $t s (phase 1 $t1 s) $(grep -oE 'CONVERGED[^\"]* at step [0-9]+: <E>=[-0-9.]+' $R/logs134/$n2.log | tail -1 | grep -oE 'step [0-9]+: <E>=[-0-9.]+') $(grep -c DUMPED $R/logs134/$n2.log) dump $(pmset -g ps | grep -c AC)"; }
mkdir -p $R/logs134
while read prot p box hh; do piece $prot $p $box $hh < /dev/null; done < $R/bb_pieces.txt
echo "== PIECES TOTAL $TOT s"
echo Q134DONE
