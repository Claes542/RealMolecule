#!/bin/bash
# 86 (2026-12-11): speed fixes 1 + 3.
# A (worktree-pcmg 0e667e3 served on :8770): multigrid preconditioner with the Pauli wall term IMPLICIT (on M's diagonal),
#   chignolin cap_r04_05 (AMBER-embedded), which diverged at dv 10 (queue81) and lagged at dv 5 (queue82). Outer loops in
#   pseudo-time (betasc = chg = 250*1.2/dv). mgcyc = potential V-cycles per step (1 = before; 3 = potentials keep pace).
#   Baseline queue75 fa_cap_r04_05: indep -39.66065, mu (-0.6907,-0.6706,2.9712) au, 2750 steps, 721 s.
# B (main, production protocol of queue77): Zundel R(O-O) 2.8 A scan, each point SEEDED from the previous point's converged
#   state (?seed=), so walls carry over instead of re-forming. queue77 (unseeded): barrier 17.1, neighbours jump 5-10 kcal/mol.
R=/Users/cgjoh/Development/H2O/runs_cc; T=/Users/cgjoh/.claude/jobs/0aa8f264/tmp
S=/private/tmp/claude-501/-Users-cgjoh-Development-H2O/ec531292-9ff8-4ec4-877b-d412946b52fd/scratchpad
cd /Users/cgjoh/Development/H2O
rep() { local n=$1 lg=$2; local e=$(python3 tools/check_energy.py $n $S/dumps --iso --log=$lg 2>&1 | grep "E independent" | sed 's/.*K) //')
  echo "== $n $3 $(grep -oE 'CONVERGED[^\"]* at step [0-9]+: <E>=[-0-9.]+' $lg | tail -1 | grep -oE 'step [0-9]+: <E>=[-0-9.]+') indep $e | $(grep -o 'mu_x=[^ ]* mu_y=[^ ]* mu_z=[^ \"]*' $lg | tail -1) | steps logged $(grep -c 'Step ' $lg)"; }
P="mode=gen&betanowall=1&rcC=0.684&rcN=0.549&rcO=0.453&inner=1&conv=0.00003&blog=300&nmax=400&reset&beta=1&betaiso=1&betamix=0.5&freezeat=250&win=100000&pc=5&pcmg=1&stopdrho=3e-5&normint=1&pot=direct&mg=1&h=0.1&box=18&mol=frag_chig/cap_r04_05&extq=frag_chig/cap_r04_05_envamb"
for v in "10 30 1" "10 30 3" "5 60 3"; do set -- $v; n=q86_cap_dv$1_cyc$3; rm -f $R/$n.log*; t0=$(date +%s)
  $T/run_wt.sh "$P&dv=$1&betasc=$2&chg=$2&mgcyc=$3&dump=$n" $R/$n.log 3000
  rep $n $R/$n.log "$(( $(date +%s) - t0 ))s"
done
echo "== baseline fa_cap_r04_05 (queue75): 721 s, step 2750, indep -39.66065 | mu (-0.6907, -0.6706, 2.9712) au"
A="mode=gen&betanowall=1&rcC=0.684&rcN=0.549&rcO=0.453&inner=1&conv=0.00003&blog=300&nmax=400&reset&h=0.1&box=20&beta=1&betaiso=1&betasc=250&betamix=0.5&chg=250&freezeat=250&win=100000&dv=1.2&pc=5&stopdrho=3e-5&normint=1&pot=direct&mg=1"
prev=""
for d in 0.95 1.00 1.05 1.10 1.15 1.20 1.25 1.30 1.35 1.40; do f=z_R2.80_d$d; n=zs86_R2.80_d$d; rm -f $R/$n.log*; t0=$(date +%s)
  sd=""; if [ -n "$prev" ]; then for x in meta psi lab; do cp $S/dumps/$prev.$x $R/seeds/$prev.$x; done; sd="&seed=$prev"; fi
  $R/run.sh "$A&mol=zundel/$f$sd&dump=$n" $R/$n.log 8000
  rep $n $R/$n.log "$(( $(date +%s) - t0 ))s"; prev=$n
done
echo Q86DONE
