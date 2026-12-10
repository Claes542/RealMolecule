#!/bin/bash
# 82 (2026-12-10): why does the multigrid at dv 10 diverge on a chignolin piece (fp_cap_r04_05, 'Numerical instability at step 50',
# also WITHOUT the AMBER embedding) and why does dv 5 land 29 mHa BELOW queue75's fa_cap_r04_05 (-40.210770)?
#  (1) dv 10 with beta=0 (no Pauli walls; their term 0.5 beta nface/h is EXPLICIT, ~5-30 au at h 0.1): stable? (short, no dump)
#  (2) dv 1.2 pcmg (= production dv): reproduces -40.210770?   (3) dv 5 pcmg with dump: indep E and dipole vs baseline.
R=/Users/cgjoh/Development/H2O/runs_cc
S=/private/tmp/claude-501/-Users-cgjoh-Development-H2O/ec531292-9ff8-4ec4-877b-d412946b52fd/scratchpad
B="mode=gen&betanowall=1&rcC=0.684&rcN=0.549&rcO=0.453&inner=1&conv=0.00003&blog=300&nmax=400&reset&betaiso=1&betamix=0.5&freezeat=250&win=100000&pc=5&pcmg=1&stopdrho=3e-5&normint=1&pot=direct&mg=1&h=0.1&box=18&mol=frag_chig/cap_r04_05&extq=frag_chig/cap_r04_05_envamb"
cd /Users/cgjoh/Development/H2O
kc() { for d in $(ps -axo command | grep -oE "user-data-dir=[^ ]*chprof\.[A-Za-z0-9]+" | sort -u | cut -d= -f2); do ps -axo pid,command | grep -F "user-data-dir=$d" | grep -v grep | awk '{print $1}' | xargs kill 2>/dev/null; rm -rf $d; done; }
n=q82_beta0_dv10; rm -f $R/$n.log; $R/run.sh "$B&beta=0&dv=10&chg=30" $R/$n.log 420; kc
echo "== beta0 dv10: steps logged $(grep -c 'Step ' $R/$n.log), last $(grep -oE 'Step [0-9]+: E=[-0-9.]+' $R/$n.log | tail -1)"
for v in "1.2 250" "5 60"; do set -- $v; n=q82_pcmg_dv$1; rm -f $R/$n.log*; t0=$(date +%s)
  $R/run.sh "$B&beta=1&betasc=$2&chg=$2&dv=$1&dump=$n" $R/$n.log 6000
  e=$(python3 tools/check_energy.py $n $S/dumps --iso --log=$R/$n.log 2>&1 | grep "E independent" | sed 's/.*K) //')
  echo "== pcmg dv $1 (betasc/chg $2): $(( $(date +%s) - t0 ))s $(grep -oE 'CONVERGED[^\"]* at step [0-9]+: <E>=[-0-9.]+' $R/$n.log | tail -1 | grep -oE 'step [0-9]+: <E>=[-0-9.]+') indep $e | $(grep -o 'mu_x=[^ ]* mu_y=[^ ]* mu_z=[^ \"]*' $R/$n.log | tail -1)"
done
echo "== baseline fa_cap_r04_05 (queue75, cheb pc5 dv1.2): step 2750 <E>=-40.210770 indep -39.66065 | mu (-0.6907, -0.6706, 2.9712) au"
echo Q82DONE
