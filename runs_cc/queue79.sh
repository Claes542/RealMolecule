#!/bin/bash
# 79 (2026-12-09): CHIRALITY in the current construction (pair rule + Pauli walls, mode=gen, the queue77/78 protocol
# unchanged). Free-wall CH4 FLATTENED to a square (project_ch4_free_walls_flatten), i.e. a free-wall carbon has no stereocentre.
# (1) CH4 along the Td -> D4h path at fixed C-H (molecules/chiral/ch4_th*, tools/chiral_build.py; sector frame follows the
#     geometry exactly, residual 0): is the tetrahedron the minimum, and by how much? Reference: runs_cc/chiral_ref.py ->
#     ref_chiral/ (CCSD(T)/aug-cc-pVTZ at the same points).
# (2) Mirror control: 1-aminoethanol, both enantiomers (aeth_a/b): equal by symmetry, so dE measures grid bias only.
# (3) Release: CH4 started 12 deg past Td (ch4_rel, angles 98.98/133.47), ?rx=1 moves the bare protons only (C fixed):
#     does it return to 109.47? (rx_angles.py: angle spread, first vs last).
# NH3 inversion NOT run: the D2d sector frame fits planar NH3 only to 20.3 deg (pyramid 3.1) -> unlike constructions.
R=/Users/cgjoh/Development/H2O/runs_cc
S=/private/tmp/claude-501/-Users-cgjoh-Development-H2O/ec531292-9ff8-4ec4-877b-d412946b52fd/scratchpad
until grep -q Q78DONE $R/queue78.out 2>/dev/null; do sleep 60; done
A="mode=gen&betanowall=1&rcC=0.684&rcN=0.549&rcO=0.453&inner=1&conv=0.00003&blog=300&nmax=400&reset&h=0.1&box=20&beta=1&betaiso=1&betasc=250&betamix=0.5&chg=250&freezeat=250&win=100000&dv=1.2&pc=5&stopdrho=3e-5&normint=1&pot=direct&mg=1"
for f in ch4_th54.74 ch4_th62.00 ch4_th70.00 ch4_th80.00 ch4_th89.50 aeth_a aeth_b; do n=c79_${f//./p}; rm -f $R/$n.log*
  $R/run.sh "$A&mol=chiral/$f&dump=$n" $R/$n.log 8000
  e=$(cd /Users/cgjoh/Development/H2O; python3 tools/check_energy.py $n $S/dumps --iso --log=$R/$n.log 2>&1 | grep "E independent" | sed 's/.*K) //')
  echo "== $f solver $(grep -oE '<E>=[-0-9.]+' $R/$n.log | tail -1) indep $e | $(grep -o 'worst frame residual [0-9.]* deg | bonds (bohr) [^"]*' $R/$n.log | head -1 | cut -c1-160)"
done
n=c79_ch4_rel; rm -f $R/$n.log*
$R/run.sh "$A&mol=chiral/ch4_rel&rx=1&rxn=80&rxrelax=20&rxfollow=1&rxwall=50&dump=$n" $R/$n.log 8000
echo "== ch4_rel (release)"; grep -oE '"RX (start|done|converged|stopped|failed|WARNING|follow)[^"]*' $R/$n.log | head -8
grep -o '"RX n=[^"]*' $R/$n.log | tail -1 | cut -c1-200
(cd $R; python3 rx_angles.py $R/$n.log)
echo Q79DONE
