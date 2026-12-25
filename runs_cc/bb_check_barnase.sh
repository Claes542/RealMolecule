#!/bin/bash
# barnase as bb_check_barstar.sh: surface, RealQM pieces vs AMBER, HF/6-31G* pieces in the same embedding, then all against HF.
cd /Users/cgjoh/Development/H2O/runs_cc; export OMP_NUM_THREADS=3; PQR=$1
[ -f ref_chig/barnase_sad_surf.npz ] || python3 -W ignore sad_surf_fast.py ../molecules/barnase.json barnase
python3 -W ignore protein_vs_amber.py ../molecules/barnase.json "$PQR" ../molecules/frag_barnase dumps bb_barnase_ barnase > barnase_vs_amber.out 2>&1
cat barnase_vs_amber.out
P=$(python3 -c "import json;print(*[n for n,s in json.load(open('../molecules/frag_barnase/manifest.json'))['pieces']])")
nice python3 -W ignore hf_pieces_sample.py barnase $P > hf_pieces_barnase_all.out 2>&1
python3 -W ignore bb_compare.py barnase > bb_compare_barnase.out 2>&1
cat bb_compare_barnase.out
echo BARNASEDONE
