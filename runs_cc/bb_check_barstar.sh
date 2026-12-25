#!/bin/bash
cd /Users/cgjoh/Development/H2O/runs_cc; export OMP_NUM_THREADS=3
P=$(python3 -c "import json;print(*[n for n,s in json.load(open('../molecules/frag_barstar/manifest.json'))['pieces']])")
nice python3 -W ignore hf_pieces_sample.py barstar $P > hf_pieces_barstar_all.out 2>&1
while pgrep -f protein_vs_amber.py > /dev/null; do sleep 20; done
python3 -W ignore bb_compare.py barstar > bb_compare_barstar.out 2>&1
cat barstar_vs_amber.out bb_compare_barstar.out
