#!/usr/bin/env python3
"""FREE-ATOM SYMMETRY GATE (2026-12-30).

A free atom has no dipole. If a construction's heavy atom, solved ALONE in the very partition the
molecule gives it, carries one, that artefact enters every molecular charge distribution built on it.
BH on 2026-12-30: across four constructions the free boron atom's own dipole spanned 0.042 to 3.811 D
while mu(BH) - mu(atom) stayed inside 0.124-0.337 D, so every BH dipole on record was measuring the
atom. This gate is the cheap necessary condition that would have caught it: one run per atom TYPE.

  1. run the molecule once with &gendump=1          -> GENATOM lines in its log
  2. python3 atom_gate.py <molecule.log>            -> one query per distinct heavy-atom construction
  3. run those, read |mu|: a free atom must give 0.

The atom's own occupancy of a sector is its KERNEL SHARE, not the sector's electron count: a bond pair
holds 2 e of which the partner supplies one, a lone pair's 2 e are both the atom's, and the shares sum
to the valence, so the rebuilt atom is neutral. Verified: the partition BH gives boron, rebuilt this
way, reproduces mode=cells&mol=B to all printed digits (-2.61780 at r_c 0.90).
"""
import sys, re, math
from collections import defaultdict

def parse(path):
    at = defaultdict(list)
    for ln in open(path, errors='replace'):
        if 'GENATOM' not in ln: continue
        f = dict(re.findall(r'(\w+)=([^\s"]+)', ln[ln.index('GENATOM'):]))
        at[(f['el'], int(f['atom']))].append(
            dict(idx=int(f['idx']), e=float(f['e']), share=float(f['share']), rc=float(f['rc']),
                 pair=int(f['pair']), d=[float(x) for x in f['dir'].split(',')], kind=f.get('kind', '')))
    return at

def signature(cells):
    """what makes two atoms the SAME construction: element aside, the shares and the mutual angles."""
    ang = sorted(round(math.degrees(math.acos(max(-1.0, min(1.0,
            sum(a['d'][k] * b['d'][k] for k in range(3)))))), 1)
          for i, a in enumerate(cells) for b in cells[i + 1:])
    return (tuple(sorted(c['share'] for c in cells)), tuple(ang),
            tuple(sorted(1 if c['pair'] else 0 for c in cells)))

def query(el, cells):
    cells = sorted(cells, key=lambda c: c['idx'])
    pids, nxt = {}, 0
    for c in cells:                                   # renumber partner ids 1.. within this atom alone
        if c['pair'] and c['pair'] not in pids: nxt += 1; pids[c['pair']] = nxt
    return ('mode=cells&mol=atom&el=%s&rc%s=%g&dirs=%s&occ=%s&share=%s&pair=%s' % (
        el, el, cells[0]['rc'],
        ';'.join('%.6f,%.6f,%.6f' % tuple(c['d']) for c in cells),
        ','.join('%g' % c['share'] for c in cells),      # the atom's OWN electrons = its kernel share
        ','.join('%g' % c['share'] for c in cells),
        ','.join(str(pids.get(c['pair'], 0)) for c in cells)))

if __name__ == '__main__':
    if len(sys.argv) < 2: sys.exit(__doc__)
    at = parse(sys.argv[1])
    if not at: sys.exit('no GENATOM lines in %s -- rerun the molecule with &gendump=1' % sys.argv[1])
    seen = {}
    for (el, i), cells in sorted(at.items()):
        if any(abs(c['share'] - round(c['share'])) > 1e-9 for c in cells):
            print('# SKIP %s%d: fractional kernel share %s (pi halves) -- not a whole-electron atom'
                  % (el, i, [c['share'] for c in cells])); continue
        sig = (el,) + signature(cells)
        if sig in seen:
            print('# %s%d: same construction as %s' % (el, i, seen[sig])); continue
        seen[sig] = '%s%d' % (el, i)
        print('# %s%d: %d cells, shares %s, %s' % (el, i, len(cells),
              [c['share'] for c in cells], 'partnered' if any(c['pair'] for c in cells) else 'all-Pauli'))
        print('gate_%s%d  %s' % (el, i, query(el, cells)))
