"""tools/pdb_to_mol.py (2026-11-30): PDB structure -> pair-rule generator input (molecules/NAME.json).

Atoms and positions come from the PDB file (first MODEL of an NMR ensemble). Heavy-atom bonds and bond orders come from
the PDB Chemical Component Dictionary templates (molecules/ccd/RES.cif, downloaded from files.rcsb.org/ligands/view/),
matched by atom name within each residue, plus the peptide bond C(i)-N(i+1) where the two atoms are within 1.6 A.
Hydrogens are bonded to their nearest heavy atom (within 1.25 A): PDB hydrogen names vary between files and between the
termini and the templates, distances do not. Formal charges follow from the bonding actually present (bond-order sum
against the neutral valence C 4, N 3, O 2, S 2), so the protonation is whatever the structure file carries.
Nothing is typed in: atoms from the PDB, bond orders from the CCD, charges from counting.

usage: python3 tools/pdb_to_mol.py molecules/pdb/1UAO.pdb molecules/chignolin.json [--model 1]
"""
import sys, json, math, re, os

NEUTRAL_VAL = {'C': 4, 'N': 3, 'O': 2, 'S': 2}


def read_pdb(fn, model=1):
    atoms, cur, seen_model = [], None, False
    for line in open(fn):
        rec = line[:6].strip()
        if rec == 'MODEL':
            cur = int(line[10:14]); seen_model = True; continue
        if rec == 'ENDMDL' and cur == model: break
        if rec not in ('ATOM', 'HETATM'): continue
        if seen_model and cur != model: continue
        if line[16] not in (' ', 'A'): continue                         # first alternate location only
        el = line[76:78].strip() or re.sub(r'[^A-Z]', '', line[12:16])[:1]
        atoms.append(dict(name=line[12:16].strip(), res=line[17:20].strip(), chain=line[21], resi=int(line[22:26]),
                          el=el.capitalize() if len(el) > 1 else el, xyz=[float(line[30:38]), float(line[38:46]), float(line[46:54])]))
    return atoms


def read_ccd(res, d):
    fn = os.path.join(d, res + '.cif')
    if not os.path.exists(fn): raise SystemExit('no CCD template %s (download files.rcsb.org/ligands/view/%s.cif)' % (fn, res))
    bonds, inloop, cols = {}, False, []
    for line in open(fn):
        if line.startswith('_chem_comp_bond.'):
            inloop = True; cols.append(line.split('.')[1].strip()); continue
        if inloop:
            if line.startswith('#') or line.startswith('loop_') or line.startswith('_'): break
            f = line.split()
            if len(f) < len(cols): continue
            r = dict(zip(cols, f))
            a1, a2 = r['atom_id_1'].strip('"'), r['atom_id_2'].strip('"')
            bonds[frozenset((a1, a2))] = {'SING': 1, 'DOUB': 2, 'TRIP': 3}[r['value_order']]
    return bonds


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    model = int(sys.argv[sys.argv.index('--model') + 1]) if '--model' in sys.argv else 1
    pdb, out = args[0], args[1]
    ccd_dir = os.path.join(os.path.dirname(os.path.abspath(out)), 'ccd')
    A = read_pdb(pdb, model)
    dist = lambda a, b: math.dist(a['xyz'], b['xyz'])
    heavy = [k for k, a in enumerate(A) if a['el'] != 'H']
    bonds, tmpl = {}, {}
    # heavy-heavy bonds within each residue from the CCD template
    byres = {}
    for k in heavy: byres.setdefault((A[k]['chain'], A[k]['resi']), []).append(k)
    for key, ks in byres.items():
        res = A[ks[0]]['res']
        if res not in tmpl: tmpl[res] = read_ccd(res, ccd_dir)
        T = tmpl[res]
        for x in range(len(ks)):
            for y in range(x + 1, len(ks)):
                i, j = ks[x], ks[y]; o = T.get(frozenset((A[i]['name'], A[j]['name'])))
                if o:
                    if dist(A[i], A[j]) > 2.0: raise SystemExit('template bond %s-%s in %s %d is %.2f A long' % (A[i]['name'], A[j]['name'], res, key[1], dist(A[i], A[j])))
                    bonds[(i, j)] = o
    # peptide bonds
    keys = sorted(byres)
    for a, b in zip(keys, keys[1:]):
        if a[0] != b[0]: continue
        Cs = [k for k in byres[a] if A[k]['name'] == 'C']; Ns = [k for k in byres[b] if A[k]['name'] == 'N']
        if Cs and Ns and dist(A[Cs[0]], A[Ns[0]]) < 1.6: bonds[(Cs[0], Ns[0])] = 1
    # hydrogens to the nearest heavy atom
    for k, a in enumerate(A):
        if a['el'] != 'H': continue
        j = min(heavy, key=lambda m: dist(a, A[m]))
        if dist(a, A[j]) > 1.25: raise SystemExit('H %s %s %d has no heavy atom within 1.25 A' % (a['name'], a['res'], a['resi']))
        bonds[(j, k)] = 1
    # histidine tautomers (2026-12-05): the CCD template puts the ring double bond as ND1=CE1; when the H sits on ND1
    # only (HID, the neutral form PDB2PQR gives) that makes a false ND1+/NE2- pair -> move it to CE1=NE2 (and the
    # mirror case HIE: H on NE2 only keeps ND1=CE1). Doubly protonated HIP stays +1.
    Hon = lambda k: any(A[m]['el'] == 'H' for (i, j) in bonds for m in (i, j) if k in (i, j) and m != k)
    for key, ks in byres.items():
        if A[ks[0]]['res'] != 'HIS': continue
        nm = {A[k]['name']: k for k in ks}
        if not all(x in nm for x in ('ND1', 'CE1', 'NE2')): continue
        d1, ce, e2 = nm['ND1'], nm['CE1'], nm['NE2']
        bk = lambda i, j: (i, j) if (i, j) in bonds else (j, i)
        if Hon(d1) and not Hon(e2): bonds[bk(d1, ce)] = 1; bonds[bk(ce, e2)] = 2
        elif Hon(e2) and not Hon(d1): bonds[bk(d1, ce)] = 2; bonds[bk(ce, e2)] = 1
    # formal charges from the bond-order sums
    osum = [0] * len(A)
    for (i, j), o in bonds.items(): osum[i] += o; osum[j] += o
    charges, notes = [], []
    for k, a in enumerate(A):
        if a['el'] == 'H': charges.append(0); continue
        if a['el'] not in NEUTRAL_VAL: raise SystemExit('element %s not covered' % a['el'])
        q = osum[k] - NEUTRAL_VAL[a['el']]                     # N with 4 bonds +1, O with 1 bond -1
        if a['el'] == 'C' and q != 0: raise SystemExit('C %s %s %d has bond-order sum %d' % (a['name'], a['res'], a['resi'], osum[k]))
        charges.append(q)
        if q: notes.append('%s %s%d %+d' % (a['name'], a['res'], a['resi'], q))
    seq = '-'.join(A[byres[k][0]]['res'] for k in keys)
    mol = dict(name=os.path.basename(out)[:-5], source='%s model %d; bonds and orders from the PDB Chemical Component Dictionary; H by distance; charges by counting' % (os.path.basename(pdb), model),
               sequence=seq, units='angstrom', center=True, net_charge=sum(charges),
               atoms=[dict(el=a['el'], xyz=a['xyz'], name=a['name'], res=a['res'], resi=a['resi'], chain=a['chain']) for a in A],
               bonds=[[i, j, o] for (i, j), o in sorted(bonds.items())], charges=charges)
    json.dump(mol, open(out, 'w'), indent=None)
    nH = sum(a['el'] == 'H' for a in A)
    print('%s: %s, %d atoms (%d heavy, %d H), %d bonds (%d double), net charge %+d' % (out, seq, len(A), len(heavy), nH, len(bonds), sum(o == 2 for o in bonds.values()), sum(charges)))
    print('charged atoms: ' + (', '.join(notes) or 'none'))


main()
