"""Whole barstar/barnase assembled from MFCC pieces: RealQM and AMBER against HF/6-31G* on the SAME pieces and embedding (2026-12-25).
Needs ref_bb/<prot>_<piece>.npz (hf_pieces_sample.py) for every piece and ref_chig/<prot>_vs_amber.npz (protein_vs_amber.py).
On chignolin the HF pieces reproduce whole-molecule HF (hf_pieces_chig.py), so HF pieces stand in for whole HF here.
Dipole about the centre of nuclear charge (the proteins are charged). usage: python3 bb_compare.py <prot>
"""
import sys, json, numpy as np
R = '/Users/cgjoh/Development/H2O/runs_cc'; prot = sys.argv[1]; AU2D, B = 2.541746, 1.8897259886
man = json.load(open(f'{R}/../molecules/frag_{prot}/manifest.json'))['pieces']; A = json.load(open(f'{R}/../molecules/{prot}.json'))
Z = np.array([{'H': 1, 'C': 6, 'N': 7, 'O': 8, 'S': 16}[a['el']] for a in A['atoms']], float); X = np.array([a['xyz'] for a in A['atoms']]) * B
c0 = A['net_charge'] * (Z @ X / Z.sum()); L = [(s, np.load(f'{R}/ref_bb/{prot}_{n}.npz')) for n, s in man]
print(f'{prot}: {len(L)} HF pieces, not converged: {[n for (n, s), (_, d) in zip(man, L) if not d["conv"]]}')
r = np.load(f'{R}/ref_chig/{prot}_vs_amber.npz')
rows = {'hf_mfcc': (sum(s * d['V_big'] for s, d in L), sum(s * d['mu'] for s, d in L) - c0), 'rq_mfcc': (r['V_rq'], r['mu_rq'] - c0), 'amber': (r['V_amber'], r['mu_amber'] - c0)}
for ref in ('hf_mfcc', 'amber'):
    Vr, mr = rows[ref]; print(f'== against {ref}: |mu| {np.linalg.norm(mr)*AU2D:.1f} D, V mean {Vr.mean():+.4f} spread {Vr.std():.4f} Ha')
    for k, (V, m) in rows.items():
        if k != ref: print(f'   {k:8s} |mu| {np.linalg.norm(m)*AU2D:7.1f} D ratio {np.linalg.norm(m)/np.linalg.norm(mr):.3f} angle {np.degrees(np.arccos(m@mr/np.linalg.norm(m)/np.linalg.norm(mr))):5.1f} | '
            f'V corr {np.corrcoef(V, Vr)[0,1]:.3f} slope {np.polyfit(Vr-Vr.mean(), V-V.mean(), 1)[0]:.2f} RMS {np.sqrt(((V-Vr)**2).mean()):.4f} meandiff {(V-Vr).mean():+.4f}')
