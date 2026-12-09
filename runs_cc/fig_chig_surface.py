"""Figure (2026-12-09): chignolin surface potential, RealQM assembled from 19 MFCC pieces vs HF/6-31G* of the whole
protein, on the rho_ref = 0.001 surface (protein_esp/chig_mfcc.json, written by esp_surface_mesh.py MFCC mode).
Each panel on its own colour scale (95th percentile of |V|, as the Protein Simulator's 'each its own'): compares the
pattern; the size factor (slope 1.24) is stated in the caption. Red = negative, blue = positive (viewer colours).
usage: python3 fig_chig_surface.py out1.pdf [out2.pdf ...]"""
import sys, json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
d = json.load(open('/Users/cgjoh/Development/H2O/protein_esp/chig_mfcc.json'))
V = np.array(d['V']).reshape(-1, 3); F = np.array(d['F']).reshape(-1, 3)
cmap = LinearSegmentedColormap.from_list('esp', [(0.698, 0.094, 0.169), (0.937, 0.541, 0.384), (0.969, 0.969, 0.969),
                                                 (0.404, 0.663, 0.812), (0.129, 0.4, 0.675)])
# view: look along the axis of least extent (the flattest direction shows the most surface)
c = V.mean(0); U, S, Wt = np.linalg.svd(V - c, full_matrices=False); R = Wt          # rows = principal axes
P = (V - c) @ R.T
from matplotlib.collections import PolyCollection
fig, axs = plt.subplots(2, 2, figsize=(9, 8.4))
for k, (key, title) in enumerate([('rq', 'RealQM, 19 pieces assembled'), ('ref', 'HF/6-31G*, whole protein')]):
    v = np.array(d[key]); lim = np.quantile(np.abs(v), 0.95); vf = v[F].mean(1)
    for r, (sgn, lab) in enumerate([(1, 'front'), (-1, 'back')]):
        ax = axs[r, k]; Q = P * np.array([sgn, 1, sgn])          # back view: turn 180 deg about the long axis... (y)
        tri = Q[F]; n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
        o = np.argsort(tri[:, :, 2].mean(1))                     # painter: far (low z) first, viewer at +z
        fc = cmap(Normalize(-lim, lim)(vf))[o]; fc[:, :3] *= (0.5 + 0.5 * np.abs(n[o, 2]))[:, None]
        ax.add_collection(PolyCollection(tri[o][:, :, :2], facecolors=fc, edgecolors=fc, linewidths=0.2, rasterized=True))
        m = np.abs(P[:, :2]).max(0) * 1.05; ax.set_xlim(-m[0], m[0]); ax.set_ylim(-m[1], m[1]); ax.set_aspect('equal'); ax.axis('off')
        ax.set_title(f'{title} ({lab})' + (f'\ncolour $\\pm${lim:.3f} $E_h$' if r == 0 else ''), fontsize=10)
cax = fig.add_axes([0.35, 0.04, 0.3, 0.018])
cb = fig.colorbar(plt.cm.ScalarMappable(Normalize(-1, 1), cmap), cax=cax, orientation='horizontal')
cb.set_ticks([-1, 0, 1]); cb.set_ticklabels(['negative', '0', 'positive'])
fig.suptitle(f'Chignolin (GYDPETGTWG): potential on the $\\rho=0.001$ surface\ncorrelation {d["corr"]:.3f}, slope {d["slope"]:.2f} (RealQM against HF)', fontsize=11)
plt.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.08, wspace=0.02, hspace=0.12)
for out in sys.argv[1:]: fig.savefig(out, dpi=200); print('wrote', out)
