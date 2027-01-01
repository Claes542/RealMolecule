"""Figures for realqm_atoms_walls.tex from cell_figure_data.json.

  fig_shells.pdf   the eight shells n = 1..8, exact great-circle walls, partner walls dashed
  fig_partners.pdf n = 5 and n = 7, cheapest against dearest partner choice -- the only two shells
                   where the choice moves the length-weighted beta

Greyscale-safe by construction: the wall CLASS is a tone (black / mid grey), the partner walls are a
DASH, the far side of the sphere is a light thin line.  No colour carries information.

usage: python3 cell_figure_tex.py [data=cell_figure_data.json]
"""
import sys, json, itertools
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

o = dict(a.split('=') for a in sys.argv[1:])
D = json.load(open(o.get('data', 'cell_figure_data.json')))

YAW, PITCH = 0.62, -0.34
C0, C1 = '#000000', '#7a7a7a'          # longest class, shorter class
CBACK = '#cfcfcf'


def rot(p):
    cy, sy = np.cos(YAW), np.sin(YAW)
    cp, sp = np.cos(PITCH), np.sin(PITCH)
    x = p[:, 0] * cy + p[:, 2] * sy
    z = -p[:, 0] * sy + p[:, 2] * cy
    y = p[:, 1] * cp - z * sp
    w = p[:, 1] * sp + z * cp
    return np.stack([x, y, w], 1)


def draw(ax, panel, partner_set, title, sub=None):
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_xlim(-1.18, 1.18)
    ax.set_ylim(-1.62, 1.18)
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(th), np.sin(th), lw=0.6, color='#d8d8d8', zorder=1)
    for w in panel['walls']:
        v = rot(np.array(w['pts']))
        is_p = tuple(w['cells']) in partner_set
        col = C0 if w['cls'] == 0 else C1
        front = v[:, 2] >= 0
        seg, cur = [], []
        for k in range(len(v)):
            if cur and front[k] != front[k - 1]:
                seg.append((front[k - 1], np.array(cur)))
                cur = []
            cur.append(v[k])
        if cur:
            seg.append((front[-1], np.array(cur)))
        for f, s in seg:
            if len(s) < 2:
                continue
            ax.plot(s[:, 0], s[:, 1], lw=(1.7 if is_p else 1.25) if f else 0.65,
                    color=col if f else CBACK,
                    ls=(0, (3.4, 2.2)) if is_p else '-',
                    solid_capstyle='round', zorder=4 if f else 2)
    g = rot(np.array(panel['gen']))
    for p in g:
        if p[2] >= 0:
            ax.plot(p[0], p[1], 'o', ms=4.0, color='black', zorder=6)
        else:
            ax.plot(p[0], p[1], 'o', ms=3.0, mfc='none', mec=CBACK, mew=0.9, zorder=3)
    ax.text(0, -1.26, title, ha='center', va='bottom', fontsize=9.5)
    if sub:
        ax.text(0, -1.52, sub, ha='center', va='bottom', fontsize=8.2, color='#555555')


def matchings(panel):
    edges = [tuple(w['cells']) for w in panel['walls']]
    wl = {tuple(w['cells']): w['length'] for w in panel['walls']}
    k = panel['partners']
    if not k:
        return [], wl
    ms = [c for c in itertools.combinations(edges, k)
          if len({x for e in c for x in e}) == 2 * k]
    ms.sort(key=lambda c: sum(wl[e] for e in c))
    return ms, wl


# ---------------- figure 1: the eight shells ----------------
fig, axes = plt.subplots(2, 4, figsize=(7.4, 4.6))
for ax, panel in zip(axes.ravel(), D):
    ms, wl = matchings(panel)
    ps = set(ms[0]) if ms else set()
    nm = panel['name']
    cls = 'one class' if panel['nclass'] <= 1 else f"{panel['nclass']} classes"
    draw(ax, panel, ps, f"$n={panel['n']}$   {nm}",
         f"{len(panel['walls'])} wall{'' if len(panel['walls'])==1 else 's'}, {cls}"
         if panel['walls'] else 'no walls')
fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.04, wspace=0.02, hspace=0.12)
fig.savefig('fig_shells.pdf')
print('wrote fig_shells.pdf', flush=True)

# ---------------- figure 2: where the partner choice bites ----------------
sel = [p for p in D if p['real']]
fig, axes = plt.subplots(1, 2 * len(sel), figsize=(7.4, 2.7))
col = 0
for panel in sel:
    ms, wl = matchings(panel)
    for which, label in ((ms[0], 'cheapest'), (ms[-1], 'dearest')):
        tot = sum(wl[e] for e in which)
        draw(axes[col], panel, set(which), f"$n={panel['n']}$   {label}",
             f"free length {tot:.3f}")
        col += 1
fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.08, wspace=0.02)
fig.savefig('fig_partners.pdf')
print('wrote fig_partners.pdf', flush=True)
