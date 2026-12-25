"""Figure and test table for RealQM_statistics.tex from runs_cc/avoidance_wall_qz.txt. Two-state model, nothing fitted: energy b(1-cos t) - a sin t,
a = the wall's gain; at the minimum cost/gain = c/(1+c), c = sqrt(1-lambda^2), lambda = sin t = real gain / wall gain."""
import re, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = '/Users/cgjoh/Development/H2O/'; D = []
for l in open(H+'runs_cc/avoidance_wall_qz.txt'):
    m = re.match(r' (He|H2 ([\d.]+))\s+([\d.]+)\s+([\d.]+) \|\s+([\d.]+)', l)
    if m: D.append([float(m[2] or 0)]+[float(m[k]) for k in (3, 4, 5)])
D = np.array(D); R, g, c, w = D.T; lam = g/w; mod = lambda x: np.sqrt(np.clip(1-x*x, 0, 1))/(1+np.sqrt(np.clip(1-x*x, 0, 1)))
print('  R    lambda  cost/gain  two-state'); [print(f'{r:4.1f}  {a:.3f}   {b:.3f}     {mod(a):.3f}') for r, a, b in zip(R, lam, c/g)]
print('max deviation', np.abs(c/g-mod(lam)).max().round(3))
h = R > 0; F, A = plt.subplots(1, 2, figsize=(9, 3.5))
A[0].plot(R[h], w[h], 's-', c='#c0392b', ms=4, label='gained by a wall'); A[0].plot(R[h], g[h], 'o-', c='#1f5fa8', ms=4, label='gained by real electrons'); A[0].plot(R[h], c[h], '^-', c='#e08a00', ms=4, label='paid by real electrons')
A[0].axvline(1.4, c='#999', lw=.8, ls=':'); A[0].text(1.45, .262, 'equilibrium', fontsize=8, color='#666'); A[0].set(xlabel='distance between the protons (bohr)', ylabel='energy (Ha)', ylim=(0, .28)); A[0].legend(fontsize=8, frameon=False, loc=(.42, .36))
x = np.linspace(0, 1, 400); A[1].plot(x, mod(x), c='#555', lw=1.2, label='two-state model, nothing fitted'); A[1].plot(lam[h], (c/g)[h], 'o', c='#1f5fa8', ms=5, label=r'H$_2$, $R$ = 0.7 to 8'); A[1].plot(lam[~h], (c/g)[~h], 'D', c='#c0392b', ms=6, label='He')
A[1].set(xlabel=r'degree of avoidance $\lambda$ (1 = wall)', ylabel='cost / gain', xlim=(0, 1.03), ylim=(0, .55)); A[1].legend(fontsize=8, frameon=False, loc='lower left')
for a in A: a.spines[['top', 'right']].set_visible(False)
plt.tight_layout(); plt.savefig(H+'avoidance_balance.png', dpi=200)
