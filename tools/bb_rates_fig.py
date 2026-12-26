"""Figure and table rows for the barnase-barstar article (RealQM_barnase_barstar.tex), read from runs_cc/queue163.out and queue164.out.
Left/right: speed-up of the encounter rate by the charges (rate over the rate without charges), two native contacts, against contact distance.
Error bars: counting error of the hits in both runs. Writes bb_rates.png, prints LaTeX rows. usage: python3 tools/bb_rates_fig.py"""
import re, os, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); r = {}
for f in ('163', '164'):
    k = None
    for l in open(f'{H}/runs_cc/queue{f}.out'):
        m = re.match(r'bd/(\w+)\.txt I ([\d.]+)', l)
        if m: k = (m[1], float(m[2])); continue
        m = re.match(r'(dt0\.5|b100) bd/', l)
        if m: k = (m[1], 0.15); continue
        m = re.match(r'(?:dt0\.5 |b100 )?n2 ', l)
        if m: r[k] = {float(a): (float(b), int(c)) for a, b, c in re.findall(r' ([\d.]+):([\d.e+]+)\((\d+)\)', l)}
def ratio(a, b): q = a[0] / b[0]; return q, q * (1 / a[1] + 1 / b[1])**.5
if __name__ == '__main__':
    name = dict(none='no charges', net='net charge only', amber='AMBER', ref='Hartree--Fock', rq='RealQM')
    print('% rates at 6.5 A')
    for s in name:
        o = []
        for I in (.15, .05):
            a, e = r[s, I][6.5], ratio(r[s, I][6.5], r['ref', I][6.5]); o += [f'{a[0]/1e8:.2f}', f'{a[1]}', '1' if s == 'ref' else f'${e[0]:.2f}\\pm{e[1]:.2f}$']
        print(f'{name[s]} & ' + ' & '.join(o) + r'\\')
    print('% RealQM/HF and AMBER/HF against distance')
    for d in (5., 6.5, 8., 10., 12.):
        print(f'{d:g} & ' + ' & '.join('${:.2f}\\pm{:.2f}$'.format(*ratio(r[s, I][d], r['ref', I][d])) for I in (.15, .05) for s in ('rq', 'amber')) + r'\\')
    print('% AlphaFold/crystal: none, amber .15, amber .05')
    for d in (5., 6.5, 8., 10., 12.):
        print(f'{d:g} & ' + ' & '.join('${:.2f}\\pm{:.2f}$'.format(*ratio(r['af_' + s, I][d], r[s, I][d])) for s, I in (('none', .15), ('amber', .15), ('amber', .05))) + r'\\')
    print('% checks at 6.5, 10:', *[f'{c} {d}: {ratio(r[c, .15][d], r["amber", .15][d])}' for c in ('dt0.5', 'b100') for d in (6.5, 10.)], sep='\n%  ')
    print('% salt .05/.15 at 6.5, 10:', *[f'{s} {d}: {ratio(r[s, .05][d], r[s, .15][d])}' for s in ('amber', 'ref', 'rq') for d in (6.5, 10.)], sep='\n%  ')
    plt.rcParams.update({'font.size': 10, 'font.family': 'sans-serif'}); fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.5), sharey=True)
    st = [('net', '#8a8985', 'D', 'net charge only'), ('amber', '#2a78d6', 's', 'AMBER'), ('ref', '#0b0b0b', 'o', 'Hartree–Fock'), ('rq', '#eb6834', '^', 'RealQM')]
    ds = (5., 6., 7., 8., 9., 10., 11., 12.)
    for a, I in zip(ax, (.15, .05)):
        for j, (s, c, mk, lb) in enumerate(st):
            q = [ratio(r[s, I][d], r['none', I][d]) for d in ds]
            a.errorbar([d + (j - 1.5) * .13 for d in ds], [x[0] for x in q], [x[1] for x in q], color=c, marker=mk, ms=6, lw=1.6, elinewidth=1, mec='white', mew=.6, label=lb)
        a.axhline(1, color='#52514e', lw=1, ls='--'); a.set_title(f'{I:g} M salt', fontsize=10.5, loc='left'); a.set_xlabel('contact distance (Å)'); a.grid(axis='y', color='#e1e0d9', lw=.7); a.set_axisbelow(True)
        for s in ('top', 'right'): a.spines[s].set_visible(False)
    ax[0].set_ylim(0, None); ax[0].set_ylabel('rate / rate without charges'); ax[1].legend(frameon=False, fontsize=9); ax[0].text(12.4, .93, 'no charges', ha='right', va='top', fontsize=9, color='#52514e')
    fig.tight_layout(); fig.savefig(H + '/bb_rates.png', dpi=200)
