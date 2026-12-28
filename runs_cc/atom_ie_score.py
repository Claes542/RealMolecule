"""Score atom_ie.out against the NIST ASD first ionization energies (ASD ver. 5.12,
https://physics.nist.gov/cgi-bin/ASD/ie.pl?spectra=H-Ar&units=1 , read 2026-12-28).
Values printed BARE by the database, i.e. derived from evaluated experimental data, except
hydrogen, which the database prints in parentheses: a theoretical value, so H does not test
the equation and is carried as a control only."""
import sys
IE = {'H':(13.598434599702,1.2e-11,'theory (parenthesised)'),
      'He':(24.587389011,2.5e-8,'bare'), 'Li':(5.391714996,2.2e-8,'bare'),
      'Be':(9.322699,7e-6,'bare'),       'B':(8.298019,3e-6,'bare'),
      'C':(11.2602880,1.1e-6,'bare'),    'N':(14.53413,4e-5,'bare'),
      'O':(13.618055,7e-6,'bare'),       'F':(17.42282,5e-5,'bare'),
      'Ne':(21.564541,7e-6,'bare'),      'Na':(5.13907696,2.5e-7,'bare'),
      'Mg':(7.646236,4e-6,'bare'),       'Al':(5.985769,3e-6,'bare'),
      'Si':(8.15168,3e-5,'bare'),        'P':(10.486686,1.5e-5,'bare'),
      'S':(10.3600167,1.4e-6,'bare'),    'Cl':(12.967633,1.6e-5,'bare'),
      'Ar':(15.7596119,5e-7,'bare')}
rows = {}
for L in open(sys.argv[1] if len(sys.argv) > 1 else 'atom_ie.out'):
    if not L.startswith('ATOM'): continue
    f = L.split(); rows[(f[1], f[2])] = (float(f[12]), float(f[14]))   # IE_HF, IE_CC
bases = sorted({b for _, b in rows}, key=lambda b: ('qz' in b, b))
for B in bases:
    print('=== %s ===' % B)
    print('%-3s %12s %12s %9s %12s %9s' % ('', 'measured', 'CCSD(T)', 'err %', 'HF', 'err %'))
    acc = {'CC': [], 'HF': []}
    for sym in IE:
        if (sym, B) not in rows: continue
        hf, cct = rows[(sym, B)]; m = IE[sym][0]
        ec, eh = 100*(cct/m-1), 100*(hf/m-1)
        if IE[sym][2] == 'bare': acc['CC'].append(ec); acc['HF'].append(eh)
        print('%-3s %12.6f %12.6f %+9.3f %12.6f %+9.3f %s' % (sym, m, cct, ec, hf, eh,
              '' if IE[sym][2] == 'bare' else '  <- ' + IE[sym][2]))
    for k in ('CC', 'HF'):
        v = acc[k]
        if v: print('  %s  n %d  signed mean %+.3f  MAE %.3f  max |err| %.3f' % (k, len(v), sum(v)/len(v), sum(abs(x) for x in v)/len(v), max(abs(x) for x in v)))
