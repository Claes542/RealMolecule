"""Light nuclei as an electron core in a proton shell (pe_shell_yukawa.py) with a constant energy cost C per compact
electron. The strength g and C are fitted to He-4 and the free neutron (p+e at +0.782 MeV), i.e. g solves
E(He-4) - 2 E(n) = -28.296; the deuteron, 3H (3p+2e) and 3He (3p+1e) are predictions. Core range b = 0.4 fm.
usage: python3 tools/pe_shell_ecost.py a c g0     (attraction range fm, core strength factor (0 = none), start g)
"""
import os,sys,time
a,c,g0=float(sys.argv[1]),sys.argv[2],float(sys.argv[3])
sys.argv=['x',str(a)]+(['--core','0.4',c] if float(c)>0 else [])
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import pe_shell_yukawa as M
t=time.time()
def f(g):
    A=M.best(g,a,4,2); n=M.best(g,a,1,1); v=A['E']-2*n['E']+28.296
    print('  a %.1f c %s g %.3f f %.3f E_He %.3f E_n %.3f (%.0f s)'%(a,c,g,v,A['E'],n['E'],time.time()-t),flush=True); return v,A,n
g1=g0*1.06; f0=f(g0)[0]; f1,A,n=f(g1)
for k in range(8):
    if abs(f1)<0.05: break
    g2=g1-f1*(g1-g0)/(f1-f0); g2=min(max(g2,0.7*g1),1.4*g1); g0,f0=g1,f1; g1=g2; f1,A,n=f(g1)
d=M.best(g1,a,2,1); C=0.782-n['E']
print('RESULT a %.1f c %s g %.2f C %.3f | He4 %.3f rmsp %.2f r1 %.2f | n %.3f r1 %.2f | d %.3f r1 %.2f rmsp %.2f | d-(n+p) %.3f (exp -2.225) (%.0f s)'%(
  a,c,g1,C,A['E']+2*C,A['rmsp'],A['r1'],n['E']+C,n['r1'],d['E']+C,d['r1'],d['rmsp'],d['E']-n['E'],time.time()-t),flush=True)
T=M.best(g1,a,3,2); H=M.best(g1,a,3,1)
# binding against free nucleons: t = p+2n, h = 2p+n
print('A3 a %.1f c %s | B(3H) %.2f (exp 8.48) B(3He) %.2f (exp 7.72) rmsp %.2f %.2f'%(a,c,-(T['E']-2*n['E']),-(H['E']-n['E']),T['rmsp'],H['rmsp']),flush=True)
for R,m in ((14.,200),(28.,200)):
    r=[M.solve(q['r1'],g1,a,p,e,R=R,n=m)['E'] for q,p,e in ((A,4,2),(d,2,1),(n,1,1))]
    print('LADDER R %g n %d: d-(n+p) %.3f  He4-2n %.3f'%(R,m,r[1]-r[2],r[0]-2*r[2]),flush=True)
