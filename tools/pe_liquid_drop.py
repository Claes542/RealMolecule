"""p + e reading of the liquid drop (2026-12-23). Two-fluid Thomas-Fermi drop, MeV and fm.
Bulk: E/A = Tkin + (Aa/2)u + Bb/(s+1)u^s + d^2 Sp u^0.7 (u = n/n0), fitted to nuclear matter (-16 MeV at 0.16 fm^-3,
K = 230 MeV, S = 32 MeV); surface: Cg |grad n|^2 (Cg = 70 MeV fm^5, set by hand); Coulomb direct + Slater exchange.
Solved as the standard p+n drop and READ as p+e: protons = all A nucleons, electrons = the A-Z neutrons,
charge = protons - electrons. Bookkeeping in p+e terms: T_p (A protons, one species), electrons compact with NO kinetic
cost (postulate) or as a relativistic Fermi gas (for comparison), Coulomb, and the p-e interaction = fitted remainder.
usage: python3 tools/pe_liquid_drop.py [Cg] [figure.png]"""
# Thomas-Fermi drop. Bulk: E/A = Tkin(n,d) + (Aa/2)u + Bb/(s+1) u^s + d^2 Sp u^g, u=n/n0, d=(nN-nP)/n.
# Energy: int eps dV + Cg int |grad n|^2 dV + Coulomb (direct + Slater exchange) of charge nP.
import numpy as np, sys
from scipy.optimize import least_squares, minimize
hc=197.327; mN=938.92; me=0.511; e2=1.43996; n0=0.16; c3=3*np.pi**2; h2m=hc**2/(2*mN)
def tkin(nq): return 0.6*h2m*(c3*np.maximum(nq,0))**(2/3)*nq            # one species, spin 1/2
def bulk_fit():
    def EA(n,Aa,Bb,s): u=n/n0; return 2*tkin(n/2)/n+Aa/2*u+Bb/(s+1)*u**s
    def r(q):
        Aa,Bb,s=q; h=1e-4
        E=EA(n0,*q); P=(EA(n0+h,*q)-EA(n0-h,*q))/(2*h); K=9*n0**2*(EA(n0+1e-3,*q)-2*E+EA(n0-1e-3,*q))/1e-6
        return [E+16,P,(K-230)/10]
    return least_squares(r,[-200,150,1.5]).x
Aa,Bb,s=bulk_fit(); Sp,g=32.0-0.6*h2m*(1.5*np.pi**2*n0)**(2/3)*(5/9),0.7    # S(n0)=32 MeV: kinetic part = eF/3
def epsb(nP,nN):
    nP=np.maximum(nP,0); nN=np.maximum(nN,0)
    n=nP+nN+1e-30; u=n/n0; d=(nN-nP)/n
    return tkin(nP)+tkin(nN)+n*(Aa/2*u+Bb/(s+1)*u**s+d*d*Sp*u**g)
def depsb(nP,nN,h=1e-7):
    nP=np.maximum(nP,2*h); nN=np.maximum(nN,2*h)
    return (epsb(nP+h,nN)-epsb(nP-h,nN))/(2*h),(epsb(nP,nN+h)-epsb(nP,nN-h))/(2*h)
R=16.0; M=320; r=(np.arange(M)+0.5)*R/M; dr=R/M; w=4*np.pi*r*r*dr; rh=(np.arange(M-1)+1)*dr; wh=4*np.pi*rh*rh/dr
def coul(q):
    Q=np.cumsum(q*w); O=np.cumsum((q*w/r)[::-1])[::-1]
    return Q/r + O - q*w/r*0.5 - 0*Q            # phi(r)=Q(<r)/r + int_r q/r' dV  (midpoint-ish)
def energy(nP,nN,Cg,parts=False):
    n=nP+nN; eb=(epsb(nP,nN)*w).sum(); dn=np.diff(n); eg=Cg*(dn*dn*wh).sum()
    phi=coul(nP); ec=0.5*e2*(nP*phi*w).sum(); ex=-0.75*(3/np.pi)**(1/3)*e2*(nP**(4/3)*w).sum()
    if parts: return dict(bulk=eb,grad=eg,coul=ec,exch=ex,E=eb+eg+ec+ex)
    return eb+eg+ec+ex
def grad(nP,nN,Cg):
    dP,dN=depsb(nP,nN); n=nP+nN; dn=np.diff(n); gg=np.zeros(M); gg[:-1]-=2*Cg*dn*wh; gg[1:]+=2*Cg*dn*wh
    phi=coul(nP); gP=dP*w+gg+e2*phi*w-(3/np.pi)**(1/3)*e2*nP**(1/3)*w; gN=dN*w+gg
    return gP,gN
def solve(Z,N,Cg):
    A=Z+N; R0=1.12*A**(1/3); f=np.sqrt(1/(1+np.exp((r-R0)/0.5)))
    def unpack(x):
        fP,fN=x[:M],x[M:]; SP=(w*fP*fP).sum(); SN=(w*fN*fN).sum()
        return fP,fN,SP,SN,Z*fP*fP/SP,N*fN*fN/SN
    def fg(x):
        fP,fN,SP,SN,nP,nN=unpack(x); E=energy(nP,nN,Cg); GP,GN=grad(nP,nN,Cg)
        jP=(2*fP/SP)*(Z*GP - w*(GP*nP).sum()); jN=(2*fN/SN)*(N*GN - w*(GN*nN).sum())
        return E,np.concatenate([jP,jN])
    x=np.concatenate([f,f]); res=minimize(fg,x,jac=True,method='L-BFGS-B',options=dict(maxiter=20000,maxfun=40000,ftol=1e-13,gtol=1e-9))
    fP,fN,SP,SN,nP,nN=unpack(res.x); return nP,nN,energy(nP,nN,Cg,parts=True),res.nit
NUC=[('He4',2,2,28.30),('O16',8,8,127.62),('Ca40',20,20,342.05),('Fe56',26,30,492.25),('Zr90',40,50,783.89),('Sn120',50,70,1020.55),('Pb208',82,126,1636.43)]

def Te_rel(ne):
    kF=(c3*np.maximum(ne,1e-30))**(1/3); x=hc*kF/me
    return me**4/(8*np.pi**2*hc**3)*(x*(2*x*x+1)*np.sqrt(1+x*x)-np.arcsinh(x)) - ne*me
if __name__=='__main__':
    Cg=float(sys.argv[1]) if len(sys.argv)>1 else 70.0; out=sys.argv[2] if len(sys.argv)>2 else 'pe_liquid_drop.png'
    rows=[]; prof={}
    print('nucleus   p+e        B     exp    diff  e-frac(0)  rms_ch  skin | per nucleon: T_p  Coul | T_e: compact  heavy  rel | V_pe: compact  heavy  rel')
    for (nm,Z,N,Bexp) in NUC:
        nP,nN,p,k=solve(Z,N,Cg); A=Z+N; n=nP+nN; prof[nm]=(r,nP,nN)
        rms=lambda q:np.sqrt((q*r*r*w).sum()/(q*w).sum())
        Tp=(tkin(n)*w).sum()/A; C=(p['coul']+p['exch'])/A; TE=(Te_rel(nN)*w).sum()/A; TH=(tkin(nN)*w).sum()/A; E=p['E']/A
        rows.append((A,-p['E'],Bexp))
        print('%-6s %3dp+%3de %7.1f %7.1f %+5.1f%%   %.3f    %.2f  %.3f |  %5.1f %5.1f |   0.0  %5.1f %6.1f |  %6.1f %6.1f %6.1f'%(nm,A,N,-p['E'],Bexp,100*(-p['E']-Bexp)/Bexp,nN[0]/n[0],rms(nP),rms(nN)-rms(nP),Tp,C,TH,TE,E-Tp-C,E-Tp-C-TH,E-Tp-C-TE),flush=True)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    Bc,Oc,Ac=('#257de0','#f47230','#00b894'); T1,T2='#191919','#666666'
    plt.rcParams.update({'font.size':10,'axes.edgecolor':T2,'axes.labelcolor':T1,'xtick.color':T2,'ytick.color':T2})
    fig,ax=plt.subplots(1,4,figsize=(15,4.0),gridspec_kw=dict(width_ratios=[1,1,1,1.15]))
    for k,(nm,lab) in enumerate([('O16','$^{16}$O  (16 p + 8 e)'),('Ca40','$^{40}$Ca  (40 p + 20 e)'),('Pb208','$^{208}$Pb  (208 p + 126 e)')]):
        rr,nP,nN=prof[nm]; a=ax[k]
        a.plot(rr,nP+nN,color=Bc,lw=2,label='protons, all A'); a.plot(rr,nN,color=Oc,lw=2,label='electrons'); a.plot(rr,nP,color=Ac,lw=2,ls='--',label='charge = protons \u2212 electrons')
        a.set_xlim(0,10); a.set_ylim(0,0.175); a.set_xlabel('r (fm)'); a.set_title(lab,color=T1); a.grid(alpha=0.25,lw=0.5)
        for s_ in ['top','right']: a.spines[s_].set_visible(False)
    ax[0].set_ylabel('density (fm$^{-3}$)'); ax[0].legend(frameon=False,fontsize=8.5,loc='lower left')
    Am=np.array([q[0] for q in rows]); Bm=np.array([q[1] for q in rows]); Be=np.array([q[2] for q in rows]); a=ax[3]
    a.plot(Am,Be/Am,'o',color=T2,ms=8,mfc='white',mew=1.5,label='measured'); a.plot(Am,Bm/Am,'o-',color=Bc,ms=7,lw=2,label='p + e drop (Thomas\u2013Fermi)')
    for x,y,t in zip(Am,Be/Am,[q[0][:2].rstrip('0123456789') for q in NUC]): a.annotate(t,(x,y),xytext=(-14,7),textcoords='offset points',fontsize=8,color=T2)
    a.set_xscale('log'); a.set_xlabel('A (number of protons)'); a.set_ylabel('binding per nucleon (MeV)'); a.set_ylim(4,9.6); a.legend(frameon=False,fontsize=8.5,loc='lower right'); a.grid(alpha=0.25,lw=0.5); a.set_title('binding per nucleon',color=T1)
    for s_ in ['top','right']: a.spines[s_].set_visible(False)
    fig.suptitle('A p + e liquid drop: protons and electrons interpenetrate; electron fraction 0.50 (light) to 0.60 (Pb); thin electron skin in heavy nuclei',color=T1,fontsize=11)
    fig.tight_layout(rect=[0,0,1,0.94]); fig.savefig(out,dpi=140)
    # bulk matter: required p-e interaction per nucleon vs density, three electron kinetic variants (x = e/A = 1/2)
    nn=np.linspace(0.01,0.32,200); x=0.5
    Eb=epsb(nn*(1-x),nn*x)/nn; Tpb=tkin(nn)/nn
    var=[('compact electrons (T$_e$ = 0)',0*nn,Bc,'-'),('heavy electrons (nucleon mass)',tkin(nn*x)/nn,Oc,'--'),('physical electrons (relativistic)',Te_rel(nn*x)/nn,Ac,':')]
    fig2,a=plt.subplots(figsize=(6.4,4.2))
    for lab,T,cl,ls in var: a.plot(nn,Eb-Tpb-T,color=cl,lw=2,ls=ls,label=lab)
    a.plot(nn,Eb,color=T2,lw=1.5,label='E/A of nuclear matter')
    a.axvline(n0,color=T2,lw=0.8,ls=':'); a.axhline(0,color=T2,lw=0.6)
    a.set_xlabel('proton density n (fm$^{-3}$), one electron per two protons'); a.set_ylabel('MeV per nucleon')
    a.set_title('p\u2013e interaction required by the drop',color=T1); a.legend(frameon=False,fontsize=8.5,loc='lower left'); a.grid(alpha=0.25,lw=0.5)
    for s_ in ['top','right']: a.spines[s_].set_visible(False)
    fig2.tight_layout(); fig2.savefig(out.replace('.png','_vpe.png'),dpi=140)
    i0=np.argmin(abs(nn-n0)); print('bulk at n0: E/A %.2f T_p %.2f | V_pe compact %.1f heavy %.1f rel %.1f'%(Eb[i0],Tpb[i0],*(Eb[i0]-Tpb[i0]-T[i0] for _,T,_,_ in var)))
    print('bulk asymmetry a_A from electron kinetic alone: heavy %.1f rel %.1f MeV'%tuple(((lambda f:(f(n0*(x+1e-3))-2*f(n0*x)+f(n0*(x-1e-3)))/1e-6/8/n0)(g)) for g in (tkin,Te_rel)))
