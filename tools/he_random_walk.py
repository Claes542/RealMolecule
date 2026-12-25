"""Helium ground state from random walks of electron PAIRS in 3D (diffusion Monte Carlo, 2026-12-25), for blog_3n_no_3d_physics.html:
the 6D Schroedinger equation is not solved; ~6000 pairs of points take random steps and are copied/removed by their Coulomb energy.
Trial function exp(-2(r1+r2)+u/(2(1+A u))) only guides the steps (efficiency); the ground state has one sign, so the answer does not depend on it.
Result: -2.9035/-2.9047/-2.9045 +- 0.0005 Ha at time steps 0.02/0.01/0.005 (exact -2.903724). usage: python3 he_random_walk.py"""
import numpy as np, time
g=np.random.default_rng(5); A=.3
def f(x,y):
    r1=np.linalg.norm(x,axis=1);r2=np.linalg.norm(y,axis=1);d=x-y;u=np.linalg.norm(d,axis=1);J=.5/(1+A*u)**2;K=-A/(1+A*u)**3
    a=-2*x/r1[:,None]+(J/u)[:,None]*d;b=-2*y/r2[:,None]-(J/u)[:,None]*d
    lp=-2*(r1+r2)+u/(2*(1+A*u)); E=-.5*(-4/r1-4/r2+2*(K+2*J/u)+(a*a).sum(1)+(b*b).sum(1))-2/r1-2/r2+1/u
    return a,b,lp,E
def run(tau,M=6000,T=60):
    x=g.normal(size=(M,3))*.5;y=g.normal(size=(M,3))*.5;Et=-2.9;out=[]
    a,b,lp,E=f(x,y)
    for n in range(int(T/tau)):
        s=tau**.5;X=x+tau*a+s*g.normal(size=x.shape);Y=y+tau*b+s*g.normal(size=x.shape);a2,b2,l2,E2=f(X,Y)
        q=-(((x-X-tau*a2)**2).sum(1)+((y-Y-tau*b2)**2).sum(1)-((X-x-tau*a)**2).sum(1)-((Y-y-tau*b)**2).sum(1))/(2*tau)+2*(l2-lp)
        ok=np.log(g.random(len(x)))<q; Eo=E.copy()
        for o,w in ((x,X),(y,Y),(a,a2),(b,b2)): o[ok]=w[ok]
        lp[ok]=l2[ok];E[ok]=E2[ok]
        w=np.exp(-tau*((E+Eo)/2-Et)); 
        if n*tau>8: out.append((w*E).sum()/w.sum())
        k=np.repeat(np.arange(len(x)),(w+g.random(len(x))).astype(int)); x,y,a,b,lp,E=x[k],y[k],a[k],b[k],lp[k],E[k]
        Et=(np.mean(out[-2000:]) if len(out)>200 else E.mean())-.5*np.log(len(x)/M)
    o=np.array(out);B=o[:len(o)//20*20].reshape(20,-1).mean(1);return B.mean(),B.std()/19**.5
for tau in (.02,.01,.005):
    t=time.time();e,s=run(tau);print(f'step {tau}: E = {e:.4f} +- {s:.4f}  ({time.time()-t:.0f} s)',flush=True)
