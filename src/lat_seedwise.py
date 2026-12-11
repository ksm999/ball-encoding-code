import os
import numpy as np, importlib.util as u
spec=u.spec_from_file_location("reg",os.path.join(os.path.dirname(os.path.abspath(__file__)),"regen_results.py")); reg=u.module_from_spec(spec); spec.loader.exec_module(reg)
tomography=reg.tomography

def inball(x):                       # x: (...,3) arcsin-coords; Bloch=sin(x); ||.||<=1
    s=np.sin(x); return np.sum(s*s,-1)<=1.0+1e-12

def count_cf(h,fcc):
    R=int(np.floor((np.pi/2)/h)); tot=0
    u2=np.arange(-R,R+1)
    for u1 in range(-R,R+1):
        rem=1-np.sin(h*u1)**2-np.sin(h*u2)**2
        ok=rem>=0; r=rem[ok]; a=u2[ok]
        b=np.arcsin(np.sqrt(r)); lo=np.ceil(-b/h-1e-12).astype(np.int64); hi=np.floor(b/h+1e-12).astype(np.int64)
        if fcc:
            s=(u1+a)%2
            c=np.floor((hi-s)/2)-np.ceil((lo-s)/2)+1
        else: c=hi-lo+1
        tot+=int(np.clip(c,0,None).sum())
    return tot

def calib(count,L):
    lo,hi=1e-4,0.3; T=L**3
    for _ in range(50):
        h=np.sqrt(lo*hi)
        if count(h)>=T: lo=h
        else: hi=h
    return lo

def calibrate_h(L,fcc): return calib(lambda h:count_cf(h,fcc),L)
def sample_lattice(L, fcc, h, k, rng):
    R=int(np.ceil((np.pi/2)/h)); out=[]
    need=k
    while need>0:
        u=rng.integers(-R,R+1,size=(need*2,3))
        if fcc: u=u[(u.sum(1)%2)==0]
        u=u[inball(h*u)]
        out.append(u); need=k-sum(len(o) for o in out)
    U=np.concatenate(out)[:k]; return U

def decode(rhat, h, fcc):
    f=np.arcsin(np.clip(rhat,-1,1))/h
    ur=np.rint(f).astype(np.int64)
    if fcc:
        odd=(ur.sum(1)%2)!=0
        if odd.any():
            res=f-ur; j=np.argmax(np.abs(res),1)
            step=np.sign(res[np.arange(len(f)),j]).astype(np.int64); step[step==0]=1
            ur[odd, j[odd]]+=step[odd]
    bad=~inball(h*ur)
    if bad.any():
        idx=np.nonzero(bad)[0]
        off=np.array([[a,b,c] for a in(-2,-1,0,1,2) for b in(-2,-1,0,1,2) for c in(-2,-1,0,1,2)])
        if fcc: off=off[(off.sum(1)%2)==0]
        for i in idx:
            cand=ur[i]+off; cand=cand[inball(h*cand)]
            if len(cand):
                d=np.sum((f[i]-cand)**2,1); ur[i]=cand[np.argmin(d)]
    return ur

def run(L, fcc, seeds=(0,1,2), step=0.25, ncol=20000):
    h=calibrate_h(L,fcc); grid=[round(10+k*step,6) for k in range(int(round(14/step))+1)]
    curve={}
    for e in grid:
        n=int(round(2**e)); acc=[]
        for seed in seeds:
            rng=np.random.default_rng((L,seed,909,int(fcc)))
            u0=sample_lattice(L,fcc,h,ncol,rng)
            r0=np.sin(h*u0)
            rk=np.random.default_rng((L,seed,int(round(e*100)),20+int(fcc)))
            ud=decode(tomography(r0,n,rk),h,fcc)
            acc.append(np.mean(np.all(ud==u0,1)))
        curve[e]=np.mean(acc)
    xs=np.array(sorted(curve)); ys=np.array([curve[x] for x in xs])
    def thr(t):
        if ys.max()<t: return None
        i=int(np.argmax(ys>=t)); 
        return xs[0] if i==0 else xs[i-1]+(t-ys[i-1])*(xs[i]-xs[i-1])/(ys[i]-ys[i-1])
    at20=curve.get(20.0)
    return h,thr(.5),thr(.99),at20



def run_seedwise(L,fcc,seeds=(0,1,2),step=0.25,ncol=20000):
    h=calibrate_h(L,fcc); grid=[round(10+k*step,6) for k in range(int(round(14/step))+1)]
    out=[]
    for seed in seeds:
        ys=[]
        rng=np.random.default_rng((L,seed,909,int(fcc))); u0=sample_lattice(L,fcc,h,ncol,rng); r0=np.sin(h*u0)
        for e in grid:
            n=int(round(2**e)); rk=np.random.default_rng((L,seed,int(round(e*100)),20+int(fcc)))
            ys.append(np.mean(np.all(decode(tomography(r0,n,rk),h,fcc)==u0,1)))
        xs=np.array(grid); ys=np.array(ys)
        def thr(t):
            i=int(np.argmax(ys>=t)); return xs[0] if i==0 else xs[i-1]+(t-ys[i-1])*(xs[i]-xs[i-1])/(ys[i]-ys[i-1])
        out.append((thr(.5),thr(.99)))
    return np.array(out)
for L in (64,128,256):
    for fcc in (False,True):
        a=run_seedwise(L,fcc); print(f"L={L} {'FCC' if fcc else 'cubic'} per-seed 50% {np.round(a[:,0],3)} spread {np.ptp(a[:,0]):.3f}  99% {np.round(a[:,1],3)} spread {np.ptp(a[:,1]):.3f}",flush=True)
