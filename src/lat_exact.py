import os
import numpy as np, importlib.util as u, sys
spec=u.spec_from_file_location("reg",os.path.join(os.path.dirname(os.path.abspath(__file__)),"regen_results.py")); reg=u.module_from_spec(spec); spec.loader.exec_module(reg)
tomography=reg.tomography
S3=np.sqrt(3)/2

# ---------- exact counts ----------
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

def hex_layers(h):
    K=int(np.floor((np.pi/2)/h)); k=np.arange(-K,K+1); z=np.sin(k*h); m=np.abs(z)<=1
    return k[m],z[m]
def hex_rows(R,h):
    # rows of the triangular lattice point (p,q) -> h*(p+q/2, q*sqrt(3)/2) inside the disc of radius R;
    # membership uses the integer norm p^2+pq+q^2 (rotation invariant), so the set is exactly C6-symmetric
    B=R*R/(h*h); tol=1e-9*max(1.0,B)
    Q=int(np.floor(np.sqrt(max(4*(B+tol)/3,0)))); q=np.arange(-Q,Q+1)
    disc=np.sqrt(np.clip(4*(B+tol)-3*q*q,0,None))
    lo=np.ceil((-q-disc)/2).astype(np.int64); hi=np.floor((-q+disc)/2).astype(np.int64)
    nrm=lambda p: p*p+p*q+q*q
    for _ in range(3):
        lo=np.where(nrm(lo-1)<=B+tol,lo-1,lo); lo=np.where(nrm(lo)>B+tol,lo+1,lo)
        hi=np.where(nrm(hi+1)<=B+tol,hi+1,hi); hi=np.where(nrm(hi)>B+tol,hi-1,hi)
    return q,lo,hi,np.clip(hi-lo+1,0,None)
def count_hex(h):
    k,z=hex_layers(h); tot=0
    for zz in z: tot+=int(hex_rows(np.sqrt(max(1-zz*zz,0)),h)[3].sum())
    return tot

def calib(count,L):
    lo,hi=1e-4,0.3; T=L**3
    for _ in range(50):
        h=np.sqrt(lo*hi)
        if count(h)>=T: lo=h
        else: hi=h
    return lo

# ---------- hexagonal: exact uniform sampling + decoder ----------
def hex_sample(h,n,rng):
    k,z=hex_layers(h)
    rows=[hex_rows(np.sqrt(max(1-zz*zz,0)),h) for zz in z]
    cnt=np.array([r[3].sum() for r in rows],float)
    li=rng.choice(len(z),size=n,p=cnt/cnt.sum())
    K=np.empty(n,np.int64);P=np.empty(n,np.int64);Q=np.empty(n,np.int64)
    for j in np.unique(li):
        sel=np.nonzero(li==j)[0]; q,lo,hi,c=rows[j]
        ri=rng.choice(len(q),size=len(sel),p=c/c.sum())
        P[sel]=lo[ri]+(rng.random(len(sel))*c[ri]).astype(np.int64)
        Q[sel]=q[ri]; K[sel]=k[j]
    r=np.column_stack([h*(P+Q/2),h*Q*S3,np.sin(K*h)])
    return K,P,Q,r
def hex_decode(rh,h):
    kz=np.rint(np.arcsin(np.clip(rh[:,2],-1,1))/h).astype(np.int64)
    zc=np.sin(kz*h); R2=np.clip(1-zc*zc,0,None)
    qf=rh[:,1]/(h*S3); pf=rh[:,0]/h-qf/2
    p0=np.floor(pf).astype(np.int64); q0=np.floor(qf).astype(np.int64)
    best=np.full(len(rh),np.inf); bp=p0.copy(); bq=q0.copy()
    for dp in (-1,0,1,2):
        for dq in (-1,0,1,2):
            p=p0+dp;q=q0+dq; cx=h*(p+q/2); cy=h*q*S3
            # same membership rule as the enumeration in hex_rows (integer norm p^2+pq+q^2)
            B=R2/(h*h); inb=(p*p+p*q+q*q)<=B+1e-9*np.maximum(1.0,B)
            d=np.where(inb,(rh[:,0]-cx)**2+(rh[:,1]-cy)**2,np.inf)
            m=d<best; best=np.where(m,d,best); bp=np.where(m,p,bp); bq=np.where(m,q,bq)
    return kz,bp,bq

def c6_check(h,rng):
    K,P,Q,r=hex_sample(h,20000,rng); c,s=np.cos(np.pi/3),np.sin(np.pi/3)
    rot=np.column_stack([c*r[:,0]-s*r[:,1],s*r[:,0]+c*r[:,1],r[:,2]])
    kz,bp,bq=hex_decode(rot,h)
    cx=h*(bp+bq/2); cy=h*bq*S3
    return np.mean((np.abs(rot[:,0]-cx)<1e-12)&(np.abs(rot[:,1]-cy)<1e-12)&(kz==K))

def sweep_hex(L,h,seeds=(0,1,2),step=0.25,nc=20000):
    grid=[round(10+j*step,6) for j in range(int(round(14/step))+1)]; ys=[]
    for e in grid:
        n=int(round(2**e)); acc=[]
        for s in seeds:
            K,P,Q,r=hex_sample(h,nc,np.random.default_rng((L,s,303)))
            kz,bp,bq=hex_decode(tomography(r,n,np.random.default_rng((L,s,int(round(e*100)),30))),h)
            acc.append(np.mean((kz==K)&(bp==P)&(bq==Q)))
        ys.append(np.mean(acc))
    xs=np.array(grid); ys=np.array(ys)
    def thr(t):
        if ys.max()<t: return None
        i=int(np.argmax(ys>=t)); return xs[0] if i==0 else xs[i-1]+(t-ys[i-1])*(xs[i]-xs[i-1])/(ys[i]-ys[i-1])
    return thr(.5),thr(.99),ys[list(xs).index(20.0)]

print(f"{'L':>4} {'lattice':>8} {'h':>11} {'points':>10} {'beyond L^3':>10}")
for L in (64,128,256):
    for name,cnt in (("cubic",lambda h:count_cf(h,False)),("FCC",lambda h:count_cf(h,True)),("hex",count_hex)):
        h=calib(cnt,L); c=cnt(h); print(f"{L:>4} {name:>8} {h:11.4e} {c:10d} {c-L**3:10d}",flush=True)
        if name=="hex":
            print(f"      C6 invariance (R_z pi/3 maps codeword onto codeword): {c6_check(h,np.random.default_rng(1)):.4f}",flush=True)
            t50,t99,a20=sweep_hex(L,h)
            print(f"      hex thresholds: 50% {t50:.2f}  99% {t99:.2f}  exact@2^20 {100*a20:.2f}%",flush=True)
