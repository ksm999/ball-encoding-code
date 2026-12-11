import os
import numpy as np, pandas as pd, importlib.util as u
spec=u.spec_from_file_location("reg",os.path.join(os.path.dirname(os.path.abspath(__file__)),"regen_results.py")); reg=u.module_from_spec(spec); spec.loader.exec_module(reg)

print("=== E. per-seed threshold spread (main Table 3 caption: <=0.04 at 50%, <=0.06 at 99%) ===")
d=pd.read_csv(os.path.join(os.environ.get("RES","results_q"),"sweep_shots.csv"))
def thr(x,y,t):
    if y.max()<t: return np.nan
    i=int(np.argmax(y>=t)); return x[0] if i==0 else x[i-1]+(t-y[i-1])*(x[i]-x[i-1])/(y[i]-y[i-1])
mx={0.5:0,0.99:0}
for (s,L),g in d.groupby(["scheme","L"]):
    for t in (0.5,0.99):
        v=[thr(gg.sort_values("log2S").log2S.to_numpy(),gg.sort_values("log2S").exact.to_numpy(),t) for _,gg in g.groupby("seed")]
        v=np.array(v,float)
        if np.all(np.isfinite(v)):
            sp=v.max()-v.min(); mx[t]=max(mx[t],sp)
            print(f"  {s:5s} L={L:3d} {int(t*100):2d}%: seeds {np.round(v,3)} spread {sp:.3f}")
print(f"  MAX spread 50%: {mx[0.5]:.3f}   99%: {mx[0.99]:.3f}")

print("\n=== F1. fraction of codewords with |z|<0.1 (main: 27 to 28%; slab = 15% of ball volume) ===")
for L in (64,128,256):
    N=L-1; ell=np.arange(0,2*N+1); z=1-ell/N
    # count colors per ell: sum over D (parity of ell, D<=m) of K = 6D (D>0) or 1 (D=0)
    m=np.minimum(ell,2*N-ell); cnt=np.zeros(len(ell))
    for i,(e,mm) in enumerate(zip(ell,m)):
        D=np.arange(e%2,mm+1,2); cnt[i]=np.sum(np.where(D>0,6*D,1))
    assert cnt.sum()==L**3
    print(f"  L={L}: {100*cnt[np.abs(z)<0.1].sum()/L**3:.2f}%")
print(f"  slab volume fraction: {100*(0.2-2*0.1**3/3)*3/4:.2f}%")

print("\n=== F2. 60/120-degree rotation about the gray axis, L=64 (main Table 2) ===")
L=64;N=L-1
C=np.indices((L,L,L)).reshape(3,-1).T.astype(np.int64)
def hsl_shift(C,k):          # color with hue shifted by 60k deg, same lightness and saturation
    mx,mn=C.max(1),C.min(1); ell=mx+mn; D=mx-mn
    j,_=reg.hue_index(C); jj=np.where(D>0,np.mod(j+k*D,np.maximum(6*D,1)),0)
    return reg.color_from_index(ell,D,jj)
for name,shift in (("centered cube",True),("MSR-QCI cube",False)):
    for deg in (60,120):
        a=np.deg2rad(deg); n=np.ones(3)/np.sqrt(3)
        K=np.array([[0,-n[2],n[1]],[n[2],0,-n[0]],[-n[1],n[0],0]])
        R=np.cos(a)*np.eye(3)+np.sin(a)*K+(1-np.cos(a))*np.outer(n,n)
        if shift: X=(2*C/N-1)@R.T; Cp=(X+1)*N/2
        else:     X=(C/N)@R.T;     Cp=X*N
        Cr=np.rint(Cp); onto=np.all(np.abs(Cp-Cr)<1e-9,1)&np.all((Cr>=0)&(Cr<=N),1)
        tgt=hsl_shift(C,deg//60)
        hs=onto&np.all(Cr.astype(np.int64)==tgt,1)
        print(f"  {name:14s} {deg:3d} deg: onto codebook {100*onto.mean():6.2f}%  HSL shift {100*hs.mean():6.2f}%")
# ball: R_z(60k) on ball codewords
Rb=reg.ball_encode(C,L)
for k in (1,2):
    a=k*np.pi/3; Rr=np.column_stack([np.cos(a)*Rb[:,0]-np.sin(a)*Rb[:,1],np.sin(a)*Rb[:,0]+np.cos(a)*Rb[:,1],Rb[:,2]])
    dec=reg.ball_decode(Rr,L); ok=np.all(np.abs(reg.ball_encode(dec,L)-Rr)<1e-9,1)
    hs=np.all(dec==hsl_shift(C,k),1)
    print(f"  ball encoding  {60*k:3d} deg: onto codebook {100*ok.mean():6.2f}%  HSL shift {100*hs.mean():6.2f}%")

print("\n=== F3. Corollary 2 necessary budget (main: 32,403, 131,893 and 532,214 copies at delta=0.01) ===")
for L in (64,128,256):
    N=L-1; M=L**3; dd=[];w=[]
    for e in range(1,2*N):
        m=min(e,2*N-e); z=1-e/N; rad=np.sqrt(1-z*z)
        D=np.arange(e%2,m+1,2); D=D[D>0]
        rho=D/m*rad; dd.append(2*rho*np.sin(np.pi/(6*D))); w.append(3*D)
    dd=np.concatenate(dd); w=np.concatenate(w).astype(float)
    F=1-dd**2/4
    def rhs(n): return np.sum(w*(1-np.sqrt(1-F**n)))/M
    lo,hi=1,2**30
    while hi-lo>1:
        mid=(lo+hi)//2
        if rhs(mid)>0.01: lo=mid
        else: hi=mid
    print(f"  L={L}: RHS>0.01 for every integer n < {hi:,} (log2 {np.log2(hi):.3f})")
