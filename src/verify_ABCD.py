import os
import numpy as np, importlib.util as u, time, sys
from scipy.spatial import cKDTree
spec=u.spec_from_file_location("reg",os.path.join(os.path.dirname(os.path.abspath(__file__)),"regen_results.py")); reg=u.module_from_spec(spec); spec.loader.exec_module(reg)
GR=[64,128,256]; SEEDS=[0,1,2]; STEP=0.25
GRID=[round(10+k*STEP,6) for k in range(int(round(14/STEP))+1)]
def P(*a): print(*a,flush=True)
def thr(xs,ys,t):
    xs=np.asarray(xs);ys=np.asarray(ys)
    if ys.max()<t: return None
    i=int(np.argmax(ys>=t)); return float(xs[0]) if i==0 else float(xs[i-1]+(t-ys[i-1])*(xs[i]-xs[i-1])/(ys[i]-ys[i-1]))

# ---------------- window decoder variants (same candidate set as regen ball_decode) ----------------
def window_decode(R,L,metric="euc",radius="sat"):
    N=L-1; x,y,z=R[:,0],R[:,1],R[:,2]
    rho,phi=np.hypot(x,y),np.mod(np.arctan2(y,x),2*np.pi)
    if metric=="asin": A=np.arcsin(np.clip(R,-1,1))
    l0=np.rint(N*(1-z)).astype(np.int64)
    best=np.full(len(R),np.inf); bl=np.zeros(len(R),np.int64); bD=bl.copy(); bj=bl.copy()
    for dl in range(-3,4):
        ell=np.clip(l0+dl,0,2*N); zc=1.0-ell/N; m=np.minimum(ell,2*N-ell)
        rad=np.sqrt(np.clip(1-zc*zc,0,None)); par=ell%2
        if radius=="sat": D0=np.where(rad>0,m*rho/np.maximum(rad,1e-300),0.0)
        else:             D0=N*rho
        Dc=2*np.rint((D0-par)/2).astype(np.int64)+par
        for D in (Dc-2,Dc,Dc+2,par,m):
            ok=(D>=0)&(D<=m)&((D-par)%2==0); Ds=np.where(ok,D,par)
            if radius=="sat": rr=np.where(m>0,Ds/np.maximum(m,1),0.0)*rad
            else:             rr=Ds/N
            j0=np.where(Ds>0,np.rint(3*Ds*phi/np.pi).astype(np.int64),0)
            for dj in (-1,0,1):
                j=np.where(Ds>0,np.mod(j0+dj,np.maximum(6*Ds,1)),0)
                ang=np.where(Ds>0,j*np.pi/(3*np.maximum(Ds,1)),0.0)
                cx,cy=rr*np.cos(ang),rr*np.sin(ang)
                if metric=="euc": d2=(x-cx)**2+(y-cy)**2+(z-zc)**2
                else: d2=(A[:,0]-np.arcsin(cx))**2+(A[:,1]-np.arcsin(cy))**2+(A[:,2]-np.arcsin(zc))**2
                d2=np.where(ok,d2,np.inf); bt=d2<best
                best=np.where(bt,d2,best); bl=np.where(bt,ell,bl); bD=np.where(bt,Ds,bD); bj=np.where(bt,j,bj)
    return reg.color_from_index(bl,bD,bj)

def chroma_encode(C,L):
    N=L-1; mx,mn=C.max(1),C.min(1); ell,D=mx+mn,mx-mn; z=1.0-ell/N
    j,_=reg.hue_index(C); H=np.where(D>0,j*np.pi/(3*np.maximum(D,1)),0.0); r=D/N
    return np.stack([r*np.cos(H),r*np.sin(H),z],1)

def certificate(R,L,dW):
    N=L-1; x,y,z=R[:,0],R[:,1],R[:,2]; rho=np.hypot(x,y)
    l0=np.rint(N*(1-z)).astype(np.int64)
    lo=np.clip(l0-3,0,2*N); hi=np.clip(l0+3,0,2*N)
    ok=np.ones(len(R),bool)
    zlo=1-(lo-1)/N; zhi=1-(hi+1)/N
    ok&=np.where(lo>0,np.abs(z-zlo)>dW,True)
    ok&=np.where(hi<2*N,np.abs(z-zhi)>dW,True)
    for dl in range(-3,4):
        ell=np.clip(l0+dl,0,2*N); zc=1.0-ell/N; m=np.minimum(ell,2*N-ell)
        rad=np.sqrt(np.clip(1-zc*zc,0,None)); par=ell%2
        D0=np.where(rad>0,m*rho/np.maximum(rad,1e-300),0.0)
        Dc=2*np.rint((D0-par)/2).astype(np.int64)+par
        for cand in (Dc-4,Dc+4,par+2,m-2):
            valid=(cand>par)&(cand<m)&(cand!=Dc-2)&(cand!=Dc)&(cand!=Dc+2)
            rc=np.where(m>0,cand/np.maximum(m,1),0.0)*rad
            ok&=np.where(valid,np.abs(rho-rc)>dW,True)
    return ok

t0=time.time()
P("################ A + B : decoder check and arcsin decoding (ball encoding, fine sweep, same estimates as Table 3)")
# R1-3 counterexample
L=256;N=L-1
r=np.array([[0.0252,0.0,1-0.1/N]])
W=window_decode(r,L); dW=np.linalg.norm(r-reg.ball_encode(W,L),axis=1)
P(f"R1-3 example: window -> {W[0].tolist()} dist {dW[0]:.5f}; nearest (3,2,2) dist {np.linalg.norm(r-reg.ball_encode(np.array([[3,2,2]]),L)):.5f}; certificate holds: {bool(certificate(r,L,dW)[0])}")
for L in GR:
    N=L-1
    allC=np.indices((L,L,L),dtype=np.int32).reshape(3,-1).T
    Pts=reg.ball_encode(allC.astype(np.int64),L)
    tree=cKDTree(Pts,leafsize=32,balanced_tree=False,compact_nodes=False)
    tot=0; dis=0; ties=0; disn=[]; certfail=0; certfailn=[]; certwrong=0
    curves={"window":{e:[] for e in GRID},"exact":{e:[] for e in GRID},"asin":{e:[] for e in GRID}}
    for seed in SEEDS:
        C=reg.colors(L,seed,101,20000); enc=reg.ball_encode(C,L)
        for e in GRID:
            n=int(round(2**e)); ek=int(round(e*100))
            R=reg.tomography(enc,n,np.random.default_rng((L,seed,ek,11)))
            W=window_decode(R,L)
            dX,ix=tree.query(R,workers=2); X=allC[ix].astype(np.int64)
            dW=np.linalg.norm(R-reg.ball_encode(W,L),axis=1)
            diff=np.any(W!=X,1); tie=diff&(np.abs(dW-dX)<1e-12)
            dis+=int((diff&~tie).sum()); ties+=int(tie.sum()); tot+=len(R)
            if (diff&~tie).any(): disn.append(e)
            cert=certificate(R,L,dW); certfail+=int((~cert).sum())
            if (~cert).any(): certfailn.append(e)
            Cert=np.where(cert[:,None],W,X)
            certwrong+=int((np.any(Cert!=X,1)&~(np.abs(np.linalg.norm(R-reg.ball_encode(Cert,L),axis=1)-dX)<1e-12)).sum())
            A=window_decode(R,L,metric="asin")
            curves["window"][e].append(np.all(W==C,1).mean()); curves["exact"][e].append(np.all(X==C,1).mean()); curves["asin"][e].append(np.all(A==C,1).mean())
    cw={k:[np.mean(v[e]) for e in GRID] for k,v in curves.items()}
    maxd=100*max(abs(a-b) for a,b in zip(cw["window"],cw["exact"]))
    tw=[thr(GRID,cw["window"],t) for t in (.5,.99)]; tx=[thr(GRID,cw["exact"],t) for t in (.5,.99)]; ta=[thr(GRID,cw["asin"],t) for t in (.5,.99)]
    P(f"L={L}: estimates {tot}; window!=exact (non-tie) {dis}, ties {ties}; max n with disagreement 2^{max(disn) if disn else '-'}")
    P(f"       max |exact-recovery diff| window vs exact over sweep points: {maxd:.4f} pp; thresholds window {np.round(tw,3)} exact {np.round(tx,3)}")
    P(f"       certificate failed (passed to exact): {certfail} = {100*certfail/tot:.3f}%; max n with failure 2^{max(certfailn) if certfailn else '-'}; certified!=exact (non-tie): {certwrong}")
    P(f"       arcsin-metric decoding thresholds {np.round(ta,3)}; lowering vs Euclidean window: 50% {tw[0]-ta[0]:.3f}, 99% {tw[1]-ta[1]:.3f} (log2 n)")
    del tree,Pts,allC
    P(f"       [{time.time()-t0:.0f}s]")

P("\n################ C : chroma radius vs saturation radius, fine sweep (same colors)")
import json
T=json.load(open(os.path.join(os.environ.get("RES",os.path.join(os.path.dirname(os.path.abspath(__file__)),"results_q")),"thresholds_all.json")))
for L in GR:
    ys=[]
    for e in GRID:
        n=int(round(2**e)); ek=int(round(e*100)); acc=[]
        for seed in SEEDS:
            C=reg.colors(L,seed,101,20000)
            R=reg.tomography(chroma_encode(C,L),n,np.random.default_rng((L,seed,ek,16)))
            acc.append(np.all(window_decode(R,L,radius="chroma")==C,1).mean())
        ys.append(np.mean(acc))
    tc=[thr(GRID,ys,t) for t in (.5,.99)]; tb=T[f"II_{L}"]
    P(f"L={L}: chroma 50% {tc[0]:.3f} (ball {tb[0]:.3f}, x{2**(tc[0]-tb[0]):.2f})  99% {tc[1]:.3f} (ball {tb[1]:.3f}, x{2**(tc[1]-tb[1]):.2f})")

P("\n################ D : distortion vs shots, all structured encodings and baseline (display scale)")
from skimage.color import rgb2lab, deltaE_ciede2000
def disp(v,N): return np.rint(255.0*v/N)
for L in GR:
    N=L-1; fib=reg.Fibonacci(L)
    for e in (12,14,16,18,20,22):
        n=2**e; row={}
        for s in ("base","II","cube","hu","fib"):
            ps=[];de=[]
            for seed in SEEDS:
                C=reg.colors(L,seed,101,20000); rng=np.random.default_rng((L,seed,e,{"II":11,"cube":12,"hu":13,"fib":14,"base":2}[s]))
                if s=="base": dec=reg.baseline(C,L,n,rng)
                elif s=="II": dec=reg.ball_decode(reg.tomography(reg.ball_encode(C,L),n,rng),L)
                elif s=="cube": dec=reg.cube_decode(reg.tomography(reg.cube_encode(C,L),n,rng),L)
                elif s=="hu": dec=reg.hu_decode(reg.tomography(reg.hu_encode(C,L),n,rng),L)
                else: dec=fib.decode(reg.tomography(fib.encode(C),n,rng))
                t=disp(C,N); d=disp(dec,N); mse=np.mean((d-t)**2)
                ps.append(np.inf if mse==0 else 10*np.log10(255**2/mse))
                de.append(float(np.mean(deltaE_ciede2000(rgb2lab((t/255).reshape(-1,1,3)),rgb2lab((d/255).reshape(-1,1,3))))))
            row[s]=(np.mean(ps),np.mean(de))
        order=sorted(row,key=lambda k:-row[k][0])
        P(f"L={L} n=2^{e}: "+"  ".join(f"{k} {row[k][0]:.1f}dB/{row[k][1]:.3f}" for k in ("base","II","cube","hu","fib"))+f"   PSNR order: {'>'.join(order)}")
    del fib
P(f"done [{time.time()-t0:.0f}s]")
