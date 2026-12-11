# Main-text Table 1: round trip, codewords on the sphere, minimum Bloch separation of the ball encoding
# (exhaustive at 64^3 and 128^3, 4x10^5 sampled codewords at 256^3) and of the Fibonacci arrangement of L^3 pure states.
import os, sys, time, numpy as np, importlib.util as u
from scipy.spatial import cKDTree
here=os.path.dirname(os.path.abspath(__file__))
spec=u.spec_from_file_location("reg",os.path.join(here,"regen_results.py")); reg=u.module_from_spec(spec); spec.loader.exec_module(reg)
grids=[int(a) for a in sys.argv[1:]] or [64,128,256]
for L in grids:
    t=time.time(); N=L-1; M=L**3
    C=np.indices((L,L,L),dtype=np.int32).reshape(3,-1).T.astype(np.int64)
    R=reg.ball_encode(C,L)
    rt=np.mean(np.concatenate([np.all(reg.ball_decode(R[k:k+1000000],L)==C[k:k+1000000],1) for k in range(0,M,1000000)]))
    nrm=np.linalg.norm(R,axis=1); face=(C.min(1)==0)|(C.max(1)==N)
    on=np.abs(nrm-1)<1e-12
    tree=cKDTree(R)
    if L<=128: d,_=tree.query(R,k=2); dmin=d[:,1].min(); med=np.median(d[:,1]); how="exhaustive"
    else:
        idx=np.random.default_rng(L).choice(M,400000,replace=False); d,_=tree.query(R[idx],k=2); dmin=d[:,1].min(); med=np.median(d[:,1]); how="4e5 sampled"
    del tree, C, R
    i=np.arange(M); z=1-(2*i+1)/M; ph=i*np.pi*(3-np.sqrt(5)); s=np.sqrt(1-z*z)
    F=np.column_stack([s*np.cos(ph),s*np.sin(ph),z]); fd,_=cKDTree(F).query(F,k=2)
    print(f"L={L}: round trip {100*rt:.4f}%  on sphere {on.sum()} (faces of the RGB cube {face.sum()}, equal sets: {bool(np.all(on==face))})  "
          f"ball d_min {dmin:.6e} ({how}; 1/N={1/N:.6e}; median NN {med:.4e})  Fibonacci d_min {fd[:,1].min():.3e}  ({time.time()-t:.0f}s)",flush=True)
