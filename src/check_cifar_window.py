# Window decoder vs exact nearest-codeword search on CIFAR-10 pixel estimates at 2^20 shots (L=256).
# usage: python3 check_cifar_window.py /path/to/cifar-10-batches-py/test_batch [L] [log2n] [n_pixels]
import sys, os, pickle, time, numpy as np, importlib.util as u
from scipy.spatial import cKDTree
here=os.path.dirname(os.path.abspath(__file__))
spec=u.spec_from_file_location("reg",os.path.join(here,"regen_results.py")); reg=u.module_from_spec(spec); spec.loader.exec_module(reg)
path=sys.argv[1]; L=int(sys.argv[2]) if len(sys.argv)>2 else 256; e=float(sys.argv[3]) if len(sys.argv)>3 else 20
npx=int(sys.argv[4]) if len(sys.argv)>4 else 1000000
N=L-1; n=int(round(2**e))
with open(path,"rb") as f: d=pickle.load(f,encoding="bytes")
X=np.asarray(d[b"data"],np.int64).reshape(-1,3,1024).transpose(0,2,1).reshape(-1,3)
Q=np.rint(N*X/255.0).astype(np.int64)
t=time.time(); allC=np.indices((L,L,L),dtype=np.int32).reshape(3,-1).T
B=reg.ball_encode(allC.astype(np.int64),L); tree=cKDTree(B); print(f"k-d tree over {len(B)} codewords built ({time.time()-t:.0f}s)",flush=True)
tot=dis=ties=0; dex=0.0
for seed in (0,1,2):
    rng=np.random.default_rng((seed,4242)); C=Q[rng.choice(len(Q),min(npx,len(Q)),replace=False)]
    R=reg.tomography(reg.ball_encode(C,L),n,np.random.default_rng((L,seed,int(e*100),4243)))
    W=reg.ball_decode(R,L)
    dk,k=tree.query(R); E=allC[k].astype(np.int64)
    dw=np.linalg.norm(R-reg.ball_encode(W,L),axis=1)
    diff=np.any(W!=E,1); worse=diff&(dw>dk+1e-12); tie=diff&~worse
    ew=np.all(W==C,1).mean(); ee=np.all(E==C,1).mean()
    tot+=len(C); dis+=worse.sum(); ties+=tie.sum(); dex=max(dex,abs(ew-ee))
    print(f"seed {seed}: {len(C)} pixels, window farther than exact: {worse.sum()}, ties: {tie.sum()}, exact recovery window {100*ew:.3f}% vs exact {100*ee:.3f}%",flush=True)
print(f"total {tot} estimates: disagreements {dis}, ties {ties}, largest change in exact recovery {100*dex:.4f} points")
