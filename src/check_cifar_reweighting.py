# Does the lightness distribution of CIFAR-10 explain why exact recovery is higher on CIFAR-10 than on uniform colors?
# usage: python3 check_cifar_reweighting.py /path/to/cifar-10-batches-py/test_batch [L] [log2n]
import sys, os, pickle, numpy as np, importlib.util as u
here=os.path.dirname(os.path.abspath(__file__))
spec=u.spec_from_file_location("reg",os.path.join(here,"regen_results.py")); reg=u.module_from_spec(spec); spec.loader.exec_module(reg)
path=sys.argv[1]; L=int(sys.argv[2]) if len(sys.argv)>2 else 256; e=float(sys.argv[3]) if len(sys.argv)>3 else 20
N=L-1; n=int(round(2**e)); K=10
with open(path,"rb") as f: d=pickle.load(f,encoding="bytes")
X=np.asarray(d[b"data"],np.int64).reshape(-1,3,1024).transpose(0,2,1).reshape(-1,3)     # all test pixels, RGB 0..255
Q=np.rint(N*X/255.0).astype(np.int64)                                                     # quantization of the main text
def bins(C):
    R=reg.ball_encode(C,L); z=R[:,2]; rho=np.hypot(R[:,0],R[:,1]); S=np.where(1-z*z>0,rho/np.sqrt(np.clip(1-z*z,1e-300,None)),0)
    bz=np.minimum((np.abs(z)*K).astype(int),K-1); bs=np.minimum((S*K).astype(int),K-1); return R,bz,bs
def run(C,seed):
    R,bz,bs=bins(C); D=reg.ball_decode(reg.tomography(R,n,np.random.default_rng((L,seed,int(e*100),909))),L)
    return np.all(D==C,1),bz,bs
U=np.random.default_rng((L,909)).integers(0,L,(600000,3)); okU,bzU,bsU=run(U,0)
rng=np.random.default_rng(1); Cc=Q[rng.choice(len(Q),min(600000,len(Q)),replace=False)]; okC,bzC,bsC=run(Cc,1)
print(f"L={L}, n=2^{e}: uniform exact {100*okU.mean():.2f}%   CIFAR-10 exact {100*okC.mean():.2f}%")
def predict(kU,kC,nb):
    acc=np.array([okU[kU==b].mean() if np.any(kU==b) else np.nan for b in range(nb)])
    w=np.bincount(kC,minlength=nb)/len(kC); m=~np.isnan(acc); return 100*np.sum(w[m]*acc[m])/w[m].sum()
print(f"uniform accuracy reweighted by the CIFAR-10 distribution of |z| alone: {predict(bzU,bzC,K):.2f}%")
print(f"... of (|z|, S) jointly ({K}x{K} bins):                         {predict(bzU*K+bsU,bzC*K+bsC,K*K):.2f}%")
print("|z| bin : uniform share  CIFAR share  uniform accuracy")
for b in range(K): print(f"[{b/K:.1f},{(b+1)/K:.1f}) : {100*np.mean(bzU==b):6.2f}%  {100*np.mean(bzC==b):6.2f}%  {100*okU[bzU==b].mean():6.2f}%")
