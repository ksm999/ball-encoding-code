# Table 4 footnote: how many CIFAR-10 images does the channel-wise baseline reconstruct without error at 256^3, 2^20 shots,
# and how does the mean PSNR depend on the way the three seeds are combined?
# usage: python3 check_baseline_cifar_psnr.py /path/to/cifar-10-batches-py/test_batch
import sys, os, pickle, numpy as np, importlib.util as u
here=os.path.dirname(os.path.abspath(__file__))
spec=u.spec_from_file_location("reg",os.path.join(here,"regen_results.py")); reg=u.module_from_spec(spec); spec.loader.exec_module(reg)
with open(sys.argv[1],"rb") as f: dd=pickle.load(f,encoding="bytes")
X=np.asarray(dd[b"data"],np.uint8).reshape(-1,3,32,32).transpose(0,2,3,1); y=np.asarray(dd[b"labels"])
rng=np.random.default_rng(20260921)                      # selection of the main text: 100 per class, official order
sel=np.concatenate([rng.choice(np.nonzero(y==c)[0],100,replace=False) for c in range(10)])
L=256; N=L-1; n=2**20
Q=np.rint(N*X[sel].astype(float)/255).astype(np.int64).reshape(len(sel),-1,3)   # quantized images (levels)
mse=np.zeros((3,len(sel)))
for s in range(3):
    D=reg.baseline(Q.reshape(-1,3),L,n,np.random.default_rng((L,s,2026))).reshape(Q.shape)
    t=np.rint(255*Q/N); d=np.rint(255*D/N)                                       # display scale
    mse[s]=np.mean((d-t)**2,axis=(1,2))
perfect=mse==0
print(f"{len(sel)} images; error-free per seed: {perfect.sum(1).tolist()}; in all three seeds: {perfect.all(0).sum()}; in at least one seed: {perfect.any(0).sum()}")
m_avg=mse.mean(0)                                         # (a) MSE averaged over seeds, then PSNR
fin=m_avg>0
print(f"(a) seeds averaged as MSE: {np.sum(~fin)} images with zero mean MSE; mean PSNR over the other {fin.sum()}: {np.mean(10*np.log10(255**2/m_avg[fin])):.1f} dB")
with np.errstate(divide="ignore"): ps=10*np.log10(255**2/mse)   # (b) PSNR per seed, then averaged (inf if any seed is perfect)
pb=ps.mean(0); fb=np.isfinite(pb)
print(f"(b) seeds averaged as PSNR: {np.sum(~fb)} images with infinite PSNR; mean PSNR over the other {fb.sum()}: {np.mean(pb[fb]):.1f} dB")
print(f"pooled exact recovery: {100*np.mean(np.all(np.stack([reg.baseline(Q.reshape(-1,3),L,n,np.random.default_rng((L,s,2026))) for s in range(1)])==Q.reshape(1,-1,3),2)):.2f}% (seed 0)")
