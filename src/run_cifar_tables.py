# Re-implementation of the CIFAR-10 experiments: main-text Table 4, Supplementary Table S5 (class-wise ball encoding),
# Supplementary Table S8 (ball rows) and the CIFAR-10 row of Supplementary Table S9 (chroma as the radius).
# Same protocol as the manuscript: 1,000 official test images (100 per class, PCG64 seed 20260921), 2^20 shots per
# pixel, n/3 shots per Pauli setting, three seeds, each metric of an image averaged over its three seeds first,
# 95% percentile bootstrap intervals over images (2,000 resamples). Measurement random streams differ from the
# original run, so values agree up to seed variation.
# usage: python3 run_cifar_tables.py /path/to/cifar-10-batches-py/test_batch [n_images_per_class]
import sys, os, pickle, time, numpy as np, importlib.util as u
from skimage.metrics import structural_similarity
from skimage.color import rgb2lab, deltaE_ciede2000
here=os.path.dirname(os.path.abspath(__file__))
spec=u.spec_from_file_location("reg",os.path.join(here,"regen_results.py")); reg=u.module_from_spec(spec); spec.loader.exec_module(reg)
src=open(os.path.join(here,"verify_ABCD.py")).read()
exec(src[src.index("def window_decode"):src.index("def certificate")])          # window_decode, chroma_encode

import skimage
_NEW=tuple(int(x) for x in skimage.__version__.split(".")[:2])>=(0,19)
def ssim(a,b):     # channel_axis from scikit-image 0.19, multichannel before
    if _NEW: return structural_similarity(a,b,channel_axis=2,data_range=255)
    return structural_similarity(a,b,multichannel=True,data_range=255)

with open(sys.argv[1],"rb") as f: dd=pickle.load(f,encoding="bytes")
X=np.asarray(dd[b"data"],np.uint8).reshape(-1,3,32,32).transpose(0,2,3,1); y=np.asarray(dd[b"labels"])
per=int(sys.argv[2]) if len(sys.argv)>2 else 100
rng=np.random.default_rng(20260921)
sel=np.concatenate([rng.choice(np.nonzero(y==c)[0],100,replace=False)[:per] for c in range(10)])
img=X[sel]; lab=y[sel]; I=len(sel); n=2**20
SCHEMES=[("Ball encoding","II"),("Centered RGB cube","cube"),("MSR-QCI cube","hu"),("Channel-wise angles","base"),("Chroma radius (S9)","chroma")]
def run(key,Q,L,seed):
    r=np.random.default_rng((L,seed,{"II":1,"cube":2,"hu":3,"base":4,"chroma":5}[key],2027))
    C=Q.reshape(-1,3)
    if key=="II": D=reg.ball_decode(reg.tomography(reg.ball_encode(C,L),n,r),L)
    elif key=="cube": D=reg.cube_decode(reg.tomography(reg.cube_encode(C,L),n,r),L)
    elif key=="hu": D=reg.hu_decode(reg.tomography(reg.hu_encode(C,L),n,r),L)
    elif key=="base": D=reg.baseline(C,L,n,r)
    else: D=window_decode(reg.tomography(chroma_encode(C,L),n,r),L,radius="chroma")
    return D.reshape(Q.shape)
def boot(v):
    b=np.random.default_rng(0).integers(0,len(v),(2000,len(v))); m=v[b].mean(1); return np.percentile(m,[2.5,97.5])
lab_orig=rgb2lab(img/255.0)
print(f"{I} images, n=2^20, three seeds\n")
print(f"{'Encoding':22s} {'Grid':>5s} {'Exact (%)':>26s} {'PSNR':>8s} {'SSIM':>7s} {'dE00':>6s} {'DecMSE':>7s}  [PSNR over images with no infinite value]")
for L in (64,128,256):
    N=L-1; Q=np.rint(N*img.astype(float)/255).astype(np.int64); Qd=np.rint(255*Q/N)
    # quantization only
    qd=Qd.astype(np.uint8); mse=((Qd-img)**2).mean((1,2,3))
    with np.errstate(divide="ignore"): ps=10*np.log10(255**2/mse)
    print(f"{'Quantization only':22s} {L:4d}^3 {'--':>26s} {np.mean(ps):8.2f} {np.mean([ssim(img[i],qd[i]) for i in range(I)]):7.4f} "
          f"{np.mean([deltaE_ciede2000(lab_orig[i],rgb2lab(qd[i]/255.0)).mean() for i in range(I)]):6.3f} {'--':>7s}")
    for name,key in SCHEMES:
        if key=="chroma" and L==64: continue
        t=time.time(); M={k:np.zeros((3,I)) for k in ("ex","ps","ss","de","dm")}; exc=np.zeros((3,I))
        for s in range(3):
            D=run(key,Q,L,s); Dd=np.rint(255*D/N); du=Dd.astype(np.uint8)
            M["ex"][s]=np.all(D==Q,-1).mean((1,2))
            mse=((Dd-img)**2).mean((1,2,3))
            with np.errstate(divide="ignore"): M["ps"][s]=10*np.log10(255**2/mse)
            M["ss"][s]=[ssim(img[i],du[i]) for i in range(I)]
            M["de"][s]=[deltaE_ciede2000(lab_orig[i],rgb2lab(du[i]/255.0)).mean() for i in range(I)]
            M["dm"][s]=((Dd-Qd)**2).mean((1,2,3))
        A={k:v.mean(0) for k,v in M.items()}                       # average over seeds per image
        lo,hi=boot(100*A["ex"]); fin=np.isfinite(A["ps"])
        print(f"{name:22s} {L:4d}^3 {100*A['ex'].mean():8.2f} [{lo:6.2f}, {hi:6.2f}]   {np.mean(A['ps']):8.2f} {A['ss'].mean():7.4f} "
              f"{A['de'].mean():6.3f} {A['dm'].mean():7.3f}  [{np.mean(A['ps'][fin]) if fin.any() else float('nan'):.2f} dB over {fin.sum()}]  ({time.time()-t:.0f}s)",flush=True)
        if key=="II" and L==256:
            cw=[100*A["ex"][lab==c].mean() for c in range(10)]
            print("   class-wise exact (S5, 256^3):","  ".join(f"{c:.2f}" for c in cw))
        if key=="II" and L==128:
            cw=[100*A["ex"][lab==c].mean() for c in range(10)]
            print("   class-wise exact (S5, 128^3):","  ".join(f"{c:.2f}" for c in cw))
