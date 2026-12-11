# Supplementary Tables S13 and S14: decoder distortion vs shots (pooled over 3 seeds x 20,000 colors)
import numpy as np, importlib.util as u, os
spec=u.spec_from_file_location("reg",os.path.join(os.path.dirname(os.path.abspath(__file__)),"regen_results.py")); reg=u.module_from_spec(spec); spec.loader.exec_module(reg)
from skimage.color import rgb2lab, deltaE_ciede2000
def disp(v,N): return np.rint(255.0*v/N)
key={"II":11,"cube":12,"hu":13,"fib":14,"base":2}
for L in (64,128,256):
    N=L-1; fib=reg.Fibonacci(L)
    for e in (12,14,16,18,20,22):
        n=2**e; out={}
        for s in ("base","II","cube","hu","fib"):
            Cs=[];Ds=[]
            for seed in (0,1,2):
                C=reg.colors(L,seed,101,20000); rng=np.random.default_rng((L,seed,e,key[s]))
                if s=="base": dec=reg.baseline(C,L,n,rng)
                elif s=="II": dec=reg.ball_decode(reg.tomography(reg.ball_encode(C,L),n,rng),L)
                elif s=="cube": dec=reg.cube_decode(reg.tomography(reg.cube_encode(C,L),n,rng),L)
                elif s=="hu": dec=reg.hu_decode(reg.tomography(reg.hu_encode(C,L),n,rng),L)
                else: dec=fib.decode(reg.tomography(fib.encode(C),n,rng))
                Cs.append(C); Ds.append(dec)
            C=np.concatenate(Cs); dec=np.concatenate(Ds); t=disp(C,N); d=disp(dec,N)
            mse=np.mean((d-t)**2); out[s]=np.inf if mse==0 else 10*np.log10(255**2/mse)
            if s=="II" and e in (16,20):
                ne=np.any(dec!=C,1); w1=(np.max(np.abs(dec-C),1)[ne]<=1).mean()*100 if ne.any() else np.nan
                de=float(np.mean(deltaE_ciede2000(rgb2lab((t/255).reshape(-1,1,3)),rgb2lab((d/255).reshape(-1,1,3)))))
                print(f"S13 L={L} n=2^{e}: within1 {w1:.1f}  RMS {np.sqrt(mse):.2f}  PSNR {out[s]:.1f}  dE00 {de:.3f}")
        print(f"S14 L={L} n=2^{e}: "+"  ".join(f"{k} {out[k]:.1f}" for k in ("base","II","cube","hu","fib")))
