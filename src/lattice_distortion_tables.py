# Lattice codebooks with lexicographic color assignment: distortion vs shots on the colors of Table S14
import numpy as np, importlib.util as u, os
here=os.path.dirname(os.path.abspath(__file__))
src=open(os.path.join(here,"lat_cf_precise.py")).read(); exec(src[:src.index("for L in (64,128,256):")])
ex=open(os.path.join(here,"lat_exact.py")).read(); exec(ex[ex.index("S3=np.sqrt(3)/2"):ex.index("def c6_check")].replace("S3=np.sqrt(3)/2","S3=np.sqrt(3)/2",1))
spec=u.spec_from_file_location("reg",os.path.join(here,"regen_results.py")); reg=u.module_from_spec(spec); spec.loader.exec_module(reg)
from skimage.color import rgb2lab, deltaE_ciede2000

def cf_tables(h,fcc):
    R=int(np.floor((np.pi/2)/h)); U2=np.arange(-R,R+1)
    lo=np.zeros((2*R+1,2*R+1),np.int64); cnt=np.zeros_like(lo)
    for i,u1 in enumerate(range(-R,R+1)):
        rem=1-np.sin(h*u1)**2-np.sin(h*U2)**2; ok=rem>=0
        b=np.arcsin(np.sqrt(np.clip(rem,0,None)))
        l=np.ceil(-b/h-1e-12).astype(np.int64); hi=np.floor(b/h+1e-12).astype(np.int64)
        if fcc:
            par=(u1+U2)%2; l=l+((l+par)%2); hi=hi-((hi+par)%2); c=np.where(hi>=l,(hi-l)//2+1,0)
        else: c=np.where(hi>=l,hi-l+1,0)
        c[~ok]=0; lo[i]=l; cnt[i]=c
    return R,lo,cnt,np.concatenate([[0],np.cumsum(cnt.ravel())])
def cf_u(I,T,fcc):
    R,lo,cnt,off=T; k=np.searchsorted(off,I,side="right")-1; a=k//(2*R+1); b=k%(2*R+1)
    return np.column_stack([a-R,b-R,lo[a,b]+(I-off[k])*(2 if fcc else 1)])
def cf_i(U,T,fcc):
    R,lo,cnt,off=T; a=U[:,0]+R; b=U[:,1]+R; inr=(a>=0)&(a<=2*R)&(b>=0)&(b<=2*R)
    a=np.clip(a,0,2*R); b=np.clip(b,0,2*R); pos=(U[:,2]-lo[a,b])//(2 if fcc else 1)
    ok=inr&(pos>=0)&(pos<cnt[a,b]); return np.where(ok,off[a*(2*R+1)+b]+pos,-1)

def hx_tables(h):
    k,z=hex_layers(h); rows=[hex_rows(np.sqrt(max(1-zz*zz,0)),h) for zz in z]
    Q=max(len(r[0]) for r in rows)//2
    lo=np.zeros((len(k),2*Q+1),np.int64); cnt=np.zeros_like(lo)
    for i,(q,l,hi,c) in enumerate(rows): lo[i,q+Q]=l; cnt[i,q+Q]=c
    return k[0],Q,lo,cnt,np.concatenate([[0],np.cumsum(cnt.ravel())])
def hx_u(I,T):
    k0,Q,lo,cnt,off=T; j=np.searchsorted(off,I,side="right")-1; a=j//(2*Q+1); b=j%(2*Q+1)
    return a+k0, lo[a,b]+(I-off[j]), b-Q
def hx_i(K,P,Qq,T):
    k0,Q,lo,cnt,off=T; a=K-k0; b=Qq+Q; inr=(a>=0)&(a<lo.shape[0])&(b>=0)&(b<=2*Q)
    a=np.clip(a,0,lo.shape[0]-1); b=np.clip(b,0,2*Q); pos=P-lo[a,b]
    ok=inr&(pos>=0)&(pos<cnt[a,b]); return np.where(ok,off[a*(2*Q+1)+b]+pos,-1)

def disp(v,N): return np.rint(255.0*v/N)
for L in (64,128,256):
    N=L-1; M=L**3
    for name in ("cubic","FCC","hex"):
        if name=="hex": h=calib(count_hex,L); T=hx_tables(h)
        else: fcc=name=="FCC"; h=calibrate_h(L,fcc); T=cf_tables(h,fcc)
        out=[]
        for e in (12,14,16,18,20,22):
            Cs=[];Ds=[]
            for seed in (0,1,2):
                C=reg.colors(L,seed,101,20000); I=C[:,0]*L*L+C[:,1]*L+C[:,2]
                rng=np.random.default_rng((L,seed,e,50+("cubic","FCC","hex").index(name)))
                if name=="hex":
                    K,P,Qq=hx_u(I,T); r=np.column_stack([h*(P+Qq/2),h*Qq*S3,np.sin(K*h)])
                    assert np.all(hx_i(K,P,Qq,T)==I)
                    kz,bp,bq=hex_decode(tomography(r,2**e,rng),h); J=hx_i(kz,bp,bq,T)
                else:
                    U=cf_u(I,T,fcc); assert np.all(cf_i(U,T,fcc)==I)
                    J=cf_i(decode(tomography(np.sin(h*U),2**e,rng),h,fcc),T,fcc)
                J=np.where((J<0)|(J>=M),M-1,J)
                Cs.append(C); Ds.append(np.column_stack([J//(L*L),(J//L)%L,J%L]))
            C=np.concatenate(Cs); D=np.concatenate(Ds); t=disp(C,N); d=disp(D,N); mse=np.mean((d-t)**2)
            ne=np.any(D!=C,1); w1=(np.max(np.abs(D-C),1)[ne]<=1).mean()*100 if ne.any() else float('nan')
            de=float(np.mean(deltaE_ciede2000(rgb2lab((t/255).reshape(-1,1,3)),rgb2lab((d/255).reshape(-1,1,3)))))
            out.append(f"2^{e}: ex {100*(1-ne.mean()):.1f} w1 {w1:.1f} PSNR {('inf' if mse==0 else f'{10*np.log10(255**2/mse):.1f}')} dE {de:.3f}")
        print(f"L={L} {name}: "+" | ".join(out),flush=True)
