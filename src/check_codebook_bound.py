import numpy as np
from scipy.optimize import brentq
delta=0.01
def rings(L):
    N=L-1; out=[]                     # (pairs per ring, chord d)
    for ell in range(1,2*N):
        m=min(ell,2*N-ell); z=1-ell/N; R=np.sqrt(1-z*z)
        for D in range(ell%2, m+1, 2):
            if D==0: continue
            rho=D/m*R; d=2*rho*np.sin(np.pi/(6*D))
            out.append((3*D,d))
    a=np.array(out); return a[:,0],a[:,1]
for L in (64,128,256):
    M=L**3; P,d=rings(L); F=1-d*d/4
    assert P.sum()*2 + L == M   # every chromatic codeword matched; the L grays are unmatched
    def Pbar(log2n):
        n=2.0**log2n
        return (P*(1-np.sqrt(np.clip(1-F**n,0,1)))).sum()/M
    x=brentq(lambda t: Pbar(t)-delta, 5, 40)
    # two-state bound for the closest pair (d_min = 1/N): pair error sum >= 1 - sqrt(1-F^n)
    N=L-1; Fmin=1-1/(4*N*N)
    print(f"L={L}: matching bound for 99% average recovery n >= 2^{x:.2f};  pairs {int(P.sum())}, min chord*N={d.min()*N:.3f}")
