import os
import numpy as np, importlib.util
spec=importlib.util.spec_from_file_location('m',os.path.join(os.path.dirname(os.path.abspath(__file__)),"regen_results.py")); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
def ry(t): c,s=np.cos(t/2),np.sin(t/2); return np.array([[c,-s],[s,c]])
def rz(t): return np.diag([np.exp(-1j*t/2),np.exp(1j*t/2)])
def psi(r):                                  # |Psi_c> on d (x) a, Eq. (6)
    n=np.linalg.norm(r); a2=np.arccos(min(1,n)); th=np.arccos(r[2]/n) if n>0 else 0; ph=np.arctan2(r[1],r[0]) if n>0 else 0
    v=np.kron([1,0],[1,0]).astype(complex)
    v=np.kron(np.eye(2),ry(a2))@v
    CX=np.array([[1,0,0,0],[0,0,0,1],[0,0,1,0],[0,1,0,0]])   # basis |d a>: control a, target d
    v=CX@v; v=np.kron(rz(ph)@ry(th),np.eye(2))@v; return v
def ptrace_a(rho, P):                        # rho on p (x) d (x) a, trace a
    r=rho.reshape(P,2,2,P,2,2); return np.einsum('idjkdl->ijkl'.replace('d','x').replace('x','d',1),r) if False else np.einsum('ijaklA->ijkl',r[...,]) if False else np.trace(r,axis1=2,axis2=5).reshape(2*P,2*P)
def bloch(rho): return np.real([rho[0,1]+rho[1,0], 1j*(rho[0,1]-rho[1,0]), rho[0,0]-rho[1,1]])
def tdist(a,b): return 0.5*np.abs(np.linalg.eigvalsh(a-b)).sum()
rng=np.random.default_rng(0); L=64
worst=0
for trial in range(4000):
    P=2; C=rng.integers(0,L,(P,3)) if trial>2 else np.array([[63,0,0]]*2) if trial==0 else np.array([[63,0,0],[0,0,63]]) if trial==1 else np.array([[31,31,31]]*2)
    R=m.ball_encode(C,L)
    full=sum(np.kron(np.eye(P)[p],psi(R[p])) for p in range(P))/np.sqrt(P)
    rho=np.outer(full,full.conj()); red=ptrace_a(rho,P)
    deph=np.zeros_like(red)
    for p in range(P): deph[2*p:2*p+2,2*p:2*p+2]=red[2*p:2*p+2,2*p:2*p+2]
    td=tdist(red,deph)
    for p in range(P): assert np.allclose(bloch(P*red[2*p:2*p+2,2*p:2*p+2]),R[p],atol=1e-12)
    if trial<3: print(["two identical pure reds","pure red + pure blue","two mid-grays"][trial],"trace distance:",round(td,4))
    worst=max(worst,td)
print("max over 4000 random color pairs (L=64):",round(worst,4))
# equal-norm fidelity identity
for _ in range(5):
    s=rng.uniform(0,1); u=rng.normal(size=3); v=rng.normal(size=3); r=s*u/np.linalg.norm(u); q=s*v/np.linalg.norm(v)
    F=(1+r@q+np.sqrt(1-s*s)**2)/2
    print("F - (1 - d^2/4) =", F-(1-np.sum((r-q)**2)/4))

print("\n-- closed forms --")
def red_and_deph(R):
    P=len(R); full=sum(np.kron(np.eye(P)[p],psi(R[p])) for p in range(P))/np.sqrt(P)
    red=ptrace_a(np.outer(full,full.conj()),P); deph=np.zeros_like(red)
    for p in range(P): deph[2*p:2*p+2,2*p:2*p+2]=red[2*p:2*p+2,2*p:2*p+2]
    return red,deph
alpha=lambda r: np.arccos(min(1,np.linalg.norm(r)))/2
err=0
for _ in range(2000):
    C=rng.integers(0,L,(2,3)); R=m.ball_encode(C,L); red,deph=red_and_deph(R)
    err=max(err,abs(tdist(red,deph)-0.5*np.cos(alpha(R[0])-alpha(R[1]))))
print("two pixels: max |TD - cos(a_p-a_q)/2| =",err)
R=m.ball_encode(np.array([[63,0,0],[31,31,31]]),L); red,deph=red_and_deph(R)
print("pure red + mid-gray: TD =",round(tdist(red,deph),4)," formula",round(0.5*np.cos(alpha(R[0])-alpha(R[1])),4))
for P in (2,4,8):
    R=m.ball_encode(np.array([[40,23,23]]*P),L); red,deph=red_and_deph(R)
    print(f"HW={P} identical pixels: TD={tdist(red,deph):.4f}  1-1/HW={1-1/P:.4f}")
