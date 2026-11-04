import numpy as np
from scipy.optimize import brentq
delta=0.01; LN=np.log(1/(8*delta*(1-2*delta)))
def log2(x): return np.log2(x)
print("ln term:",LN)
for L in (64,128,256):
    M=L**3
    # --- original statement (as in manuscript) ---
    old_pure=M/16*LN; old_gen=M**(2/3)/9.26*LN
    # --- (a): ln(1/F) <= (1-F)/F  ->  n >= F/(1-F) * LN
    eps_pure=8/M;        a_pure=(1-eps_pure)/eps_pure*LN
    eps_gen=4.63*M**(-2/3); a_gen=(1-eps_gen)/eps_gen*LN
    # --- (a)+(b): caps in u4 >= -sin(w/2): K*pi*(w - sin w) <= pi^2 + 2*pi*w, K = M/2, solve exactly for w*
    K=M/2
    f=lambda w: K*np.pi*(w-np.sin(w)) - (np.pi**2+2*np.pi*w)
    w=brentq(f,1e-9,1.0); eps_b=np.sin(w/2)**2      # 1-F <= sin^2(w/2)
    b_gen=(1-eps_b)/eps_b*LN
    # closed form constant used in the theorem: c_M = 1/4 * (2(pi+2 w1)/0.158)^(2/3), w1 = (2(pi+2)/(0.158 M))^(1/3)
    w1=min(1,(2*(np.pi+2)/(0.158*M))**(1/3)); cM=0.25*(2*(np.pi+2*w1)/0.158)**(2/3)
    c_gen=(M**(2/3)/cM-1)*LN
    print(f"L={L}: old pure {log2(old_pure):.2f} gen {log2(old_gen):.2f} | (a) pure {log2(a_pure):.3f} gen {log2(a_gen):.2f} "
          f"| (a)+(b) exact gen {log2(b_gen):.2f} (eps*M^(2/3)={eps_b*M**(2/3):.3f}) | closed-form c_M={cM:.3f} gen {log2(c_gen):.2f}")
