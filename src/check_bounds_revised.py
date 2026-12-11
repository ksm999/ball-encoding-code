# Theorem 2 as revised (Table 3 rows "general lower bound" and "pure-state lower bound"), delta = 0.01,
# and the packing cap on the closest pair of any L^3 single-qubit states quoted in the response (comment 2.8).
import numpy as np
d=0.01; LN=np.log(1/(8*d*(1-2*d)))
for L in (64,128,256):
    M=L**3; N=L-1
    w1=min(1,(2*(np.pi+2)/(0.158*M))**(1/3)); cM=0.25*(2*(np.pi+2*w1)/0.158)**(2/3)
    gen=(M**(2/3)/cM-1)*LN                       # any qubit codebook
    pure_log=(M/8-1)*LN; pure_sym=(1-d)*M-1      # packing term and symmetric-subspace term (Kvashchuk et al.)
    pure=max(pure_log,pure_sym)
    K=M; v1=min(1,((np.pi+2)/(0.158*K))**(1/3)); w=((np.pi+2*v1)/(0.158*K))**(1/3); cap=np.sin(w/2)
    print(f"L={L}: general n >= {int(np.ceil(gen)):,} (log2 {np.log2(gen):.3f}); pure n >= {int(np.ceil(pure)):,} (log2 {np.log2(pure):.3f}; "
          f"{'symmetric-subspace' if pure_sym>pure_log else 'packing'} term); closest-pair trace distance of any L^3 states <= {cap:.3e} "
          f"vs ball 1/(2N) = {1/(2*N):.3e} (ratio {cap*2*N:.2f})")
