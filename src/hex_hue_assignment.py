# Hexagonal codebook with lexicographic color assignment: does R_z(pi/3) send each color to its HSL-shifted color? (L=64)
import numpy as np, os
here=os.path.dirname(os.path.abspath(__file__))
src=open(os.path.join(here,"lattice_distortion_tables.py")).read()
exec(src[:src.index("def disp(")])
from scipy.spatial import cKDTree
L=64; M=L**3
allC=np.indices((L,L,L)).reshape(3,-1).T.astype(np.int64)
B=reg.ball_encode(allC,L); c,s=np.cos(np.pi/3),np.sin(np.pi/3)
rot=lambda P: np.column_stack([c*P[:,0]-s*P[:,1],s*P[:,0]+c*P[:,1],P[:,2]])
_,shift=cKDTree(B).query(rot(B))              # HSL-shifted color of each color (Proposition 1)
h=calib(count_hex,L); T=hx_tables(h); I=np.arange(M)
K,Pp,Q=hx_u(I,T); X=np.column_stack([h*(Pp+Q/2),h*Q*S3,np.sin(K*h)])
J=hx_i(*hex_decode(rot(X),h),T)
print(f"colors sent to their hue-shifted color: {np.sum(J==shift)} of {M} ({100*np.mean(J==shift):.4f}%)")
