# Is the RGB-assigned (active) subset of the hexagonal codebook closed under R_z(pi/3)?
# Active = first L^3 points in lexicographic order (layer, row, position); the excess points carry no color.
import numpy as np, os
here=os.path.dirname(os.path.abspath(__file__))
src=open(os.path.join(here,"lattice_distortion_tables.py")).read()
exec(src[:src.index("def disp(")])
c,s=np.cos(np.pi/3),np.sin(np.pi/3)
for L in (64,128,256):
    M=L**3; h=calib(count_hex,L); T=hx_tables(h); tot=int(T[-1][-1]); I=np.arange(tot)
    K,P,Q=hx_u(I,T); X=np.column_stack([h*(P+Q/2),h*Q*S3,np.sin(K*h)])
    Y=np.column_stack([c*X[:,0]-s*X[:,1],s*X[:,0]+c*X[:,1],X[:,2]])
    J=hx_i(*hex_decode(Y,h),T)
    full=np.all(J>=0); exactmap=np.max(np.abs(np.column_stack([h*(hx_u(J,T)[1]+hx_u(J,T)[2]/2),h*hx_u(J,T)[2]*S3])-Y[:,:2]))
    act=I<M; leave=np.sum(act&(J>=M))
    ex=I[~act]; Kx,Px,Qx=hx_u(ex,T); rr=np.hypot(h*(Px+Qx/2),h*Qx*S3)
    print(f"L={L}: points {tot}, excess {tot-M}; full set invariant: {full} (max coord error {exactmap:.1e}); "
          f"active points sent outside the active set: {leave} of {M}; excess points: layer k={sorted(set(Kx.tolist()))}, distance from axis {np.round(rr,4).tolist()}")
