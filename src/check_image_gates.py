# Coherent image state: CNOT count after transpilation and position-conditioned states (main-text Methods, Image-level states)
import sys, os, numpy as np, importlib.util as u
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import UCRYGate, UCRZGate
from qiskit.quantum_info import Statevector, partial_trace, DensityMatrix
here=os.path.dirname(os.path.abspath(__file__))
spec=u.spec_from_file_location("reg",os.path.join(here,"regen_results.py")); reg=u.module_from_spec(spec); spec.loader.exec_module(reg)
L=256
for k in (1,2,3):
    HW=4**k; rng=np.random.default_rng(k); C=rng.integers(0,L,(HW,3)); R=reg.ball_encode(C,L)
    s=np.linalg.norm(R,axis=1); alpha=0.5*np.arccos(np.clip(s,-1,1))
    u_=R/np.where(s>0,s,1)[:,None]; th=np.arccos(np.clip(np.where(s>0,u_[:,2],1),-1,1)); ph=np.where(s>0,np.arctan2(u_[:,1],u_[:,0]),0)
    q=QuantumCircuit(2*k+2); addr=list(range(2,2*k+2)); A,D=0,1   # qubit 0 ancilla, 1 data
    q.h(addr); q.append(UCRYGate(list(2*alpha)),[A]+addr); q.cx(A,D)
    q.append(UCRYGate(list(th)),[D]+addr); q.append(UCRZGate(list(ph)),[D]+addr)
    t=transpile(q,basis_gates=["cx","ry","rz","h","u"],optimization_level=0)
    cx=t.count_ops().get("cx",0)
    sv=Statevector(t); worst=0
    for p in range(HW):
        # project address onto |p>, trace ancilla, compare data-qubit Bloch vector with r_c
        rho=DensityMatrix(sv); 
        bits=[(p>>i)&1 for i in range(2*k)]
        P=np.zeros(2**(2*k+2)); 
        idx=np.arange(2**(2*k+2)); m=np.ones_like(idx,bool)
        for i,b in enumerate(bits): m&=((idx>>(2+i))&1)==b
        v=sv.data*m; v/=np.linalg.norm(v)
        r=partial_trace(DensityMatrix(v),[0]+addr).data
        bloch=np.array([2*r[0,1].real,2*r[1,0].imag,(r[0,0]-r[1,1]).real])
        worst=max(worst,np.abs(bloch-R[p]).max())
    print(f"HW={HW}: CNOT {cx} (3HW+1={3*HW+1}), max Bloch deviation {worst:.2e}")
