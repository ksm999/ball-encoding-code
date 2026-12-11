# Writes the indices of the 1,000 CIFAR-10 test images used in the manuscript (100 per class, drawn without
# replacement with NumPy PCG64, seed 20260921, from the official test batch in its official order).
# usage: python3 make_cifar_indices.py /path/to/cifar-10-batches-py/test_batch [out.csv]
import sys, pickle, numpy as np
with open(sys.argv[1],"rb") as f: y=np.asarray(pickle.load(f,encoding="bytes")[b"labels"])
rng=np.random.default_rng(20260921)
sel=[(c,i) for c in range(10) for i in rng.choice(np.nonzero(y==c)[0],100,replace=False)]
out=sys.argv[2] if len(sys.argv)>2 else "selected_indices.csv"
with open(out,"w") as f:
    f.write("class,index\n"); f.writelines(f"{c},{i}\n" for c,i in sel)
print(f"wrote {len(sel)} indices to {out}")
