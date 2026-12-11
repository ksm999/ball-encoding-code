`selected_indices.csv` lists the 1,000 CIFAR-10 test images used in the manuscript (columns class,index; 100 per
class, drawn without replacement with NumPy PCG64, seed 20260921, from the official test batch in its official
order). It is written by `python src/make_cifar_indices.py <cifar-10-batches-py/test_batch> data/cifar10_indices/selected_indices.csv`.
CIFAR-10 itself is not redistributed.
