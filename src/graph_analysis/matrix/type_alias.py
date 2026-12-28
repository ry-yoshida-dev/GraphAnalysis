import numpy as np
from scipy.sparse import csr_array
from scipy.sparse._base import _spbase  # pyright: ignore[reportPrivateUsage]

# Every matrix this package returns is a two-dimensional CSR array of float64 values.
type SparseMatrix = csr_array[np.float64, tuple[int, int]]

# SciPy has no public base type shared by its sparse arrays and matrices.
type SparseInput = _spbase[np.bool_ | np.integer | np.floating, tuple[int, int]]
