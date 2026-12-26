# eigen_solvers

## Overview

Implementations of `EigenSolver` for real symmetric matrices.

## Components

| Component | Description |
|---|---|
| [dense.py](dense.py) | `DenseEigenSolver`, LAPACK on the dense matrix |
| [arpack.py](arpack.py) | `ArpackEigenSolver`, Lanczos with shift-invert mode for the smallest eigenvalues |
| [lobpcg.py](lobpcg.py) | `LobpcgEigenSolver`, Jacobi-preconditioned LOBPCG |
