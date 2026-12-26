# eigen_solvers

## Overview

Implementations of `EigenSolver`.

## Components

| Component | Description |
|---|---|
| [dense.py](dense.py) | `DenseEigenSolver`, LAPACK on the dense matrix |
| [arpack/](arpack/README.md) | `ArpackEigenSolver`, Lanczos with shift-invert mode for the smallest eigenvalues |
| [lobpcg.py](lobpcg.py) | `LobpcgEigenSolver`, Jacobi-preconditioned LOBPCG |
