# eigen_solvers

## Overview

Implementations of `EigenSolver`.

## Components

| Component | Description |
|---|---|
| [automatic.py](automatic.py) | `AutomaticEigenSolver`, LAPACK for small matrices and ARPACK otherwise |
| [dense.py](dense.py) | `DenseEigenSolver`, LAPACK on the dense matrix |
| [arpack/](arpack/README.md) | `ArpackEigenSolver`, Lanczos with shift-invert mode for the smallest eigenvalues |
| [lobpcg.py](lobpcg.py) | `LobpcgEigenSolver`, Jacobi-preconditioned LOBPCG |
