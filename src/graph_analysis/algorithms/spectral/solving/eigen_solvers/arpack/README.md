# arpack

## Overview

Implicitly restarted Lanczos from ARPACK, with shift-invert mode for the smallest eigenvalues when the factorization is affordable.

## Components

| Component | Description |
|---|---|
| [solver.py](solver.py) | `ArpackEigenSolver`, the solver |
| [transform.py](transform.py) | `SpectralTransform`, plain Lanczos or shift-invert |
| [factorization_fill.py](factorization_fill.py) | Estimated fill of a sparse factorization, which decides `SpectralTransform.AUTO` |
