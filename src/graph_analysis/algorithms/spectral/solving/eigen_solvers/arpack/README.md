# arpack

## Overview

Implicitly restarted Lanczos from ARPACK, with shift-invert mode for the smallest eigenvalues when the factorization is affordable.

## Components

| Component | Description |
|---|---|
| [solver.py](solver.py) | `ArpackEigenSolver`, the solver, which estimates the fill of a factorization to decide `SpectralTransform.AUTO` |
| [transform.py](transform.py) | `SpectralTransform`, plain Lanczos or shift-invert |
