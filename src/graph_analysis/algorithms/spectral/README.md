# spectral

## Overview

Eigenpairs of the Laplacian and adjacency matrices of undirected graphs, and the analyses built on them. The eigen solver is chosen by `EigenSolverMethod`, and spectral clustering's assignment step by `ClusterAssignment`.

## Components

| Component | Description |
|---|---|
| [analyzer.py](analyzer.py) | `SpectralAnalyzer`: spectra, algebraic connectivity, Fiedler vector, embedding |
| [clustering.py](clustering.py) | `SpectralClustering`, clusters from a Laplacian embedding |
| [decomposition.py](decomposition.py) | `SpectralDecomposition`, sorted eigenpairs with fixed signs |
| [spectrum_end.py](spectrum_end.py) | `SpectrumEnd`, smallest or largest |
| [eigen_solver.py](eigen_solver.py) | `EigenSolver`, the solver interface |
| [eigen_solvers/](eigen_solvers/README.md) | Dense, ARPACK and LOBPCG solvers |
| [eigen_solver_method.py](eigen_solver_method.py) | `EigenSolverMethod`, the solver choice |
| [eigen_solver_parameters.py](eigen_solver_parameters.py) | `EigenSolverParameters`, the choice and each solver's settings |
| [transform.py](transform.py) | `SpectralTransform`, plain Lanczos or shift-invert for ARPACK |
| [factorization_fill.py](factorization_fill.py) | Estimated fill of a sparse factorization, which decides `SpectralTransform.AUTO` |
| [count_validation.py](count_validation.py) | Checks an eigenpair count against a solver's limit |
| [cluster_assigner.py](cluster_assigner.py) | `ClusterAssigner`, the assignment interface |
| [cluster_assigners/](cluster_assigners/README.md) | k-means and discretization assigners |
| [cluster_assignment.py](cluster_assignment.py) | `ClusterAssignment`, the assignment choice |
