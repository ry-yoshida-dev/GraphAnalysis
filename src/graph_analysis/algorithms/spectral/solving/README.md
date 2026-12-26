# solving

## Overview

Eigen solvers for symmetric graph matrices, chosen by `EigenSolverMethod`.

## Components

| Component | Description |
|---|---|
| [eigen_solver.py](eigen_solver.py) | `EigenSolver`, the solver interface |
| [eigen_solvers/](eigen_solvers/README.md) | Dense, ARPACK and LOBPCG solvers |
| [method.py](method.py) | `EigenSolverMethod`, the solver choice |
| [parameters.py](parameters.py) | `EigenSolverParameters`, the choice and each solver's settings |
| [count_validation.py](count_validation.py) | Checks an eigenpair count against a solver's limit |
