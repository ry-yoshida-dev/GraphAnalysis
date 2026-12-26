# solving

## Overview

Eigen solvers for symmetric graph matrices. `EigenSolverConfig` builds the solver a config section names.

## Components

| Component | Description |
|---|---|
| [eigen_solver.py](eigen_solver.py) | `EigenSolver`, the solver interface, whose implementations register by method |
| [eigen_solvers/](eigen_solvers/README.md) | Automatic, dense, ARPACK and LOBPCG solvers |
| [method.py](method.py) | `EigenSolverMethod`, the solver choice |
| [config.py](config.py) | `EigenSolverConfig`, the method and its parameters |
| [count_validation.py](count_validation.py) | Checks an eigenpair count against a solver's limit |
