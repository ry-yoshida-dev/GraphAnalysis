# betweenness

## Overview

Shortest path betweenness, run by python-igraph or NetworkX as `BetweennessSolverConfig` chooses.

## Components

| Component | Description |
|---|---|
| [centrality.py](centrality.py) | `BetweennessCentrality`, weighting, normalization and the solver |
| [solver.py](solver.py) | `BetweennessSolver`, the solver interface, whose implementations register by method |
| [solvers/](solvers/README.md) | igraph and NetworkX betweenness |
| [method.py](method.py) | `BetweennessSolverMethod`, the library choice |
| [config.py](config.py) | `BetweennessSolverConfig`, the library and its parameters |
