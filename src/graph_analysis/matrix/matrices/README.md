# matrices

## Overview

Implementations of `Matrix`. An `AdjacencyMatrix` is a graph and a `WeightMatrix` a graph with weights; degree, Laplacian, incidence and transition matrices are built from either with `from_adjacency`.

## Components

| Component | Description |
|---|---|
| [adjacency.py](adjacency.py) | `AdjacencyMatrix`, one at every edge |
| [weight.py](weight.py) | `WeightMatrix`, an adjacency matrix with edge weights |
| [degree.py](degree.py) | `DegreeMatrix`, node degrees on the diagonal |
| [laplacian.py](laplacian.py) | `LaplacianMatrix`, `D - W` in three normalizations |
| [incidence.py](incidence.py) | `IncidenceMatrix`, node-edge incidence, oriented or not |
| [transition.py](transition.py) | `TransitionMatrix`, random walk probabilities and dangling nodes |
| [biadjacency.py](biadjacency.py) | `BiadjacencyMatrix`, edge weights of a bipartite graph |
