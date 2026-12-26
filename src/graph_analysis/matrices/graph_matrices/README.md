# graph_matrices

## Overview

Implementations of `GraphMatrix`. `WeightMatrix` defines a graph; the others are built from it with `from_weight_matrix`, or from edges.

## Components

| Component | Description |
|---|---|
| [weight.py](weight.py) | `WeightMatrix`, edge weights |
| [adjacency.py](adjacency.py) | `AdjacencyMatrix`, one at every edge |
| [degree.py](degree.py) | `DegreeMatrix`, node degrees on the diagonal |
| [laplacian.py](laplacian.py) | `LaplacianMatrix`, `D - W` in three normalizations |
| [incidence.py](incidence.py) | `IncidenceMatrix`, node-edge incidence, oriented or not |
| [transition.py](transition.py) | `TransitionMatrix`, random walk probabilities and dangling nodes |
| [biadjacency.py](biadjacency.py) | `BiadjacencyMatrix`, edge weights of a bipartite graph |
