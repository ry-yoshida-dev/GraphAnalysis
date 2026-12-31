# matrix

## Overview

Graphs as matrices. Each is a `Matrix`: a canonical, read-only CSR array of float64 values, reached through `.sparse`, where a stored entry counts even when it is zero. Each subclass names which matrix it is and carries what is known about it, such as a Laplacian's normalization or a transition matrix's dangling nodes.

## Components

| Component | Description |
|---|---|
| [matrix.py](matrix.py) | `Matrix`, the shared storage, entry lookup and dense conversion |
| [matrices/](matrices/README.md) | The concrete matrices |
| [edges/](edges/README.md) | Edges as arrays: their direction, listing and merging |
| [node_labels.py](node_labels.py) | `NodeLabels`, names of the nodes, which a graph can carry |
| [node_indices.py](node_indices.py) | Checks that node indices are integers in range |
| [degree_direction.py](degree_direction.py) | `DegreeDirection`, which edges count toward a degree |
| [laplacian_normalization.py](laplacian_normalization.py) | `LaplacianNormalization`, unnormalized, symmetric or random walk |
| [type_alias.py](type_alias.py) | `SparseMatrix` and `SparseInput` |
| [coordinates.py](coordinates.py) | Builds canonical CSR arrays from coordinates or other sparse matrices, keeping repeated coordinates side by side for merging |
| [stored_entries.py](stored_entries.py) | Looks up stored entries by binary search |
