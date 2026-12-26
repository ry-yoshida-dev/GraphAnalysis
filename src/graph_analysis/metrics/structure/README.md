# structure

## Overview

Local structure of undirected graphs, from sparse matrix operations. Weights and self-loops are ignored.

## Components

| Component | Description |
|---|---|
| [triangle_count.py](triangle_count.py) | `TriangleCount`, triangles at each node and in the graph |
| [clustering_coefficient.py](clustering_coefficient.py) | `ClusteringCoefficient`: local, average and global (transitivity) |
| [core_number.py](core_number.py) | `CoreNumber`, k-core decomposition |
