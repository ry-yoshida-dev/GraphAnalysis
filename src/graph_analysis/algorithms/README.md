# algorithms

## Overview

Algorithms that find structure in a graph. Each is a frozen dataclass configured by its fields. An Enum field chooses between implementations that share settings; families with different settings, such as community detectors and eigen solvers, are chosen by method through a `MethodConfig`.

## Components

| Component | Description |
|---|---|
| [path/](path/README.md) | Shortest paths, nearest sources and the K shortest paths |
| [traversal/](traversal/README.md) | Breadth-first and depth-first traversal, topological order |
| [connectivity/](connectivity/README.md) | Weakly and strongly connected components, bridges and articulation points |
| [community/](community/README.md) | Community detection by Leiden or Louvain |
| [spanning_tree/](spanning_tree/README.md) | Minimum and maximum spanning forests |
| [flow/](flow/README.md) | Maximum flow and minimum cut, also with real terminal capacities |
| [labeling/](labeling/README.md) | Labelings by alpha-expansion with Potts or custom pairwise costs |
| [matching/](matching/README.md) | Bipartite matchings by cardinality or weight |
| [spectral/](spectral/README.md) | Laplacian and adjacency spectra, embeddings and spectral clustering |
| [node_partition.py](node_partition.py) | `NodePartition`, nodes grouped into communities or components |
