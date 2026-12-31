# algorithms

## Overview

Algorithms that find structure in a graph. Each is a frozen dataclass configured by its fields. An Enum field chooses between implementations that share settings; families with different settings, such as community detectors and eigen solvers, are chosen by method through a `MethodConfig`.

## Components

| Component | Description |
|---|---|
| [path/](path/README.md) | Shortest paths, nearest sources, the K shortest paths and longest paths |
| [traversal/](traversal/README.md) | Breadth-first and depth-first traversal, topological order |
| [connectivity/](connectivity/README.md) | Weakly and strongly connected components, bridges and articulation points |
| [community/](community/README.md) | Community detection by Leiden or Louvain |
| [routing/](routing/README.md) | Traveling salesman tours, Eulerian trails and route inspection |
| [spanning_tree/](spanning_tree/README.md) | Minimum and maximum spanning forests and arborescences |
| [steiner_tree/](steiner_tree/README.md) | Light trees that connect chosen nodes |
| [flow/](flow/README.md) | Maximum flow and minimum cut, also with real terminal capacities; minimum cost flow; global minimum cut |
| [labeling/](labeling/README.md) | Labelings by alpha-expansion with Potts or custom pairwise costs |
| [matching/](matching/README.md) | Bipartite and general matchings by cardinality or weight |
| [coloring/](coloring/README.md) | Node colorings with few colors |
| [clique/](clique/README.md) | Maximum cliques |
| [independent_set/](independent_set/README.md) | Heaviest independent sets |
| [spectral/](spectral/README.md) | Laplacian and adjacency spectra, embeddings and spectral clustering |
| [node_partition.py](node_partition.py) | `NodePartition`, nodes grouped into communities or components |
| [mathematical_program/](mathematical_program/README.md) | Linear and binary programs that several algorithms reduce to |
