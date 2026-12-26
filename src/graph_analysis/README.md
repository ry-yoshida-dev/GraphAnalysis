# graph_analysis

## Overview

The package root. Graphs and matrices are importable from here; algorithms and metrics from their sub-packages.

## Components

| Component | Description |
|---|---|
| [graphs/](graphs/README.md) | `Graph` and `BipartiteGraph`, each defined by one weight matrix |
| [matrices/](matrices/README.md) | The `*Matrix` classes: weight, adjacency, degree, Laplacian, incidence, transition and biadjacency |
| [algorithms/](algorithms/README.md) | Algorithms that find structure: paths, traversals, components, bridges, trees, flows, matchings, communities, spectra |
| [metrics/](metrics/README.md) | Scores computed over a graph: centrality, local structure, modularity |
| [generators/](generators/README.md) | Neighbor graphs of point clouds and random graph models |
| [interoperability/](interoperability/README.md) | Conversion to and from python-igraph and NetworkX |
| [node_selection.py](node_selection.py) | Validates node indices |
