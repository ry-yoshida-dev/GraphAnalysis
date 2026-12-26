# graph_analysis

## Overview

The package root. Graphs and matrices are importable from here; algorithms, metrics and generators from their sub-packages. Families of interchangeable algorithms are chosen by method and configured by parameters through `MethodConfig`.

## Components

| Component | Description |
|---|---|
| [graphs/](graphs/README.md) | `Graph`, `BipartiteGraph` and `LabeledGraph`, with their edges and nodes |
| [matrices/](matrices/README.md) | The `*Matrix` classes: weight, adjacency, degree, Laplacian, incidence, transition and biadjacency |
| [algorithms/](algorithms/README.md) | Algorithms that find structure: paths, traversals, connectivity, trees, flows, labelings, matchings, communities, spectra |
| [metrics/](metrics/README.md) | Scores computed over a graph: centrality, local structure, modularity |
| [generators/](generators/README.md) | Neighbor graphs of point clouds and random graph models |
| [interoperability/](interoperability/README.md) | Conversion to and from python-igraph and NetworkX |
| [config/](config/README.md) | YAML presets with every parameter at its default, mirroring the code |
| [method_config.py](method_config.py) | `MethodConfig`, an algorithm chosen by method with its parameters, as written in a config section |
| [method_registry.py](method_registry.py) | `MethodRegistry`, the implementations of one family of algorithms by method |
| [node_selection.py](node_selection.py) | Validates node indices |
