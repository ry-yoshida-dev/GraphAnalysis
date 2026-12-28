# graph_analysis

## Overview

The package root. Matrices and node labels are importable from here; algorithms, metrics and generators from their sub-packages. Families of interchangeable algorithms are chosen by method and configured by parameters through `MethodConfig`.

## Components

| Component | Description |
|---|---|
| [matrix/](matrix/README.md) | The `*Matrix` classes: adjacency, weight, degree, Laplacian, incidence, transition and biadjacency |
| [labels/](labels/README.md) | Names for the nodes |
| [algorithms/](algorithms/README.md) | Algorithms that find structure: paths, traversals, connectivity, trees, flows, labelings, matchings, communities, spectra |
| [metrics/](metrics/README.md) | Scores computed over a graph: centrality, local structure, modularity |
| [generators/](generators/README.md) | Neighbor graphs of point clouds and random graph models |
| [conversion/](conversion/README.md) | Conversion to and from python-igraph and NetworkX |
| [layout/](layout/README.md) | Node coordinates for drawing |
| [visualization/](visualization/README.md) | Drawing graphs and results; needs the `visualization` extra |
| [igraph_api/](igraph_api/README.md) | The import, seeding and types of python-igraph, for the code that calls it |
| [config/](config/README.md) | YAML presets with every parameter at its default, mirroring the code |
| [method_config.py](method_config.py) | `MethodConfig`, an algorithm chosen by method with its parameters, as written in a config section |
| [method_registry.py](method_registry.py) | `MethodRegistry`, the implementations of one family of algorithms by method |
| [node_selection.py](node_selection.py) | Validates node indices |
