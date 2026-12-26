# tests

## Overview

Unit tests. Results are checked against NetworkX, SciPy and closed-form values.

## Components

| Component | Description |
|---|---|
| [conftest.py](conftest.py) | Random graph builder and the direction fixture |
| [networkx_reference.py](networkx_reference.py) | `NetworkxReference`, NetworkX results used as references; basedpyright relaxes its unknown-type checks, since the NetworkX stubs are incomplete |
| [test_graph.py](test_graph.py) | `Graph` construction, conversion and the matrices it hands out |
| [test_matrix.py](test_matrix.py) | The `*Matrix` classes |
| [test_path.py](test_path.py) | Shortest, nearest-source and K shortest paths |
| [test_traversal.py](test_traversal.py) | Traversal, topological order and components |
| [test_spanning_tree.py](test_spanning_tree.py) | Spanning forests |
| [test_spectral.py](test_spectral.py) | Eigen solvers, spectral analysis and clustering |
| [test_centrality.py](test_centrality.py) | Centrality metrics |
| [test_flow_matching.py](test_flow_matching.py) | Maximum flow and bipartite matching |
| [test_interoperability.py](test_interoperability.py) | igraph and NetworkX conversion |
