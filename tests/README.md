# tests

## Overview

Unit tests. Results are checked against NetworkX, SciPy and closed-form values.

## Components

| Component | Description |
|---|---|
| [conftest.py](conftest.py) | Random graph builder and the direction fixture |
| [networkx_reference.py](networkx_reference.py) | `NetworkxReference`, NetworkX results used as references; basedpyright relaxes its unknown-type checks, since the NetworkX stubs are incomplete |
| [test_matrix.py](test_matrix.py) | The `*Matrix` classes: construction, merging and derivation |
| [test_path.py](test_path.py) | Shortest, nearest-source and K shortest paths |
| [test_traversal.py](test_traversal.py) | Traversal, topological order, components, bridges and articulation points |
| [test_spanning_tree.py](test_spanning_tree.py) | Spanning forests |
| [test_spectral.py](test_spectral.py) | Eigen solvers, spectral analysis and clustering |
| [test_centrality.py](test_centrality.py) | Centrality metrics |
| [test_flow_matching.py](test_flow_matching.py) | Maximum flow and bipartite matching |
| [test_labeling.py](test_labeling.py) | Terminal cuts and alpha-expansion against brute force |
| [test_conversion.py](test_conversion.py) | igraph and NetworkX conversion |
| [test_community.py](test_community.py) | Community detection, modularity and node partitions |
| [test_structure.py](test_structure.py) | Triangles, clustering coefficients and core numbers |
| [test_generators.py](test_generators.py) | Neighbor graphs, random graph models and pair sampling |
| [test_labels.py](test_labels.py) | Node labels, matrices that carry them and their NetworkX conversion |
| [test_parameter_validation.py](test_parameter_validation.py) | Settings reject values of the wrong type, NaN and out-of-range seeds |
| [test_method_config.py](test_method_config.py) | Every method of every family builds through its `MethodConfig`, from code and from config sections |
| [presets.py](presets.py) | `PRESETS`, every YAML preset and the settings it must build |
| [test_config_presets.py](test_config_presets.py) | Every preset is listed, writes every parameter and builds its settings |
| [test_layout.py](test_layout.py) | Layouts and the packing of components |
| [test_visualization.py](test_visualization.py) | What the visualizer draws, highlights and refuses |
