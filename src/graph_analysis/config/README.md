# config

## Overview

YAML presets holding every parameter at its default, one per usage mode, in folders that mirror the code in [algorithms/](../algorithms/README.md), [metrics/](../metrics/README.md), [generators/](../generators/README.md), [conversion/](../conversion/README.md), [layout/](../layout/README.md) and [visualization/](../visualization/README.md). A preset of a family of interchangeable algorithms names the method and its parameters and is built by that family's `MethodConfig` subclass, such as `CentralityConfig`; any other preset holds the fields of one settings dataclass. Fields without a default, such as a graph model's node count, hold example values. Copy a preset into an application config to change it.

## Components

| Component | Presets | Built by |
|---|---|---|
| [algorithms/community/](./algorithms/community) | `leiden`, `louvain` | `CommunityDetectionConfig` |
| [algorithms/connectivity/](./algorithms/connectivity) | `biconnectivity`, `components` | `BiconnectivityFinder`, `ComponentFinder` |
| [algorithms/flow/](./algorithms/flow) | `global_cut`, `maximum_flow`, `terminal_cut` | `GlobalCutSolver`, `MaximumFlowSolver`, `TerminalCutSolver` |
| [algorithms/coloring/](./algorithms/coloring) | `node_coloring` | `NodeColorer` |
| [algorithms/independent_set/](./algorithms/independent_set) | `independent_set` | `IndependentSetSolver` |
| [algorithms/labeling/](./algorithms/labeling) | `alpha_expansion` | `AlphaExpansion` |
| [algorithms/matching/](./algorithms/matching) | `bipartite_matching`, `general_matching` | `BipartiteMatcher`, `GeneralMatcher` |
| [algorithms/path/](./algorithms/path) | `k_shortest`, `longest`, `nearest_source`, `shortest` | `KShortestPathFinder`, `LongestPathFinder`, `NearestSourceFinder`, `ShortestPathFinder` |
| [algorithms/routing/](./algorithms/routing) | `route_inspection`, `traveling_salesman`, `traveling_salesman_exact` | `RouteInspectionSolver`, `TravelingSalesmanSolver` |
| [algorithms/routing/tour_optimization/](./algorithms/routing/tour_optimization) | `integer_program`, `local_search` | `TourOptimizerConfig` |
| [algorithms/spanning_tree/](./algorithms/spanning_tree) | `arborescence`, `spanning_forest` | `ArborescenceFinder`, `SpanningForestFinder` |
| [algorithms/steiner_tree/](./algorithms/steiner_tree) | `steiner_tree` | `SteinerTreeSolver` |
| [algorithms/spectral/](./algorithms/spectral) | `analyzer`, `clustering` | `SpectralAnalyzer`, `SpectralClustering` |
| [algorithms/spectral/assignment/](./algorithms/spectral/assignment) | `discretization`, `kmeans` | `ClusterAssignmentConfig` |
| [algorithms/spectral/solving/](./algorithms/spectral/solving) | `arpack`, `automatic`, `dense`, `lobpcg` | `EigenSolverConfig` |
| [algorithms/traversal/](./algorithms/traversal) | `topological_sorter`, `traverser` | `GraphTraverser`, `TopologicalSorter` |
| [generators/neighbor_graphs/](./generators/neighbor_graphs) | `k_nearest`, `radius` | `NeighborGraphConfig` |
| [generators/random_graphs/](./generators/random_graphs) | `barabasi_albert`, `erdos_renyi`, `stochastic_block` | `GraphModelConfig` |
| [conversion/](./conversion) | `igraph`, `networkx` | `IgraphConverter`, `NetworkxConverter` |
| [layout/](./layout) | `bipartite`, `circular`, `force_directed`, `layered`, `spectral`, `stress` | `LayoutConfig` |
| [metrics/centrality/](./metrics/centrality) | `betweenness`, `betweenness_networkx`, `closeness`, `degree`, `eigenvector`, `katz`, `page_rank` | `CentralityConfig` |
| [metrics/community/](./metrics/community) | `modularity` | `Modularity` |
| [metrics/structure/](./metrics/structure) | `clustering_coefficient`, `core_number`, `triangle_count` | `ClusteringCoefficient`, `CoreNumber`, `TriangleCount` |
| [visualization/](./visualization) | `visualizer` | `GraphVisualizer`, with the `visualization` extra |

## Examples

```yaml
ranking:
  method: page_rank
  parameters:
    damping: 0.9
```

```python
from dictconfig_handler import DictConfigHandler

from graph_analysis.metrics import CentralityConfig

centrality = DictConfigHandler(cfg).build_dataclass(CentralityConfig, "ranking").build()
scores = centrality.compute(graph)
```
