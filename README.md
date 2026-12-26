# GraphAnalysis

## Overview

GraphAnalysis (`graph_analysis`) analyzes graphs held as sparse matrices. A `Graph` holds one `WeightMatrix`, a canonical read-only SciPy CSR array, and is either directed or undirected (`EdgeDirection`). An explicitly stored zero is an edge of weight zero. Every other matrix of the graph is derived from the weight matrix as its own class:

| Matrix | Built by |
|---|---|
| `WeightMatrix` | `Graph.weight_matrix` |
| `AdjacencyMatrix` | `Graph.adjacency_matrix` |
| `DegreeMatrix` | `Graph.degree_matrix(direction, is_weighted)` |
| `LaplacianMatrix` | `Graph.laplacian_matrix(normalization)`: unnormalized, symmetric or random walk |
| `IncidenceMatrix` | `Graph.incidence_matrix(is_oriented)` |
| `TransitionMatrix` | `Graph.transition_matrix()` |
| `BiadjacencyMatrix` | `BipartiteGraph.biadjacency_matrix` |

Nodes are the integers `0` to `N - 1`. `LabeledGraph` builds a graph from edges between named nodes, and its `NodeLabels` translate results back to the names.

Each algorithm is a frozen dataclass configured by its fields, which check their values on construction. Where one algorithm has several implementations under the same settings, such as the shortest path methods, an Enum field chooses between them. Families of interchangeable algorithms with different settings, such as community detectors, eigen solvers, centralities and graph models, register each implementation under a method, and a `MethodConfig` subclass such as `CommunityDetectionConfig` builds the one a config section names with its parameters:

| Package | Contents |
|---|---|
| [graphs/](src/graph_analysis/graphs/README.md) | `Graph`, `BipartiteGraph`, `LabeledGraph`, node partitions, and how repeated edges merge |
| [matrices/](src/graph_analysis/matrices/README.md) | The `*Matrix` classes |
| [algorithms/](src/graph_analysis/algorithms/README.md) | Shortest and K shortest paths, traversal, topological order, components, bridges and articulation points, spanning forests, maximum flow and minimum cut, labeling by alpha-expansion with Potts or custom pairwise costs, bipartite matching, community detection (Leiden, Louvain), spectra and spectral clustering |
| [metrics/](src/graph_analysis/metrics/README.md) | Degree, PageRank, eigenvector, Katz, closeness and betweenness centrality; triangles, clustering coefficients and core numbers; modularity |
| [generators/](src/graph_analysis/generators/README.md) | k-nearest-neighbor and radius graphs of point clouds; Erdos-Renyi, stochastic block and Barabasi-Albert models |
| [interoperability/](src/graph_analysis/interoperability/README.md) | Conversion to and from NetworkX and python-igraph |

The algorithms run on `scipy.sparse.csgraph` and `scipy.sparse.linalg`. Betweenness and community detection, which SciPy lacks, come from python-igraph or NetworkX. On a random undirected graph of 20,000 nodes and 100,000 drawn edges (99,973 after dropping self-loops and merging repeats), with default settings on both sides, GraphAnalysis runs faster than NetworkX on every task measured; [benchmarks/](benchmarks/README.md) reproduces the table:

| Task | GraphAnalysis (s) | NetworkX (s) |
|---|---|---|
| Dijkstra from one source | 0.003 | 0.070 |
| Connected components | 0.001 | 0.009 |
| Minimum spanning forest | 0.017 | 0.118 |
| PageRank | 0.013 | 0.048 |
| Triangles per node | 0.015 | 0.055 |
| Core numbers | 0.009 | 0.037 |
| Communities (Leiden; NetworkX: Louvain) | 0.075 | 1.842 |
| Algebraic connectivity | 0.092 | 3.265 |

## Installation

```bash
pip install .
```

Betweenness, community detection and the converters need python-igraph or NetworkX, available as extras:

```bash
pip install '.[igraph]'
pip install '.[networkx]'
```

## Usage

Build a graph from arrays and run algorithms on it:

```python
import numpy as np

from graph_analysis import EdgeDirection, Graph, LaplacianNormalization
from graph_analysis.algorithms import MaximumFlowSolver, ShortestPathFinder, SpectralAnalyzer
from graph_analysis.metrics import BetweennessCentrality, PageRankCentrality

sources = np.array([0, 0, 1, 2, 2, 3])
targets = np.array([1, 2, 3, 1, 3, 4])
weights = np.array([4.0, 1.0, 1.0, 2.0, 5.0, 3.0])
graph = Graph.from_edges(5, sources, targets, weights, EdgeDirection.DIRECTED)

print(graph.weight_matrix)  # WeightMatrix(shape=(5, 5), stored_count=6)
laplacian = graph.laplacian_matrix(LaplacianNormalization.UNNORMALIZED)

paths = ShortestPathFinder().find(graph, [0])
print(paths.distances[0], paths.path(0, 4))  # [0. 3. 1. 4. 7.] [0 2 1 3 4]
print(PageRankCentrality().compute(graph))

flow = MaximumFlowSolver().solve(graph.unweighted(), 0, 4)
print(flow.value, flow.source_side_nodes)  # 1 [0 1 2 3]

undirected = graph.to_undirected()
print(SpectralAnalyzer().algebraic_connectivity(undirected))
print(BetweennessCentrality().compute(undirected))  # needs the igraph extra
```

Name the nodes, generate graphs, and find communities:

```python
import numpy as np

from graph_analysis import EdgeDirection, LabeledGraph
from graph_analysis.algorithms import (
    LeidenCommunityDetector,
    ShortestPathFinder,
    SpectralClustering,
)
from graph_analysis.generators import (
    EdgeWeighter,
    EdgeWeighting,
    KNearestNeighborGraphBuilder,
    StochasticBlockGraphModel,
)
from graph_analysis.metrics import Modularity, PageRankCentrality

origins = ["HND", "HND", "ITM", "CTS", "FUK"]
destinations = ["ITM", "CTS", "FUK", "FUK", "HND"]
kilometers = np.array([500.0, 820.0, 480.0, 1400.0, 880.0])
flights = LabeledGraph.from_edges(origins, destinations, kilometers, EdgeDirection.UNDIRECTED)
graph, labels = flights.graph, flights.labels
start, goal = labels.index("CTS"), labels.index("ITM")
route = ShortestPathFinder().find(graph, [start]).path(start, goal)
print(labels.labels_of(route))  # ['CTS', 'HND', 'ITM']

# PageRank reads a heavier edge as a stronger tie, so weigh routes by closeness.
ties = LabeledGraph.from_edges(origins, destinations, 1.0 / kilometers, EdgeDirection.UNDIRECTED)
print(ties.labels.to_dict(PageRankCentrality().compute(ties.graph)))  # {'HND': 0.300..., ...}
print(ties.subgraph(["HND", "ITM", "FUK"]).labels.labels)  # ('HND', 'ITM', 'FUK')

model = StochasticBlockGraphModel.from_matrix((50, 50), ((0.3, 0.01), (0.01, 0.3)))
planted = model.generate()
communities = LeidenCommunityDetector().detect(planted)  # needs the igraph extra
print(communities.count, Modularity().compute(planted, communities))  # 2 0.46...

# Similarity weights, so that nearer points bind more strongly.
rng = np.random.default_rng(0)
points = np.concatenate([rng.normal(0.0, 1.0, (500, 3)), rng.normal(8.0, 1.0, (500, 3))])
builder = KNearestNeighborGraphBuilder(8, weighter=EdgeWeighter(EdgeWeighting.GAUSSIAN))
clusters = SpectralClustering(cluster_count=2).fit(builder.build(points))
print(np.bincount(clusters))  # [500 500]
```

Every settings dataclass builds from a Hydra or OmegaConf section through DataclassInitializer or DictConfigHandler. [src/graph_analysis/config/](src/graph_analysis/config/README.md) ships a YAML preset for each with every parameter at its default:

```python
from dataclass_initializer import DataclassInitializer
from omegaconf import OmegaConf

from graph_analysis.generators import GraphModelConfig
from graph_analysis.metrics import CentralityConfig

section = OmegaConf.create(
    """
    model: {method: erdos_renyi, parameters: {node_count: 200, edge_probability: 0.05}}
    ranking: {method: page_rank, parameters: {damping: 0.9}}
    """
)
graph = DataclassInitializer.build(GraphModelConfig, section.model).build().generate()
scores = DataclassInitializer.build(CentralityConfig, section.ranking).build().compute(graph)
print(scores.shape)  # (200,)
```
