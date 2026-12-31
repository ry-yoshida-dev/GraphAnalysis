# GraphAnalysis

## Overview

GraphAnalysis (`graph_analysis`) analyzes graphs held as sparse matrices. There is no graph class: the matrix is the graph. An `AdjacencyMatrix` has a one at every edge, and a `WeightMatrix` is an adjacency matrix whose entries are edge weights, so every algorithm accepts either. What kind of graph it is follows from the matrix: a symmetric matrix is an undirected graph (`is_symmetric`). An explicitly stored zero is an edge of weight zero. All matrices are canonical read-only SciPy CSR arrays:

| Matrix | Built by |
|---|---|
| `AdjacencyMatrix` | `AdjacencyMatrix.from_edges(node_count, sources, targets, direction)`, `matrix.to_adjacency()` |
| `WeightMatrix` | `WeightMatrix.from_edges(node_count, sources, targets, weights, direction, merge_rule)`, `WeightMatrix.from_dense(array)` |
| `DegreeMatrix` | `DegreeMatrix.from_adjacency(matrix, direction, is_weighted)` |
| `LaplacianMatrix` | `LaplacianMatrix.from_adjacency(matrix, normalization)`: unnormalized, symmetric or random walk |
| `IncidenceMatrix` | `IncidenceMatrix.from_adjacency(matrix, is_oriented)` |
| `TransitionMatrix` | `TransitionMatrix.from_adjacency(matrix)` |
| `BiadjacencyMatrix` | `BiadjacencyMatrix.from_edges(left_count, right_count, lefts, rights, weights)`, for a bipartite graph |

Nodes are the integers `0` to `N - 1`. An `AdjacencyMatrix` or `WeightMatrix` can also carry a name for each node, its `NodeLabels`, which number named edges and translate results back to the names.

Each algorithm is a frozen dataclass configured by its fields, which check their values on construction. Where one algorithm has several implementations under the same settings, such as the shortest path methods, an Enum field chooses between them. Families of interchangeable algorithms with different settings, such as community detectors, eigen solvers, centralities and graph models, register each implementation under a method, and a `MethodConfig` subclass such as `CommunityDetectionConfig` builds the one a config section names with its parameters:

| Package | Contents |
|---|---|
| [matrix/](src/graph_analysis/matrix/README.md) | The `*Matrix` classes, how edges enter them, and node labels |
| [algorithms/](src/graph_analysis/algorithms/README.md) | Shortest, K shortest and longest paths, traveling salesman tours, Eulerian trails and route inspection, traversal, topological order, components, bridges and articulation points, spanning forests, arborescences and Steiner trees, maximum flow, minimum cost flow and minimum cuts, labeling by alpha-expansion with Potts or custom pairwise costs, bipartite and general matching, coloring, cliques and independent sets, community detection (Leiden, Louvain), spectra and spectral clustering |
| [metrics/](src/graph_analysis/metrics/README.md) | Degree, PageRank, eigenvector, Katz, closeness and betweenness centrality; triangles, clustering coefficients and core numbers; modularity |
| [generators/](src/graph_analysis/generators/README.md) | k-nearest-neighbor and radius graphs of point clouds; Erdos-Renyi, stochastic block and Barabasi-Albert models |
| [layout/](src/graph_analysis/layout/README.md) | Node coordinates for drawing: stress, force-directed, spectral, circular, layered and bipartite |
| [visualization/](src/graph_analysis/visualization/README.md) | Drawings of graphs with values, groups, paths and cuts, on Matplotlib |
| [conversion/](src/graph_analysis/conversion/README.md) | Conversion to and from NetworkX and python-igraph |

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

Own dependencies come from the ry-yoshida-dev package index:

```bash
uv pip install . --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/
```

Betweenness, community detection, force-directed and layered layouts, and the converters need python-igraph or NetworkX, and drawing needs MatplotlibUtilities, all available as extras:

```bash
uv pip install '.[igraph]' --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/
uv pip install '.[networkx]' --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/
uv pip install '.[visualization]' --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/
```

## Usage

Build a graph from arrays and run algorithms on it:

```python
import numpy as np

from graph_analysis import EdgeDirection, LaplacianMatrix, LaplacianNormalization, WeightMatrix
from graph_analysis.algorithms import MaximumFlowSolver, ShortestPathFinder, SpectralAnalyzer
from graph_analysis.metrics import BetweennessCentrality, PageRankCentrality

sources = np.array([0, 0, 1, 2, 2, 3])
targets = np.array([1, 2, 3, 1, 3, 4])
weights = np.array([4.0, 1.0, 1.0, 2.0, 5.0, 3.0])
graph = WeightMatrix.from_edges(5, sources, targets, weights, EdgeDirection.DIRECTED)

print(graph)  # WeightMatrix(shape=(5, 5), stored_count=6)
laplacian = LaplacianMatrix.from_adjacency(graph, LaplacianNormalization.UNNORMALIZED)

paths = ShortestPathFinder().find(graph, [0])
print(paths.distances[0], paths.path(0, 4))  # [0. 3. 1. 4. 7.] [0 2 1 3 4]
print(PageRankCentrality().compute(graph))

flow = MaximumFlowSolver().solve(graph.to_adjacency(), 0, 4)
print(flow.value, flow.source_side_nodes)  # 1 [0 1 2 3]

undirected = graph.symmetrized()
print(SpectralAnalyzer().algebraic_connectivity(undirected))
print(BetweennessCentrality().compute(undirected))  # needs the igraph extra
```

Name the nodes, generate graphs, and find communities:

```python
import numpy as np

from graph_analysis import EdgeDirection, NodeLabels, WeightMatrix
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
labels = NodeLabels.from_edges(origins, destinations)
starts, ends = labels.indices(origins), labels.indices(destinations)
graph = WeightMatrix.from_edges(
    len(labels), starts, ends, kilometers, EdgeDirection.UNDIRECTED, labels=labels
)
start, goal = labels.index("CTS"), labels.index("ITM")
route = ShortestPathFinder().find(graph, [start]).path(start, goal)
print(labels.labels_of(route))  # ['CTS', 'HND', 'ITM']

# PageRank reads a heavier edge as a stronger tie, so weigh routes by closeness.
ties = WeightMatrix.from_edges(
    len(labels), starts, ends, 1.0 / kilometers, EdgeDirection.UNDIRECTED, labels=labels
)
print(labels.to_dict(PageRankCentrality().compute(ties)))  # {'HND': 0.300..., ...}
print(ties.restricted(labels.indices(["HND", "ITM", "FUK"])).labels.labels)
# ('HND', 'ITM', 'FUK')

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

Plan a round trip, exactly or on a road map where places may be passed twice:

```python
import numpy as np

from graph_analysis import WeightMatrix
from graph_analysis.algorithms import (
    IntegerProgramTourOptimizer,
    TourOptimizerConfig,
    TravelingSalesmanSolver,
)

places = np.random.default_rng(0).uniform(0.0, 10.0, (50, 2))
distances = np.linalg.norm(places[:, None] - places[None], axis=2)
complete = WeightMatrix.from_dense(distances, non_edge_value=0.0)
tour = TravelingSalesmanSolver().solve(complete)  # local search, no proof
exact = TourOptimizerConfig.from_implementation(IntegerProgramTourOptimizer())
shortest = TravelingSalesmanSolver(exact).solve(complete)
print(tour.length, shortest.length, shortest.is_optimal)  # 57.90... 57.90... True

# Continues the flight example above: from Tokyo to three cities, ending anywhere.
trip = TravelingSalesmanSolver(is_closed=False, is_revisit_allowed=True)
visits = trip.solve(graph, labels.indices(["HND", "ITM", "CTS", "FUK"]), start=labels.index("HND"))
print(labels.labels_of(visits.route), visits.length)
# ['HND', 'ITM', 'FUK', 'CTS'] 2380.0
```

Draw a graph and what was found in it:

```python
from graph_analysis.metrics import PageRankCentrality
from graph_analysis.visualization import GraphVisualizer, Highlight

# Continues the examples above.
visualizer = GraphVisualizer()
maker = visualizer.draw(graph, highlight=Highlight.from_path(route))
maker.finalize(save_path="route.png")

sizes = PageRankCentrality().compute(planted)
visualizer.draw(planted, node_colors=communities, node_sizes=sizes).finalize()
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
