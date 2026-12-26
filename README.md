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

Each algorithm is a frozen dataclass configured by its fields. Where several methods exist, an Enum chooses between them:

| Package | Contents |
|---|---|
| [graphs/](src/graph_analysis/graphs/README.md) | `Graph`, `BipartiteGraph`, and how repeated edges merge |
| [matrices/](src/graph_analysis/matrices/README.md) | The `*Matrix` classes |
| [algorithms/](src/graph_analysis/algorithms/README.md) | Shortest and K shortest paths, traversal, topological order, components, spanning forests, maximum flow and minimum cut, bipartite matching, spectra and spectral clustering |
| [metrics/](src/graph_analysis/metrics/README.md) | Degree, PageRank, eigenvector, Katz, closeness and betweenness centrality |
| [interoperability/](src/graph_analysis/interoperability/README.md) | Conversion to and from NetworkX and python-igraph |

The algorithms run on `scipy.sparse.csgraph` and `scipy.sparse.linalg`. Betweenness centrality, which SciPy lacks, comes from python-igraph or NetworkX. On a random graph with 20,000 nodes and 100,000 edges, the SciPy-backed algorithms run several times faster than NetworkX:

| Task | GraphAnalysis (s) | NetworkX (s) |
|---|---|---|
| Dijkstra from one source | 0.004 | 0.078 |
| Connected components | 0.001 | 0.011 |
| Minimum spanning forest | 0.020 | 0.146 |
| PageRank | 0.013 | 0.059 |

## Installation

```bash
pip install .
```

Betweenness centrality and the converters need python-igraph or NetworkX, available as extras:

```bash
pip install '.[igraph]'
pip install '.[networkx]'
```

## Usage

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
