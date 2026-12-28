# igraph_api

## Overview

The part of python-igraph this package calls: its import, its random seed, and types for it, since python-igraph ships none.

## Components

| Component | Description |
|---|---|
| [module.py](module.py) | `import_igraph` and `IgraphModule`, the type of the `igraph` module |
| [seeding.py](seeding.py) | `seeded_igraph`, runs igraph calls with a seeded generator |
| [graph.py](graph.py) | `IgraphGraph`, the type of `igraph.Graph` |
| [graph_factory.py](graph_factory.py) | `IgraphGraphFactory`, the type of the `igraph.Graph` constructor |
| [edge_sequence.py](edge_sequence.py) | `IgraphEdgeSequence`, the type of `igraph.EdgeSeq` |
| [clustering.py](clustering.py) | `IgraphClustering`, the type of `igraph.VertexClustering` |
| [layout.py](layout.py) | `IgraphLayout`, the type of `igraph.Layout` |
