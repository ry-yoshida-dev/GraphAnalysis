# igraph

## Overview

Conversion to and from python-igraph, and the typed views of python-igraph that the algorithms delegating to it use.

## Components

| Component | Description |
|---|---|
| [converter.py](converter.py) | `IgraphConverter`, to and from python-igraph |
| [module.py](module.py) | `IgraphModule`, the typed view of the `igraph` module, and its import |
| [graph.py](graph.py) | `IgraphGraph`, the typed view of `igraph.Graph` |
| [graph_factory.py](graph_factory.py) | `IgraphGraphFactory`, the typed view of the `igraph.Graph` constructor |
| [edge_sequence.py](edge_sequence.py) | `IgraphEdgeSequence`, the typed view of `igraph.EdgeSeq` |
| [clustering.py](clustering.py) | `IgraphClustering`, the typed view of `igraph.VertexClustering` |
