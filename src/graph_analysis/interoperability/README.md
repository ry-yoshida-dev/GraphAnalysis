# interoperability

## Overview

Conversion between `Graph` and the graph objects of other libraries. Both libraries are optional dependencies, imported only when a conversion runs. Edge weights travel in a configurable edge attribute.

## Components

| Component | Description |
|---|---|
| [igraph_converter.py](igraph_converter.py) | `IgraphConverter`, to and from python-igraph |
| [networkx_converter.py](networkx_converter.py) | `NetworkxConverter`, to and from NetworkX |
| [optional_dependency.py](optional_dependency.py) | `require_module`, the check that an optional dependency is installed |
| [igraph_graph.py](igraph_graph.py) | `IgraphGraph`, the typed view of `igraph.Graph` |
| [igraph_edge_sequence.py](igraph_edge_sequence.py) | `IgraphEdgeSequence`, the typed view of `igraph.EdgeSeq` |
| [igraph_graph_factory.py](igraph_graph_factory.py) | `IgraphGraphFactory`, the typed view of the `igraph.Graph` constructor |
| [igraph_module.py](igraph_module.py) | `IgraphModule`, the typed view of the `igraph` module |
