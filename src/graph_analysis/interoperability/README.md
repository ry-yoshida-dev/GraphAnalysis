# interoperability

## Overview

Conversion between `Graph` and the graph objects of other libraries. Both libraries are optional dependencies, imported only when a conversion or an algorithm delegating to them runs. Edge weights travel in a configurable edge attribute; `LabeledGraph` converts to and from NetworkX with its labels as nodes.

## Components

| Component | Description |
|---|---|
| [igraph/](igraph/README.md) | `IgraphConverter` and the typed views of python-igraph |
| [networkx/](networkx/README.md) | `NetworkxConverter`, to and from NetworkX |
| [optional_dependency.py](optional_dependency.py) | `require_module`, the check that an optional dependency is installed |
