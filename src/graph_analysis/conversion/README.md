# conversion

## Overview

Converts matrices to and from the graph objects of other libraries. Both libraries are optional dependencies, imported only when a conversion runs. Edge weights travel in a configurable edge attribute.

## Components

| Component | Description |
|---|---|
| [igraph/](igraph/README.md) | `IgraphConverter`, to and from python-igraph, and `seeded_igraph`, which seeds igraph calls |
| [networkx.py](networkx.py) | `NetworkxConverter`, to and from NetworkX, with the labels of the matrix as nodes |
