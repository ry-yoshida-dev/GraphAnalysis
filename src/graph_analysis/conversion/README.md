# conversion

## Overview

Converts matrices to and from the graph objects of other libraries. Both libraries are optional dependencies, imported only when a conversion runs. Edge weights travel in a configurable edge attribute.

## Components

| Component | Description |
|---|---|
| [igraph.py](igraph.py) | `IgraphConverter`, to and from python-igraph |
| [networkx.py](networkx.py) | `NetworkxConverter`, to and from NetworkX; also `LabeledMatrix`, with its labels as nodes |
