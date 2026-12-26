# neighbor_graphs

## Overview

Graphs that link nearby points of a point cloud, one node per point, found with a k-d tree. `NeighborGraphConfig` builds the builder a config section names.

## Components

| Component | Description |
|---|---|
| [builder.py](builder.py) | `NeighborGraphBuilder`, the builder interface, whose implementations register by method |
| [builders/](builders/README.md) | k-nearest-neighbor and radius graphs |
| [method.py](method.py) | `NeighborGraphMethod`, the linking rule |
| [config.py](config.py) | `NeighborGraphConfig`, the rule and its parameters |
| [edge_weights/](edge_weights/README.md) | `EdgeWeighter` and `EdgeWeighting`, edge weights from distances |
| [minkowski_distance.py](minkowski_distance.py) | `MinkowskiDistance`, the distance between points |
| [point_array.py](point_array.py) | Validation of a point cloud |
