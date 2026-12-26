# neighbor_graphs

## Overview

Graphs that link nearby points of a point cloud, one node per point, found with a k-d tree.

## Components

| Component | Description |
|---|---|
| [builder.py](builder.py) | `NeighborGraphBuilder`, the builder interface |
| [builders/](builders/README.md) | k-nearest-neighbor and radius graphs |
| [edge_weights/](edge_weights/README.md) | `EdgeWeighter` and `EdgeWeighting`, edge weights from distances |
| [minkowski_distance.py](minkowski_distance.py) | `MinkowskiDistance`, the distance between points |
| [point_array.py](point_array.py) | Validation of a point cloud |
