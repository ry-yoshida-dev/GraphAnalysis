# neighbor_graphs

## Overview

Graphs that link nearby points of a point cloud, one node per point, found with a k-d tree.

## Components

| Component | Description |
|---|---|
| [neighbor_graph_builder.py](neighbor_graph_builder.py) | `NeighborGraphBuilder`, the builder interface |
| [neighbor_graph_builders/](neighbor_graph_builders/README.md) | k-nearest-neighbor and radius graphs |
| [neighbor_relation.py](neighbor_relation.py) | `NeighborRelation`: directed, union or mutual k-nearest neighbors |
| [edge_weighter.py](edge_weighter.py) | `EdgeWeighter`, the weighting and its Gaussian bandwidth |
| [edge_weighting.py](edge_weighting.py) | `EdgeWeighting`: distance, unit or Gaussian similarity |
| [minkowski_distance.py](minkowski_distance.py) | `MinkowskiDistance`, the distance between points |
| [point_array.py](point_array.py) | Validation of a point cloud |
