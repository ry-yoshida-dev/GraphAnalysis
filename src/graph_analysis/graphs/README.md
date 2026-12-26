# graphs

## Overview

Graph objects. A `Graph` is a `WeightMatrix` plus an `EdgeDirection`, and hands out its other matrices on request; a `BipartiteGraph` is a `BiadjacencyMatrix`; a `LabeledGraph` is a graph built from edges between named nodes.

## Components

| Component | Description |
|---|---|
| [graph.py](graph.py) | `Graph`, a directed or undirected weighted graph |
| [bipartite.py](bipartite.py) | `BipartiteGraph`, a weighted graph between left and right nodes |
| [labeled_graph.py](labeled_graph.py) | `LabeledGraph`, a graph built from edges between named nodes |
| [edges/](edges/README.md) | Edge direction, edge lists and how coinciding edges merge |
| [nodes/](nodes/README.md) | Node labels and node partitions |
