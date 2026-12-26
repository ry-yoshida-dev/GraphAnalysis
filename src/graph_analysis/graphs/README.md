# graphs

## Overview

Graph objects. A `Graph` is a `WeightMatrix` plus an `EdgeDirection`, and hands out its other matrices on request; a `BipartiteGraph` is a `BiadjacencyMatrix`.

## Components

| Component | Description |
|---|---|
| [graph.py](graph.py) | `Graph`, a directed or undirected weighted graph |
| [bipartite.py](bipartite.py) | `BipartiteGraph`, a weighted graph between left and right nodes |
| [edge_direction.py](edge_direction.py) | `EdgeDirection`, directed or undirected |
| [edge_merge_rule.py](edge_merge_rule.py) | `EdgeMergeRule`, how coinciding edges combine their weights |
| [edge_list.py](edge_list.py) | `EdgeList`, edges as aligned source, target and weight arrays |
