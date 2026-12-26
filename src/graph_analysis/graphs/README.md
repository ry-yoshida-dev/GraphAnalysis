# graphs

## Overview

Graph objects. A `Graph` is a `WeightMatrix` plus an `EdgeDirection`, and hands out its other matrices on request; a `BipartiteGraph` is a `BiadjacencyMatrix`. Alongside them: `NodeLabels` and `LabeledGraph` translate node names to and from node indices, and `NodePartition` holds groups of nodes such as components or communities.

## Components

| Component | Description |
|---|---|
| [graph.py](graph.py) | `Graph`, a directed or undirected weighted graph |
| [bipartite.py](bipartite.py) | `BipartiteGraph`, a weighted graph between left and right nodes |
| [edge_direction.py](edge_direction.py) | `EdgeDirection`, directed or undirected |
| [edge_merge_rule.py](edge_merge_rule.py) | `EdgeMergeRule`, how coinciding edges combine their weights |
| [edge_list.py](edge_list.py) | `EdgeList`, edges as aligned source, target and weight arrays |
| [node_labels.py](node_labels.py) | `NodeLabels`, node names mapped to and from node indices |
| [labeled_graph.py](labeled_graph.py) | `LabeledGraph`, a graph built from edges between named nodes |
| [node_partition.py](node_partition.py) | `NodePartition`, nodes split into disjoint groups: components or communities |
