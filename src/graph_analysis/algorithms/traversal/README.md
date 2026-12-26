# traversal

## Overview

Visiting the nodes reachable from a start node, and ordering a directed acyclic graph.

## Components

| Component | Description |
|---|---|
| [traverser.py](traverser.py) | `GraphTraverser`, breadth-first or depth-first traversal |
| [order.py](order.py) | `TraversalOrder`, the two orders |
| [result.py](result.py) | `Traversal`, visiting order and traversal tree |
| [topological_sorter.py](topological_sorter.py) | `TopologicalSorter`, levels and topological order by a level-synchronous Kahn's algorithm |
