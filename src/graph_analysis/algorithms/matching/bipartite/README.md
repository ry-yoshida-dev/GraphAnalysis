# bipartite

## Overview

Optimal matchings of a bipartite graph, given as a `BiadjacencyMatrix`.

## Components

| Component | Description |
|---|---|
| [matcher.py](matcher.py) | `BipartiteMatcher`, a matching by the chosen objective |
| [objective.py](objective.py) | `BipartiteMatchingObjective`: maximum cardinality, minimum or maximum weight full, or maximum weight |
| [result.py](result.py) | `BipartiteMatching`, the pairs and their total weight |
