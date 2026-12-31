# spanning_tree

## Overview

Optimal spanning forests of undirected graphs and arborescences of directed ones, exact for zero and negative weights.

## Components

| Component | Description |
|---|---|
| [forest_finder.py](forest_finder.py) | `SpanningForestFinder`, one optimal spanning tree per component |
| [arborescence_finder.py](arborescence_finder.py) | `ArborescenceFinder`, the optimal tree with a path from a root to every node |
| [cycle_contraction.py](cycle_contraction.py) | `CycleContraction`, the edges of the lightest arborescence, by merging cycles |
| [objective.py](objective.py) | `SpanningTreeObjective`, minimum or maximum |
