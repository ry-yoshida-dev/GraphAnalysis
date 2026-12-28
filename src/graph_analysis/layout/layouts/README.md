# layouts

## Overview

Implementations of `Layout`.

## Components

| Component | Description |
|---|---|
| [stress.py](stress.py) | `StressLayout`, distances that match shortest path lengths; for up to a few thousand nodes |
| [force_directed.py](force_directed.py) | `ForceDirectedLayout`, Fruchterman-Reingold from python-igraph; for larger graphs |
| [spectral.py](spectral.py) | `SpectralLayout`, Laplacian eigenvectors |
| [circular.py](circular.py) | `CircularLayout`, a circle in index order |
| [layered.py](layered.py) | `LayeredLayout`, Sugiyama layers from python-igraph; for directed acyclic graphs |
| [bipartite.py](bipartite.py) | `BipartiteLayout`, two columns |
