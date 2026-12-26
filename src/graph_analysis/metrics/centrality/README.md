# centrality

## Overview

Node centrality behind the `Centrality` interface. Walk-based scores solve a sparse linear system chosen by `LinearSystemMethod`.

## Components

| Component | Description |
|---|---|
| [centrality.py](centrality.py) | `Centrality`, the interface |
| [centralities/](centralities/README.md) | Degree, PageRank, eigenvector, Katz, closeness and betweenness |
| [linear_system/](linear_system/README.md) | `LinearSystemSolver`, solves `x = c M x + b` for PageRank and Katz |
| [scaling.py](scaling.py) | `CentralityScaling`, how a score vector is scaled |
| [spectral_radius.py](spectral_radius.py) | Spectral radius and the nodes on cycles, for Katz and eigenvector centrality |
