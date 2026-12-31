# centrality

## Overview

Node centrality behind the `Centrality` interface. `CentralityConfig` builds the measure a config section names. Walk-based scores solve a sparse linear system chosen by `LinearSystemMethod`.

## Components

| Component | Description |
|---|---|
| [centrality.py](centrality.py) | `Centrality`, the interface, whose implementations register by method |
| [centralities/](centralities/README.md) | Degree, PageRank, eigenvector, Katz, closeness and betweenness |
| [method.py](method.py) | `CentralityMethod`, the measure |
| [config.py](config.py) | `CentralityConfig`, the measure and its parameters |
| [linear_system/](linear_system/README.md) | `LinearSystemSolver`, solves `x = c M x + b` for PageRank and Katz |
| [scaling.py](scaling.py) | `CentralityScaling`, how a score vector is scaled |
| [cyclic_core.py](cyclic_core.py) | `CyclicCore`, the nodes on cycles and the spectral radius they set, for Katz and eigenvector centrality |
