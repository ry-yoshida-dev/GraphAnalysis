# centrality

## Overview

Node centrality behind the `Centrality` interface. Walk-based scores solve a sparse linear system chosen by `LinearSystemMethod`; betweenness runs on python-igraph or NetworkX, chosen by `BetweennessBackend`.

## Components

| Component | Description |
|---|---|
| [centrality.py](centrality.py) | `Centrality`, the interface |
| [centralities/](centralities/README.md) | Degree, PageRank, eigenvector, Katz, closeness and betweenness |
| [spectral_radius.py](spectral_radius.py) | Spectral radius and the nodes on cycles, for Katz and eigenvector centrality |
| [linear_system_solver.py](linear_system_solver.py) | `LinearSystemSolver`, solves `x = c M x + b` |
| [linear_system_method.py](linear_system_method.py) | `LinearSystemMethod`: direct, GMRES or power iteration |
| [dangling_node_policy.py](dangling_node_policy.py) | `DanglingNodePolicy`, PageRank's jump from nodes without out-edges |
| [scaling.py](scaling.py) | `CentralityScaling`, how a score vector is scaled |
| [closeness_variant.py](closeness_variant.py) | `ClosenessVariant`, classic or harmonic |
| [distance_direction.py](distance_direction.py) | `DistanceDirection`, incoming or outgoing distances |
| [betweenness_solver.py](betweenness_solver.py) | `BetweennessSolver`, the betweenness interface |
| [betweenness_solvers/](betweenness_solvers/README.md) | igraph and NetworkX betweenness |
| [betweenness_backend.py](betweenness_backend.py) | `BetweennessBackend`, the library choice |
