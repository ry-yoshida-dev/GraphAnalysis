# betweenness

## Overview

Shortest path betweenness, run by python-igraph or NetworkX as `BetweennessBackend` chooses.

## Components

| Component | Description |
|---|---|
| [centrality.py](centrality.py) | `BetweennessCentrality`, the backend choice and each backend's settings |
| [method.py](method.py) | `BetweennessBackend`, the library choice |
| [solver.py](solver.py) | `BetweennessSolver`, the betweenness interface |
| [solvers/](solvers/README.md) | igraph and NetworkX betweenness |
