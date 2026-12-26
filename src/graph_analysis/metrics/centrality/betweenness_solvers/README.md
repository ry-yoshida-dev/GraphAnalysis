# betweenness_solvers

## Overview

Implementations of `BetweennessSolver`, each delegating Brandes' algorithm to an optional library.

## Components

| Component | Description |
|---|---|
| [igraph.py](igraph.py) | `IgraphBetweennessSolver`, with an optional path length cutoff |
| [networkx.py](networkx.py) | `NetworkxBetweennessSolver`, with optional source sampling |
