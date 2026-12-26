# random_graphs

## Overview

Random graph models, each drawing graphs from a configured distribution.

## Components

| Component | Description |
|---|---|
| [graph_model.py](graph_model.py) | `GraphModel`, the model interface |
| [graph_models/](graph_models/README.md) | Erdos-Renyi, stochastic block and Barabasi-Albert models |
| [pair_sampling.py](pair_sampling.py) | Exact sampling of independent edges in time and memory proportional to the edges |
