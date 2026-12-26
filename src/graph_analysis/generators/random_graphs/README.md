# random_graphs

## Overview

Random graph models, each drawing graphs from a configured distribution. `GraphModelConfig` builds the model a config section names.

## Components

| Component | Description |
|---|---|
| [graph_model.py](graph_model.py) | `GraphModel`, the model interface, whose implementations register by method |
| [graph_models/](graph_models/README.md) | Erdos-Renyi, stochastic block and Barabasi-Albert models |
| [method.py](method.py) | `GraphModelMethod`, the model choice |
| [config.py](config.py) | `GraphModelConfig`, the model and its parameters |
| [pair_sampling.py](pair_sampling.py) | Exact sampling of independent edges in time and memory proportional to the edges |
