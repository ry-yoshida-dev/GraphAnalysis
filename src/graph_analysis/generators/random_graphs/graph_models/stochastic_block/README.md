# stochastic_block

## Overview

The stochastic block model: nodes in blocks, each pair an edge with a probability set by its blocks.

## Components

| Component | Description |
|---|---|
| [model.py](model.py) | `StochasticBlockGraphModel`, the model, also built from block sizes and a probability matrix |
| [node_block.py](node_block.py) | `NodeBlock`, one block's size and its edge probabilities toward every block |
