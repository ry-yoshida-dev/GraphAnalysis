# optimization

## Overview

Orders stops into a short closed tour, given the cost between every two.

## Components

| Component | Description |
|---|---|
| [tour_optimizer.py](tour_optimizer.py) | `TourOptimizer`, the abstract optimizer |
| [tour_optimizers/](tour_optimizers/README.md) | Its implementations |
| [method.py](method.py) | `TourOptimizationMethod`, local search or integer program |
| [config.py](config.py) | `TourOptimizerConfig`, an optimizer chosen by method and parameters |
| [length.py](length.py) | Length of a closed tour |
