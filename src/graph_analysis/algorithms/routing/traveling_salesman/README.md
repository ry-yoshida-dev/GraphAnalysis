# traveling_salesman

## Overview

Short tours through all or chosen nodes, closed or with open ends, over direct edges only or along shortest paths.

## Components

| Component | Description |
|---|---|
| [solver.py](solver.py) | `TravelingSalesmanSolver`, from a graph to a tour |
| [result.py](result.py) | `Tour`, the order of the stops, the route and its length |
| [open_ends.py](open_ends.py) | `OpenEnds`, turns a tour with open ends into a closed one and back |
| [optimization/](optimization/README.md) | The algorithms that order the stops |
