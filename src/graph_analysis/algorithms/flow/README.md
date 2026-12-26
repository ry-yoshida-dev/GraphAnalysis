# flow

## Overview

Maximum flow between two nodes on integer capacities, with the minimum cut that certifies it.

## Components

| Component | Description |
|---|---|
| [solver.py](solver.py) | `MaximumFlowSolver`, the flow and a minimum cut |
| [method.py](method.py) | `MaximumFlowMethod`, Dinic or Edmonds-Karp |
| [result.py](result.py) | `MaximumFlow`, flow value, flow matrix and cut |
