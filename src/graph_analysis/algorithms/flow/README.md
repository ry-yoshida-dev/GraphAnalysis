# flow

## Overview

Maximum flow between two nodes on integer capacities, with the minimum cut that certifies it, and minimum cuts of graphs with real terminal capacities, as energy minimization by graph cuts builds them.

## Components

| Component | Description |
|---|---|
| [solver.py](solver.py) | `MaximumFlowSolver`, the flow and a minimum cut |
| [method.py](method.py) | `MaximumFlowMethod`, Dinic or Edmonds-Karp |
| [result.py](result.py) | `MaximumFlow`, flow value, flow matrix and cut |
| [terminal_solver.py](terminal_solver.py) | `TerminalCutSolver`, the minimum cut between a source and a sink joined to every node, on real capacities |
| [terminal_result.py](terminal_result.py) | `TerminalCut`, the cut and its capacity |
