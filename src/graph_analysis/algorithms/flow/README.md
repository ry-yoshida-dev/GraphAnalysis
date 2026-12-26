# flow

## Overview

Maximum flows and minimum cuts on integer capacities, and minimum cuts between terminals joined to every node on real capacities. Both use the augmenting path algorithm chosen by `MaximumFlowMethod`.

## Components

| Component | Description |
|---|---|
| [method.py](method.py) | `MaximumFlowMethod`, Dinic or Edmonds-Karp |
| [maximum_flow/](maximum_flow/README.md) | `MaximumFlowSolver` and its result, the flow and a minimum cut |
| [terminal_cut/](terminal_cut/README.md) | `TerminalCutSolver` and its result, the minimum cut between a source and a sink joined to every node |
