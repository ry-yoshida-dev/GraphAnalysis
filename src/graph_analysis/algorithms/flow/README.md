# flow

## Overview

Maximum flows and minimum cuts on integer capacities, and minimum cuts between terminals joined to every node on real capacities, both by the augmenting path algorithm chosen by `MaximumFlowMethod`. Also flows of minimum cost and the minimum cut of a whole graph.

## Components

| Component | Description |
|---|---|
| [method.py](method.py) | `MaximumFlowMethod`, Dinic or Edmonds-Karp |
| [maximum_flow/](maximum_flow/README.md) | `MaximumFlowSolver` and its result, the flow and a minimum cut |
| [terminal_cut/](terminal_cut/README.md) | `TerminalCutSolver` and its result, the minimum cut between a source and a sink joined to every node |
| [minimum_cost/](minimum_cost/README.md) | `MinimumCostFlowSolver` and its result, the cheapest flow from supplies to demands |
| [global_cut/](global_cut/README.md) | `GlobalCutSolver` and its result, the minimum cut without a source and sink |
