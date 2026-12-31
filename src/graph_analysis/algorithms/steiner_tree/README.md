# steiner_tree

## Overview

Light trees that connect chosen nodes through any others.

## Components

| Component | Description |
|---|---|
| [solver.py](solver.py) | `SteinerTreeSolver`, checks, Mehlhorn's algorithm and pruning |
| [dreyfus_wagner.py](dreyfus_wagner.py) | `DreyfusWagnerSearch`, the exact dynamic program over sets of terminals |
| [method.py](method.py) | `SteinerTreeMethod`, approximate or exact |
