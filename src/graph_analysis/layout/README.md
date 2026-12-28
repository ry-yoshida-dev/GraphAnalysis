# layout

## Overview

Node coordinates in the plane behind the `Layout` interface, for drawing a graph with [visualization/](../visualization/README.md) or any other tool. `LayoutConfig` builds the layout a config section names.

## Components

| Component | Description |
|---|---|
| [layout.py](layout.py) | `Layout`, the interface, whose implementations register by method |
| [layouts/](layouts/README.md) | Stress, force-directed, spectral, circular, layered and bipartite |
| [method.py](method.py) | `LayoutMethod`, how nodes are placed |
| [config.py](config.py) | `LayoutConfig`, the layout and its parameters |
| [component_packer.py](component_packer.py) | `ComponentPacker`, places unconnected components side by side |

## Examples

```python
from graph_analysis.layout import StressLayout

positions = StressLayout().compute(graph)  # (N, 2)
```
