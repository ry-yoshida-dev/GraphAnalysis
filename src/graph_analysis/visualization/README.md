# visualization

## Overview

Draws graphs and the results computed on them with MatplotlibUtilities. Needs the `visualization` extra. Node positions come from a [layout](../layout/README.md) or from the caller.

## Components

| Component | Description |
|---|---|
| [visualizer.py](visualizer.py) | `GraphVisualizer`, draws a graph on a new figure or on a subplot |
| [highlight.py](highlight.py) | `Highlight`, the nodes and edges of a path, a cut or an edge list to set apart |
| [node_drawer.py](node_drawer.py) | `NodeDrawer`, nodes colored by group or value and sized by value |
| [edge_drawer.py](edge_drawer.py) | `EdgeDrawer`, edges as lines or arrows, with widths by weight |
| [label_drawer.py](label_drawer.py) | `LabelDrawer`, node labels |
| [value_scaling.py](value_scaling.py) | Maps values to sizes and widths |

## Examples

```python
from graph_analysis.algorithms import ShortestPathFinder
from graph_analysis.visualization import GraphVisualizer, Highlight

path = ShortestPathFinder().find(graph, [0]).path(0, 4)
maker = GraphVisualizer().draw(graph, highlight=Highlight.from_path(path))
maker.finalize(save_path="path.png")
```
