# labeling

## Overview

Labels of least energy for the nodes of a graph: a cost for every allowed label of a node, plus a cost for the labels at the ends of every edge, by default the Potts model, minimized by moves that are minimum cuts.

## Components

| Component | Description |
|---|---|
| [expansion.py](expansion.py) | `AlphaExpansion`, energy minimization by alpha-expansion moves |
| [edge_incidence.py](edge_incidence.py) | `EdgeIncidence`, the edges at every node, which keep each move local |
| [pairwise.py](pairwise.py) | `PairwiseCost`, abstract cost of the labels at the ends of every edge |
| [potts.py](potts.py) | `PottsCost`, the edge weight where labels differ |
| [costs.py](costs.py) | `LabelCosts`, the allowed labels of every node and their costs, held sparsely |
| [result.py](result.py) | `Labeling`, the labels and their energy |
