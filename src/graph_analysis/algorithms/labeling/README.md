# labeling

## Overview

Labels of least energy for the nodes of a graph: a cost for every allowed label of a node, plus a cost for every edge whose ends differ (the Potts model), minimized by moves that are minimum cuts.

## Components

| Component | Description |
|---|---|
| [expansion.py](expansion.py) | `AlphaExpansion`, Potts energy minimization by alpha-expansion moves |
| [costs.py](costs.py) | `LabelCosts`, the allowed labels of every node and their costs, held sparsely |
| [result.py](result.py) | `Labeling`, the labels and their energy |
