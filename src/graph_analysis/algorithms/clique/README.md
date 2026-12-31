# clique

## Overview

The largest group of nodes that are all joined to each other.

## Components

| Component | Description |
|---|---|
| [finder.py](finder.py) | `MaximumCliqueFinder`, one search per node in degeneracy order |
| [search.py](search.py) | `CliqueSearch`, branch and bound among a few nodes |
| [edge_cover.py](edge_cover.py) | `CliqueEdgeCover`, cliques that contain every edge, for the integer programs of colorings and independent sets |
