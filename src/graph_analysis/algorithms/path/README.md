# path

## Overview

Shortest paths, nearest sources and the K shortest paths.

## Components

| Component | Description |
|---|---|
| [shortest/](shortest/README.md) | `ShortestPathFinder`, paths from chosen sources to every node |
| [nearest_source/](nearest_source/README.md) | `NearestSourceFinder`, the closest of several sources for every node |
| [k_shortest/](k_shortest/README.md) | `KShortestPathFinder`, loopless paths by Yen's algorithm |
| [predecessor.py](predecessor.py) | Rebuilds a path from a predecessor array, shared with traversals |
