# path

## Overview

Shortest paths on top of `scipy.sparse.csgraph`, with the algorithm chosen by `ShortestPathMethod`.

## Components

| Component | Description |
|---|---|
| [shortest_finder.py](shortest_finder.py) | `ShortestPathFinder`, paths from chosen sources to every node |
| [shortest_method.py](shortest_method.py) | `ShortestPathMethod`: Dijkstra, Bellman-Ford, Johnson, Floyd-Warshall, or automatic |
| [shortest.py](shortest.py) | `ShortestPaths`, distances and predecessors per source |
| [nearest_source_finder.py](nearest_source_finder.py) | `NearestSourceFinder`, the closest of several sources for every node |
| [nearest_sources.py](nearest_sources.py) | `NearestSources`, its result |
| [k_shortest_finder.py](k_shortest_finder.py) | `KShortestPathFinder`, loopless paths by Yen's algorithm |
| [ranked.py](ranked.py) | `RankedPaths`, its result |
| [predecessor.py](predecessor.py) | Rebuilds a path from a predecessor array |
