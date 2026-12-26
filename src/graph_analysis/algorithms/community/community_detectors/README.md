# community_detectors

## Overview

Implementations of `CommunityDetector`, each delegating to an optional library.

## Components

| Component | Description |
|---|---|
| [leiden.py](leiden.py) | `LeidenCommunityDetector`, the Leiden algorithm from python-igraph |
| [louvain.py](louvain.py) | `LouvainCommunityDetector`, the Louvain algorithm from NetworkX |
