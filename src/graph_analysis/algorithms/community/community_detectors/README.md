# community_detectors

## Overview

Implementations of `CommunityDetector`, each delegating to an optional library and registered under its `CommunityDetectionMethod`.

## Components

| Component | Description |
|---|---|
| [leiden/](leiden/README.md) | `LeidenCommunityDetector`, the Leiden algorithm from python-igraph, and its objective |
| [louvain.py](louvain.py) | `LouvainCommunityDetector`, the Louvain algorithm from NetworkX |
