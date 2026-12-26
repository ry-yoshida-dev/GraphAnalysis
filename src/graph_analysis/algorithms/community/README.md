# community

## Overview

Community detection: groups of nodes with more edges inside than between them. `CommunityDetection` runs the algorithm chosen by `CommunityDetectionMethod`, and `Modularity` in `metrics` scores the result.

## Components

| Component | Description |
|---|---|
| [detection.py](detection.py) | `CommunityDetection`, the algorithm choice and each algorithm's settings |
| [method.py](method.py) | `CommunityDetectionMethod`: Leiden or Louvain |
| [community_detector.py](community_detector.py) | `CommunityDetector`, the detector interface |
| [community_detectors/](community_detectors/README.md) | Leiden and Louvain detectors |
| [leiden_objective.py](leiden_objective.py) | `LeidenObjective`: modularity or the constant Potts model |
