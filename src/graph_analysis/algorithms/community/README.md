# community

## Overview

Community detection by Leiden or Louvain. `CommunityDetection` holds the algorithm choice and the settings of each algorithm.

## Components

| Component | Description |
|---|---|
| [detection.py](detection.py) | `CommunityDetection`, the algorithm choice and each algorithm's settings |
| [method.py](method.py) | `CommunityDetectionMethod`: Leiden or Louvain |
| [community_detector.py](community_detector.py) | `CommunityDetector`, the detector interface |
| [community_detectors/](community_detectors/README.md) | Leiden and Louvain detectors |
