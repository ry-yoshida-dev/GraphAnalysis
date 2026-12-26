# community

## Overview

Community detection by Leiden or Louvain. `CommunityDetectionConfig` builds the detector a config section names.

## Components

| Component | Description |
|---|---|
| [community_detector.py](community_detector.py) | `CommunityDetector`, the detector interface, whose implementations register by method |
| [community_detectors/](community_detectors/README.md) | Leiden and Louvain detectors |
| [method.py](method.py) | `CommunityDetectionMethod`: Leiden or Louvain |
| [config.py](config.py) | `CommunityDetectionConfig`, the method and its parameters |
