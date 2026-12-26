# assignment

## Overview

How spectral clustering turns the rows of an embedding into cluster labels. `ClusterAssignmentConfig` builds the assigner a config section names.

## Components

| Component | Description |
|---|---|
| [cluster_assigner.py](cluster_assigner.py) | `ClusterAssigner`, the assignment interface, whose implementations register by method |
| [cluster_assigners/](cluster_assigners/README.md) | k-means and discretization assigners |
| [method.py](method.py) | `ClusterAssignmentMethod`, the assignment choice |
| [config.py](config.py) | `ClusterAssignmentConfig`, the method and its parameters |
