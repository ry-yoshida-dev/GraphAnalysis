# assignment

## Overview

How spectral clustering turns the rows of an embedding into cluster labels, chosen by `ClusterAssignment`.

## Components

| Component | Description |
|---|---|
| [cluster_assigner.py](cluster_assigner.py) | `ClusterAssigner`, the assignment interface |
| [cluster_assigners/](cluster_assigners/README.md) | k-means and discretization assigners |
| [method.py](method.py) | `ClusterAssignment`, the assignment choice |
