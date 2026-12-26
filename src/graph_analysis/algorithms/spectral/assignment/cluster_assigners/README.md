# cluster_assigners

## Overview

Implementations of `ClusterAssigner`, which turn a spectral embedding into cluster labels.

## Components

| Component | Description |
|---|---|
| [kmeans.py](kmeans.py) | `KMeansClusterAssigner`, k-means++ with restarts |
| [discretization.py](discretization.py) | `DiscretizationClusterAssigner`, Yu and Shi's rotation to a partition matrix |
