# general

## Overview

Optimal matchings of any undirected graph.

## Components

| Component | Description |
|---|---|
| [matcher.py](matcher.py) | `GeneralMatcher`, a matching by the chosen objective |
| [objective.py](objective.py) | `GeneralMatchingObjective`: maximum cardinality or weight, or minimum or maximum weight perfect |
| [method.py](method.py) | `GeneralMatchingMethod`, integer program or blossom algorithm |
| [result.py](result.py) | `GeneralMatching`, the pairs and their total weight |
