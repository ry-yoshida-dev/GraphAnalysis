# local_search

## Overview

Iterated local search with exchanges of runs and Lin-Kernighan chains.

## Components

| Component | Description |
|---|---|
| [optimizer.py](optimizer.py) | `LocalSearchTourOptimizer`, random changes and their repair |
| [initial_order.py](initial_order.py) | The first tour, from nearest neighbors or a patched assignment |
| [tour_improver.py](tour_improver.py) | `TourImprover`, the moves that shorten a tour |
| [array_tour.py](array_tour.py) | `ArrayTour`, a tour whose changes can be undone |
