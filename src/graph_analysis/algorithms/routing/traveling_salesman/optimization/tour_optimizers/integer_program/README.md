# integer_program

## Overview

The integer program of Dantzig, Fulkerson and Johnson, with cuts added as they are violated.

## Components

| Component | Description |
|---|---|
| [optimizer.py](optimizer.py) | `IntegerProgramTourOptimizer`, bounds, ruled out connections and the final program |
| [tour_program.py](tour_program.py) | `TourProgram`, the constraints on a tour |
| [cut_separation.py](cut_separation.py) | Finds sets of stops a solution leaves too rarely |
