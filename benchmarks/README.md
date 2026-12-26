# benchmarks

## Overview

Scripts that measure GraphAnalysis against other libraries. They need the `igraph` and `networkx` extras.

## Components

| Component | Description |
|---|---|
| [networkx_comparison.py](networkx_comparison.py) | Times each task on one random graph against NetworkX, with default settings on both sides, and prints the Markdown table in the root README |

## Examples

```bash
uv run --all-extras python benchmarks/networkx_comparison.py --nodes 20000 --edges 100000
```
