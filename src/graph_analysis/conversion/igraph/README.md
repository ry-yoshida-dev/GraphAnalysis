# igraph

## Overview

Converts matrices to and from python-igraph, and supports the code that calls igraph on the converted graph.

## Components

| Component | Description |
|---|---|
| [converter.py](converter.py) | `IgraphConverter`, to and from python-igraph |
| [seeding.py](seeding.py) | `seeded_igraph`, runs igraph calls with a seeded generator |
| [api/](api/README.md) | The import and types of python-igraph |
