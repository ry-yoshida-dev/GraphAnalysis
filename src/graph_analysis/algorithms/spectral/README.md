# spectral

## Overview

Eigenpairs of the Laplacian and adjacency matrices of undirected graphs, and the analyses built on them.

## Components

| Component | Description |
|---|---|
| [analyzer.py](analyzer.py) | `SpectralAnalyzer`: spectra, algebraic connectivity, Fiedler vector, embedding |
| [clustering.py](clustering.py) | `SpectralClustering`, clusters from a Laplacian embedding |
| [decomposition.py](decomposition.py) | `SpectralDecomposition`, sorted eigenpairs with fixed signs |
| [spectrum_end.py](spectrum_end.py) | `SpectrumEnd`, smallest or largest |
| [solving/](solving/README.md) | Eigen solvers: dense, ARPACK and LOBPCG, and the choice between them |
| [assignment/](assignment/README.md) | How spectral clustering turns an embedding into labels: k-means or discretization |
