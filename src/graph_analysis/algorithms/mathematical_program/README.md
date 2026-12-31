# mathematical_program

## Overview

Linear and binary programs solved by HiGHS, shared by the algorithms that reduce to them.

## Components

| Component | Description |
|---|---|
| [linear.py](linear.py) | `LinearProgram`, real values at the least cost |
| [binary.py](binary.py) | `BinaryProgram`, a choice of items at the least cost |
| [outcome.py](outcome.py) | `LinearProgramOutcome`, values, reduced costs and prices |
| [status.py](status.py) | `LinearProgramStatus`, how a solution ended |
| [scaling.py](scaling.py) | Scales costs to the tolerances of HiGHS |
