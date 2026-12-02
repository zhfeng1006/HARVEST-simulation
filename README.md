# HARVEST simulation code

This code is written in Python and R. The files have the following roles.

- `mainFunction.py`: Main entry point for the simulations.
- `mainFunction.R`: Calls the Python entry point from R.
- `simulation.py`: Provides the simulation settings and data-generation functions.
- `harvest.py`: Implements HARVEST.
- `r_forest_library.R`: Ranks predictors and fits candidate random forests.
- `r_backend.py`: Connects Python to the R forest code.
- `run_simulation.py`: Runs the simulations.
- `summarize.py`: Summarizes saved simulation outputs.
- `requirements.txt`: Lists Python dependencies.
