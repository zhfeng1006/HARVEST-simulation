# HARVEST simulation code

This code is written in Python and R. The files have the following roles.

- `mainFunction.py`: Main entry point for the simulations.
- `mainFunction.R`: Calls the Python entry point from R.
- `simulation.py`: Provides the data-generation functions.
- `harvest.py`: Implements HARVEST.
- `r_forest_library.R`: Ranks predictors and fits candidate random forests.
- `r_backend.py`: Connects Python to the R forest code.
- `run_simulation.py`: Runs the simulations.
- `summarize.py`: Summarizes saved simulation outputs.
- `config/J3.json`: Configuration file for the three-category simulation.
- `config/J5.json`: Configuration file for the five-category simulation.
- `requirements.txt`: Lists Python dependencies.
- `assessment_results.zip`: Contains saved simulation outputs.
- `SHA256SUMS.txt`: Lists file checksums.
