# HARVEST simulation code

HARVEST combines nested random-forest candidate predictions using an ordinal
pairwise criterion, complexity penalties and cumulative-probability calibration
(VEST). Native R `randomForest` builds the candidate libraries; Python generates
the samples, selects penalties, estimates weights and calibration maps, and
summarizes repeated experiments.

## Files

- `mainFunction.py`: common entry point for three or five categories.
- `mainFunction.R`: R launcher for the same Python entry point.
- `simulation.py`: public data-generation interface.
- `harvest.py`: objective, optimizer, VEST, decisions and metrics.
- `r_backend.py`, `r_forest_library.R`: native R forest interface and fitting.
- `run_simulation.py`: independent repetitions, source records and failure counts.
- `summarize.py`: summaries and error distributions from saved predictions.
- `config/J3.json`, `config/J5.json`: generating and fitting configurations.
- `assessment_results.zip`: actual assessment results and their provenance.
- `SHA256SUMS.txt`: checksums for the distributed repository files.

The assessment used Python 3.12.14, R 4.6.1 and `randomForest` 4.7-1.2.
Python dependency versions are pinned in `requirements.txt`.

## Installation and execution

Run from this repository directory:

```text
python -m pip install -r requirements.txt
Rscript -e "install.packages('randomForest', repos='https://cloud.r-project.org')"
python mainFunction.py --classes both --reps 20 --workers 4 --output results/run20
```

For 500 repetitions per setting, use a new output directory:

```text
python mainFunction.py --classes both --reps 500 --workers 4 --output results/run500
```

`--classes 3` or `--classes 5` runs one setting. The output directory must be
new or empty. `--config` accepts a configuration directory or a single-class
JSON file. `--master-seed` overrides the configured master seed. A repetition
uses `master_seed + classes*100000 + repetition*1009`.

If Rscript is not on PATH, pass `--rscript` or set `HARVEST_RSCRIPT`.
`--r-libs` optionally specifies the R package library. The R launcher accepts
the same arguments:

```text
Rscript mainFunction.R --classes both --reps 20 --workers 4 --output results/run20
```

Set `HARVEST_PYTHON` to select the Python executable used by that launcher.
Inspect configurations without fitting:

```text
python mainFunction.py --classes both --check-config
```

## Generating and fitting settings

Both settings use 20 normal AR(1) predictors with correlation 0.3 and independent
zero-coefficient probability 0.5. Nonzero coefficients are `a*Uniform(0.5,1.5)`.
Each repetition draws one coefficient vector shared by independently generated
training, validation and test samples of 500, 200 and 1000 observations.
Standard logistic latent errors and the configured cutpoints generate ordinal
labels, encoded from zero.

| Categories | Coefficient amplitude a | Latent cutpoints |
|---|---:|---|
| 3 | 2.2 | -0.8169234628027927, 0.8169234628027927 |
| 5 | 1.4 | 2.8, 4.2, 5.6, 7.0 |

The stored floating-point value `4.199999999999999` represents `1.4*3`.
Pilot OOB permutation importance uses `importance(type=1, scale=TRUE)`.
The ten nested candidate dimensions are 1, 2, 3, 4, 5, 7, 9, 12, 16 and 20.
Native forests use 500 trees, `nodesize=5`, square-root mtry and normalized
hard votes. `nodesize` is R's native stopping parameter. Exact importance ties
use predictor index; native forest terminal-class tie behavior is retained.

Training-only three-fold cross-validation selects among the 25 lambda/kappa
pairs in the configurations. Every fold rebuilds its candidate library.
Final weights and VEST use separate 100-observation validation subsets.
The weight optimizer uses 31 starts: a uniform vector, ten simplex vertices
and twenty Dirichlet starts. Temperature is 0.1, bridge exponent is 0.5,
epsilon is 0.01 and the VEST trust radius is 0.05. Class predictions use the
lower posterior median.

The coefficient amplitude and cutpoints were reconstructed in a separate
exploratory study of ten configurations per category, with three repetitions
per configuration. All 60 exploratory repetitions completed. Selection
minimized the largest absolute standardized discrepancy across the five
manuscript summaries, followed by RMS discrepancy and configuration name.
The scales were 0.025, 0.025, 0.050, 0.020 and 0.015 for Accuracy, OA, MAE,
ordinal risk and CBS. The selected configurations were frozen before twenty
new repetitions per category, using master seed 20270221. Those final test
outcomes did not select or change the configurations.

## Completed assessment

The delivered entry point completed 20 repetitions per category: 40 successes
and zero failures. The following values use predictions after VEST. SD is the
sample standard deviation across repetitions; MCSE is SD divided by sqrt(20).
The last column contains the supplied manuscript-table values.

| J | Metric | Mean | SD | MCSE | Manuscript table |
|---|---|---:|---:|---:|---:|
| 3 | Accuracy | 0.79315 | 0.02629 | 0.00588 | 0.74500 |
| 3 | OA | 0.93240 | 0.01730 | 0.00387 | 0.89500 |
| 3 | MAE | 0.27445 | 0.02603 | 0.00582 | 0.36000 |
| 3 | Ordinal risk | 0.13830 | 0.01377 | 0.00308 | 0.14900 |
| 3 | CBS | 0.10958 | 0.00615 | 0.00137 | 0.09600 |
| 5 | Accuracy | 0.69540 | 0.02639 | 0.00590 | 0.70000 |
| 5 | OA | 0.84765 | 0.02376 | 0.00531 | 0.89000 |
| 5 | MAE | 0.53180 | 0.06172 | 0.01380 | 0.42800 |
| 5 | Ordinal risk | 0.15349 | 0.01439 | 0.00322 | 0.17900 |
| 5 | CBS | 0.09402 | 0.00970 | 0.00217 | 0.11200 |

These reconstructed generating settings produce different means from the
manuscript summaries. Five-category Accuracy differs by -0.00460, OA by
-0.04235 and MAE by +0.10380. The mean first-category frequency is 0.68875;
the constant-first-category rule therefore has Accuracy 0.68875, compared
with HARVEST's 0.69540.

For three categories, VEST increases Accuracy from 0.78515 to 0.79315 and
decreases OA from 0.94040 to 0.93240, leaving MAE at 0.27445. CBS decreases
from 0.11966273 to 0.10958177. For five categories, CBS decreases from
0.09652208 to 0.09402313. Full before/after summaries are included.
Mean effective dimension, selected-variable union size and active-candidate
count are 15.43908, 12.95 and 1.4 for J=3, and 9.83632, 8.95 and 1.2 for J=5.

Only twenty final repetitions per setting were executed. The 500-repetition
command above supports a subsequent larger run. Comparator-method results
are not included in this implementation assessment.

## Saved results and provenance

Extract the assessment files before summarizing them:

```text
python -m zipfile -e assessment_results.zip .
python summarize.py --input results/verification
```

The archive contains:

- `results/reported_comparison*.csv`: means, SDs, MCSEs and manuscript comparisons.
- `results/verification/`: all 40 test-prediction arrays, per-repetition metrics,
  before/after summaries, error distributions and portable configurations.
- `verification/reconstruction_plan.json`: the pre-specified exploratory design.
- `verification/screening_results.csv`: all twenty exploratory configuration means.
- `verification/selection_summary.json`: selected settings, criteria, seeds and
  references to the repository configurations.
- `verification/audit_summary.json`: independent checks of the executed archives.

The prediction arrays and numeric result tables are copied from the completed
assessment. Public result manifests use the portable repository configurations
and record the SHA256 of each original execution manifest. Machine-specific
paths and optimizer diagnostic logs are not part of this public export.
The independent final audit checked 160 native R libraries, 360 probability
tensors and 3,041,600 vote entries. All 40 VEST fits were solved; 94,166 of
94,240 optimizer starts met the convergence tolerances.

Saved predictions satisfy:

```text
J=3: MAE = 2 - Accuracy - OA
J=5: MAE = 2 - Accuracy - OA + P(error=3) + 2*P(error=4)
```

Both settings also satisfy `MAE = sum_k P(error >= k)`. Failed repetitions
in new runs are retained and counted without drawing replacement samples.
Use `--keep-r-exchange` when a new run should also retain every native R
input/output CSV, session record and RNG-state exchange.

## Organization reference

The main-entry/data-generator/helper layout follows the authors' repository
for *Semiparametric Partial Functional Regression Model for Estimating Optimal
Individualized Treatment Regime*, Statistics in Medicine 44 (2025), e70355:
[SPFR-OITR](https://github.com/codeSource26/SPFR-OITR),
[article](https://doi.org/10.1002/sim.70355).
The HARVEST implementation is independent of that source code.
