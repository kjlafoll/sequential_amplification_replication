# Replication package for "Sequential Amplification"

This package contains the Python code that produces every figure, table, and number reported in the article and its Online Supplement. It accompanies the submission as supplementary material and will be deposited in a public repository upon publication. The package is anonymized for review.

## Requirements and running

* Python 3.13 with NumPy, SciPy, and Matplotlib (exact versions in `requirements.txt`; install with `pip install -r requirements.txt`).
* Run `python run_all.py` from this folder. It runs every script in turn, stops with an error message if any script fails, and prints the time each takes.
* A full run takes about 35 minutes on two processor cores. Most of the time is spent in `robustness_search.py` and `recovery.py`. Every other script finishes in seconds to a few minutes and can be run on its own (`python <script>.py`).
* All results are deterministic. The parameter-recovery analysis is the only Monte Carlo analysis and uses fixed random seeds. The sample paths drawn in Figures 1 and 2 also use fixed seeds and are illustrations only.
* Output is written to `output/`. Figures are `output/figure*.jpg`. Console output of each analysis is saved as `output/<name>.txt`. The values plotted in every figure and reported in every table are also written as CSV files to `output/data/`. The `output/` folder shipped with the package was produced by a clean run of this code.

## Where each result comes from

| Article or supplement item | Script | Output (in `output/`) |
|---|---|---|
| Figure 1 (evaluation in the diffusion decision model; Equation A1) | `fig1_ddm.py` | `figure1.jpg`, `data/figure1.csv` |
| Figure 2 (aggregation rules and mechanisms) | `fig2_mechanisms.py` | `figure2.jpg`, `data/figure2.csv` |
| Figure 3 (optimal response bias; Equation 5) | `fig3_optimum.py` | `figure3.jpg`, `data/figure3.csv` |
| Figure 4 (decision time, hand-offs, discernment and caution) | `fig4_time.py` | `figure4.jpg`, `figure4_values.txt`, `data/figure4.csv` |
| Figure 5 (stages, final deciders, shared evidence, standards) | `fig5_roles.py` | `figure5.jpg`, `figure5_values.txt`, `data/figure5.csv` |
| Figure 6 (framework; optima for three reviewers) | `fig6_framework.py` | `figure6.jpg`, `data/figure6.csv` |
| Tables 1, 3, and 4 | Conceptual; no computation | |
| Table 2 (choices and decision times under each mechanism) | `extensions.py`, part (3) | `extensions.txt` |
| Tables A1 to A3 (Appendix A) | `tables.py` | `tables.txt`, `data/tableA1.csv` to `data/tableA3.csv` |
| Numbers reported in the text (single reviewer, Equations 3 to 5, stages, shared evidence, voice, momentum) | `reported_numbers.py` | `reported_numbers.txt` |
| Reviewer roles and accountability (Equation 6, Proposition 3); joint versus common optima | `design.py` | `design.txt` |
| Standards (Proposition 4); informed reviewers; asymmetric drift rates; continuous merit; voice with shared evidence; responses to a review-time budget | `governance.py` | `governance.txt` |
| Stages that differ; costs per evaluation; updating by final deciders; decision-time diagnostics; interventions that move several parameters | `extensions.py` | `extensions.txt` |
| Proposition 2 (a single reviewer matches any chain in less expected time; 446 combinations) | `check_sequential_test.py` | `sequential_test.txt` |
| Momentum in committees and disjunctive panels; calibration of momentum strengths (Appendix A) | `influence.py`, `momentum_strength.py` | `momentum_strength.txt` |
| Online Supplement S1 (precision) | `precision.py` | `precision.txt` |
| Online Supplement S2 (all starting points and shift sizes; momentum by channel) | `sweep_all_starting_points.py`, `sweep_channels.py`, `sweep_optimum.py` | `sweep_*.txt` |
| Online Supplement S2 (search for exceptions) | `robustness_search.py` | `robustness_search.txt` |
| Online Supplement S2 and Table S2 (shared evidence across prevalence and costs) | `shared_evidence_L.py`, `tables.py` | `shared_evidence_L.txt`, `tables.txt`, `data/tableS2.csv` |
| Table S1 (relaxed assumptions) | `tables.py` | `tables.txt`, `data/tableS1.csv` |
| Online Supplement S3 and Table S3 (parameter recovery) | `recovery.py` | `recovery.txt`, `data/tableS3.csv` |
| Online Supplement S4 (costs of review, review-time budget, overload, informed reviewers, momentum and voice) | `governance.py`, `design.py`, `extensions.py` | as above |
| Figures S1 to S3 | `figS1_shared_evidence.py`, `figS2_capacity.py`, `figS3_dependence.py` | `figureS1.jpg` to `figureS3.jpg`, `data/figureS*.csv` |

Some console output reports auxiliary quantities that the article does not discuss. They are left in place because they are computed along the way.

## Terminology in the code

The code uses earlier working names for some quantities.

* `s` (and "openness" in comments and console output) is response bias, z/a.
* "Evaluator" is a reviewer. "Any-one" or "panel" is a disjunctive panel, and "majority" is majority rule.
* `v0` is discernment, `a` is caution, `t0` is non-decision time, and `L` is c(1 − π)/π.
* Momentum on "openness," "interpretation," and "caution" is momentum on response bias, on the drift rate, and on threshold separation.
* `sc` is the standard deviation of the evidence shared by all reviewers of a case. The "main normalization" holds a neutral reviewer's accuracy at .867, and the alternative holds discernment at 0.75.

## Baseline values

* Discernment v0 = 0.75 and caution a = 2.5, so a neutral reviewer is 86.7 percent accurate.
* The illustrative shift raises response bias from .632 to .732.
* Momentum strengths for chains are lambda = .06, delta = .154, and kappa = .206, each of which raises the second reviewer's approval of bad cases from .234 to .299. For committees and disjunctive panels, delta = .912 or lambda = .368.
* Final deciders under filtered review update on each earlier approval by shifting response bias by ln(g/b)/(4 v0 a).

## Methods

* **Analytic.** Equations 1 to 6 and A1 to A9, the payoff representation, the results for stages that differ, the conditions under which reviewers who condition on arrival or on being decisive reach the optimum, Propositions 1 to 3, the first part of Proposition 4, and the result that the optimum is k/(n+1) under shared evidence when L = 1. `core.py` implements the closed forms.
* **Exact numerical.** All other results use closed forms, finite sums, root-finding (`scipy.optimize.brentq`, tolerance 1e-12), and numerical integration.
  * Reviewers who differ: a 4,001-point grid for discernment and 40-node Gauss-Hermite quadrature for caution and response bias (`core.gb_hetero`).
  * Shared evidence: a 6,001-point grid over ±9 standard deviations (`core.structure_common`).
  * Deadlines and first-passage times: the series of Navarro and Fuss (2009) (`wiener.py`, `core.p_upper_by`).
  * Optima: a 333-point grid on response bias, refined on a 201-point grid (`core.optimum`).
  * `precision.py` doubles every grid, node count, and series length. No probability changes by more than 1e-8.
* **Monte Carlo.** Only the parameter-recovery analysis (`recovery.py`; Euler steps of 0.001; fixed seeds).

## Files

| File | Contents |
|---|---|
| `run_all.py` | Runs every script below in order |
| `core.py` | Model: choice probabilities, decision times, value, optima, stage-specific response bias, shared evidence, momentum, heterogeneity, deadlines |
| `wiener.py` | First-passage-time densities with drift variability |
| `style.py` | Plot style, output location, and CSV export of plotted values |
| `influence.py` | Momentum through each channel |
| `fig*.py` | Figures 1 to 6 and S1 to S3 |
| `tables.py` | Tables A1 to A3, S1, and S2 |
| `reported_numbers.py`, `design.py`, `governance.py`, `extensions.py` | Numbers reported in the text, Appendix A, and the Online Supplement |
| `check_sequential_test.py` | Check of Proposition 2 |
| `momentum_strength.py`, `shared_evidence_L.py`, `sweep_*.py`, `robustness_search.py` | Robustness analyses (Online Supplement S2) |
| `recovery.py` | Parameter recovery (Online Supplement S3) |
| `precision.py` | Precision checks (Online Supplement S1) |

## Reference

Navarro, D. J., & Fuss, I. G. 2009. Fast and accurate calculations for first-passage times in Wiener diffusion models. *Journal of Mathematical Psychology*, 53: 222–230.
