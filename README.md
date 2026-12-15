# Finite-scale diffusion entropy in renewal processes

MATLAB code for *Finite-scale diffusion entropy in renewal processes: waiting-time statistics, sampling, and aging*, by Korosh Mahmoodi, Scott Kerick and Piotr J. Franaszczuk.

Correspondence: korosh.mahmoodi@gmail.com

## Running the code

Extract the repository and open its folder in MATLAB. The only source file needed is `DEA_Renewal.m`; all other functions used for the experiments are defined within it. No experimental data, previous run files or separate MDEA function are needed.

Use a recent MATLAB release. R2020b or later was the original target, but the minimum supported release has not been independently tested. The code uses tables, tiled layouts, shared legends, `exportgraphics` and FFTs. Parallel Computing Toolbox is optional: independent jobs can run in parallel, using up to four workers when the code starts its own pool. If pool initialization fails, the calculations fall back to serial execution.

A writable Downloads directory, sufficient memory and free disk space are needed. The largest records contain 20 million time steps and the renewal calculations use large FFTs. The full run may take a considerable amount of time. The previous completed run occupied about 332 MiB before compression (182 MiB as a ZIP); allow additional space while the program is running.

For a smaller test of the workflow:

```matlab
DEA_Renewal('pilot',346597863)
```

The pilot reduces the record lengths, number of realizations, and selected theory settings. Its results should not be compared directly with the published numbers.

For the full configuration used in the manuscript, use the master seed recorded in the archived full run:

```matlab
DEA_Renewal('full',346597863)
```

This seed was recovered from the saved `master_seed.mat`. Individual simulation jobs use seeds derived from the master seed. For a new independent run, omit the seed:

```matlab
DEA_Renewal('full')
```

Every invocation starts from scratch and records the seed used. The same seed and configuration reproduce the random inputs; small differences in floating-point results or figure rendering may occur across MATLAB releases and platforms. A progress window reports the stages, elapsed time and estimated time remaining.

## What the code measures

The simulations start from a renewal at time zero. For the shifted discrete power law, gap probabilities are proportional to `(tau+q)^(-mu)`. In the matched-tail family, only the probabilities for waiting times below 32 are redistributed by default; their total probability is fixed and the tail is unchanged. Additional body boundaries of 16, 64 and 128 are tested in the deterministic analysis. The terminal incomplete waiting time contributes to the observation interval but is excluded from complete-gap statistics.

The diffusion-entropy estimator uses the displacement of a cumulative trajectory over a window (t,t+ell]. The four sampling methods are:

| Method | Window starts | Zero displacements |
| --- | --- | --- |
| A | All valid time indices | Retained |
| B | All valid time indices | Removed |
| C | Observed renewal events (excluding the initial renewal) | Retained |
| D | Observed renewal events (excluding the initial renewal) | Removed |

Methods 1–4 in the output are A–D for the counting trajectory. Methods 5–8 are the same four conventions for symmetric unit jumps. With symmetric jumps, zero displacement can also arise through cancellation. The events in these tests are known, so stripe-crossing detection is not performed.

Entropy and lag logarithms use base 10. The manuscript's primary fitted slope uses unique integer lags generated with geometric ratio 1.2 and nominal bounds 20–1000 (21 actual lags from 22 to 850). The mean of local slopes and the fractional-index regression are reported separately, since they need not agree with the primary-grid regression. The CSV files retain the actual lags and valid sample counts.

## Where to find the calculations

| Function | Purpose |
| --- | --- |
| `runStage3`, `runStage4` | Monte Carlo sampling, cutoff, matched-tail, record-length and diffusion-rule comparisons. |
| `generate_v3`, `generate_v4`, `drawGaps_v4` | Generate renewal events and complete waiting times. |
| `MDEAp_v3`, `MDEAp` | Calculate entropy, zero probabilities and local and fitted slope summaries. |
| `gapPMF`, `exactRenewal`, `responsePMF` | Waiting-time law, fresh and aged count distributions, and differentiation of count probabilities. |
| `runFinalChecks`, `runFitRobustness` | Analytical benchmarks, finite differences, sensitivity to body boundary and fitting grid, and short-record aging. |
| `runV7`, `renewalInverse` | Long-record pooled Method A entropy and FFT inversion of the renewal generating function. |
| `runV78` | Finite-grid and large-lag diagnostics, record-level uncertainty and entropy-bias controls. |
| `runAgingRefined79`, `runGeneral79`, `runCritical79` | Conditional-entropy and cumulative renewal-mass approximations, including the crossover at mu=2. |
| `collectManuscriptFigures` | Collect figures under their final manuscript names. |

## Output files

Each run writes a new directory and ZIP archive to the user's Downloads folder. The original output prefix is retained:

```text
DEA_Renewal_V79_full_<timestamp>_<master seed>/
DEA_Renewal_V79_full_<timestamp>_<master seed>.zip
```

Pilot runs have `pilot` in place of `full`. The historical V79 output prefix is retained so that the run directory names remain consistent with earlier results. Each run also saves a runnable copy of `DEA_Renewal.m` inside the results directory.

Start with **`ManuscriptFigures/`** for the paper: this folder contains the 24 generated manuscript figures, in PDF, JPEG, PNG and editable MATLAB FIG formats. The raster images are exported at 600 dpi. The included manifest maps their names to the original publication exports. The generated figures cover Fig. 1–8, Figs. S1–S11 and S13–S17. Fig. S12 is reproduced artwork from Mahmoodi et al., *Scientific Reports* **13**, 11433 (2023), doi:10.1038/s41598-023-38622-8; it is not generated by the code.

| Path | Contents |
| --- | --- |
| `master_seed.mat` | Master seed used for the run. |
| `sourceV3/`, `sourceV4/` | Job configurations, per-job seeds, Monte Carlo summaries, curves and diagnostics. |
| `theory.mat`, `theory_jobs.csv`, `theory_curves.csv` | Deterministic renewal calculations. |
| `theory_vs_MC.csv` | Theory–simulation comparisons at common lags. |
| `FinalChecks/` | Exact-count benchmarks, differential sensitivity, fitting robustness and short-record aging. |
| `V7Theory/` | Long-record pooled entropy, individual slopes and large-lag sign checks. |
| `V78Theory/` | Table II uncertainty, finite-mean theory, entropy bias and finite-grid diagnostics. |
| `AgingRefined/` | Refined Method A entropy, nonzero probability and conditional-count approximations. |
| `AgingGeneralization/` | Aging calculations across infinite- and finite-mean laws. |
| `AgingCriticalCrossover/` | Numerical transform inversion and crossover results near mu=2. |
| `Publication/Main/`, `Publication/Supplementary/` | All 28 publication/diagnostic figures under their internal names. |
| `Publication/Tables/` | Primary-grid sensitivity, contrasts, reversal counts, validation and lag list. |
| `ManuscriptFigures/figure_manifest.csv` | Mapping from internal figure names to the 24 paper figure names. |

The principal numerical checks are in `FinalChecks/benchmarks.csv`, `Publication/Tables/primary_sensitivity.csv` and `Publication/Tables/primary_theory_validation.csv`. For independent-record uncertainty, see `V78Theory/tableII_uncertainty.csv`. The aging prediction tables and slope comparisons are in the three aging folders. The final archive is created after the program checks the publication manifest and all four required figure formats.

Keep in mind that the entropy of the expected pooled histogram and the mean entropy of individual records are different quantities. The former bounds the latter by concavity, but the fitted slopes need not obey the same ordering. The large-lag correction and sign tests included in the diagnostic folders are checks of approximations rather than additional exact predictions.

## Citation and license

Please cite the accompanying manuscript when using the code or results. The author information is also provided in `CITATION.cff`. See the existing `LICENSE` file for the repository's MIT license.
