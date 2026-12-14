# Response heterogeneity: experiment guide

Run the commands from the repository root. For public data, follow
[data/README.md](../data/README.md). Use one device and output root throughout
each study. By default the new driver reads history under `results/` and
writes under `results/response_study/`; `--source` and `--output-dir`
override these roots.

## Fixed-capacity calibration, diagnostics and training

Run the calibration for Burgers and Darcy first (see the
[calibration protocol](ALPHA_RECALIBRATION.md)). The response study requires
the formal calibration records, even when the response study itself uses
`--smoke`. With a custom Darcy HDF5 location, pass `--data-path` to the
calibration script and keep the file available at that location.

1. `--stage geometry` verifies the calibration and evaluation pools,
   reconstructs the allocations and adds mean, energy, mean-plus-energy,
   five-component PCA, shuffled solution-bin labels and unstratified
   random controls. The reference pool alone determines feature scaling,
   the PCA basis and cluster centres. Absolute calibration errors are scored
   using the same full-field response distance for each partition rule.
2. `--stage probe` reads the frozen allocations, then measures initial
   gradient disagreement, its decomposition and the variance of five-step
   local Adam updates. In the diagnostic table, `method` determines the
   allocation; `basis` determines the labels used to decompose its
   gradient disagreement. Comparisons across allocation rules on a common
   physical basis use `basis=solution`.
3. `--stage train --reps 3` runs FedAvg on the selected input-bin,
   solution-bin and equal-capacity random allocations (ten clients with
   forty examples each). Training uses the original held-out allocation
   pools; separate data are used for validation and testing. The checkpoint
   with the lowest validation error is selected, with ties resolved in
   favour of the earlier round. The test scores at that checkpoint and at
   the final round are recorded separately. When multiple targets select
   identical allocations, their training is shared. The default
   `--reps 1` uses the first allocation repeat, not the full figure design.

Under `formal/fixed/{task}/`, see `by_target.csv`, `mae_paired.csv` and
`target_paired.csv` for calibration; the probe and training stages produce
detailed and paired result tables under the same task folder. Each
`--stage` can be limited to `--task burgers` or `--task darcy`. Add
`--smoke` to all three stages to use the first formal pool and run just
two training rounds. Smoke outputs go into a separate tree. Re-run the same
command to reuse completed outputs. Use a new output directory after
changing the protocol, runtime or source code.

## Historical controls and seven-task benchmark

Run the paired-input experiments before the historical decomposition:

```bash
python experiment_dual_darcy.py --stage all --device cuda:0
python experiment_fig2_fig3_bridge.py --stage all --device cuda:0
python experiment_fig3_fixed_alpha_bridge.py --stage all --device cuda:0
python experiment_response_study.py --stage history --device cuda:0
```

The two Burgers searches use the same pools. Their High/Low contrasts are
separate comparisons, not pooled repeats. See the
[original search](fig2_fig3_bridge.md) and
[fixed-rule search](fig3_fixed_alpha_bridge.md) for the matching criteria.
The Darcy control separates the joint scaling of permeability and source from
a change in source-family composition. Its archived test errors are from
the final checkpoint.

For the seven-task study, run [the checkpoint-selection workflow](BEST_VAL.md)
before `--stage seven`. That stage reconstructs the original partitions
from the data, training configuration and seeds, checks them against the
saved client counts and checkpoints, and reuses the recorded test scores.
Client capacity varies in this benchmark. Its solution distance is computed
using bin centroids rather than full-field distances.

## Reading the diagnostics

- `H_g = H_mix + H_res + H_cross`: the weighted squared gradient disagreement
  decomposes into a bin-composition term, a within-bin term and their signed
  cross term. The corresponding `V_*` values share a denominator: the
  weighted sum of squared local gradient norms, floored at 1e−12.
- Initial full-training-set gradients and five-step minibatch updates are
  separate measurements. A change in one need not imply a change in the other.
- Paired summaries average allocation repeats within each pool first and then
  form paired differences across pools. The full experiment uses five pools
  and pointwise 95% Student-t intervals. Columns ending in `_pp` are reported
  on a percentage-point scale when differenced.
