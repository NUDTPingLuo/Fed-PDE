# Fed-PDE

Code and recorded results for *Physical response heterogeneity and learning
dynamics in federated PDE modelling*. The experiments study how the PDE
solutions distributed among clients relate to local training updates and
prediction error. They use solution-space Dirichlet partitioning and FedAvg
on controlled and public PDE datasets.

## Set up

From the repository root, install the dependencies in a Python environment
with a PyTorch build appropriate for your CPU or GPU:

```bash
python -m pip install -r requirements.txt
```

The included solvers generate the controlled data. See [data/README.md](data/README.md)
for the sources and local paths of the public datasets.

## Redraw the four main figures

Extract the manuscript's companion Source Data into `source_data/` so that
`source_data/Figure_1/` through `source_data/Figure_4/` are directly visible.
To read from a different directory, set the `FED_PDE_SOURCE_DATA` environment
variable to the directory containing those four folders.

```bash
python plot_figures_1_2.py
python plot_figures_3_4.py
```

The scripts write `fig1.pdf` through `fig4.pdf` to `output/main_figures/`.
They read the supplied figure tables and arrays; they do not train models.
The archival benchmark outputs bundled in `results/` are not a substitute
for the manuscript Source Data.

## Run the manuscript experiments

**Fig. 1 — Input, response and local updates.** Generate the input-matched
Darcy partitions and the dual-input Darcy controls. The rank diagnostics
compare input and response representations with five-step update disagreement.

```bash
python geometry_main.py --match-input --task darcy --stage partition --candidates 1536 --exact-pairs 1200000 --input-mean-tol 0.01 --input-profile-tol 0.03 --output-dir results/input_matched_geometry_pool1536_v3
python experiment_dual_darcy.py --stage all --device cuda:0
python experiment_c3.py --task burgers --stage all --device cuda:0
python experiment_c3.py --task darcy --stage all --device cuda:0
python experiment_c3_spatial.py --task burgers
python experiment_c3_spatial.py --task darcy
python prepare_fig1_fields.py
```

The field extraction reads the low-viscosity Burgers runs under
`results/ablation_viscosity/burgers/`. See the
[experiment guide](docs/response_study.md) for further prerequisites.

**Figs. 2–3 — Calibrate on independent pools, then train on the frozen
held-out allocations.**

```bash
python experiment_alpha_recalibration.py --task burgers
python experiment_alpha_recalibration.py --task darcy
python experiment_response_study.py --stage geometry --device cpu
python prepare_fig2_fields.py
python experiment_response_study.py --stage probe --device cuda:0
python experiment_response_study.py --stage train --reps 3 --device cuda:0
```

**Fig. 4 — Seven-task benchmark.** Train the validation-selected runs, then
measure the gradient components and update disagreement on the same
reconstructed client partitions.

```bash
python best_val_main.py --task all --dry-run
python best_val_main.py --task all --device cuda:0
python experiment_response_study.py --stage seven --device cuda:0
```

The [experiment guide](docs/response_study.md) also lists the input-matched
Burgers and historical controls. It explains the output tables, the
first-round gradient decomposition and how to use the smoke mode.
The full runs use 1,000 communication rounds for checkpoint evaluation.
Substitute `--device cpu` if needed; CPU training can take substantially longer.

## Supplementary experiments and checks

```bash
python main.py --study all --device cuda:0
python real_world_main.py --task all --device cuda:0
python sb_cfo_main.py --task all --device cuda:0
python tools/audit_manuscript.py
python plot_paper_figures.py
python plot_sb_cfo_figures.py
python -m unittest discover -s tests
python tools/check_adam_theory.py
python tools/check_notation_geometry.py
```

Training configurations are in `config/`. See [results/README.md](results/README.md)
for the bundled results and checksums. The original supplementary runs and
the newer fixed-capacity and validation-selected studies use different output
directories.

## License and citation

The source code is licensed under the [MIT License](LICENSE).
See [CITATION.cff](CITATION.cff) for software authorship. Third-party datasets
and dependencies retain their own licenses.
