# Control-Theoretic Machine Unlearning for Aerial Vehicle Classification

Code, data lists and analysis plan accompanying the article

> Sinan Atıcı and Gurkan Tuna. *Control-Theoretic Machine Unlearning for Aerial Vehicle Classification:
> Signed Actuation and Constraint Semantics for Target-Specified Class Suppression.* (under review)

Repository: <https://github.com/SinanAtici97/control-theoretic-unlearning>  
Archived on Zenodo (concept DOI, resolves to the latest version; v1.0.0: second revision, v1.1.0: third revision): [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24869970.svg)](https://doi.org/10.5281/zenodo.24869970)

**Summary.** The article treats unlearning as a feedback-control problem: the forget accuracy is driven to a
user-specified target while a lower bound on the retain accuracy is kept. It shows that the structure of the
actuator (signed versus gated, one-directional actuation) and the semantics of the retention step (constraint
versus always-on) matter more than the choice of control law. The experiments use a three-class aerial vehicle
classifier (airplane, drone, helicopter), a subset-level and a class-level forgetting scenario, and three
target specifications (Conservative, Balanced, Aggressive). This repository contains the full experiment
pipeline, the analysis scripts that produce the tables and figures, and the file lists needed to reproduce the
data splits.

## Repository structure

| Path | Purpose |
|---|---|
| `split_dataset.py` | Stratified 70/15/15 train/val/test split of the raw images (seed 42). |
| `data_preparation.py`, `model_and_utils.py` | Dataset class, data loaders, training loop and the model definitions (`AerialVehicleCNNDisentangled`). |
| `train_and_save_model.py` | Trains the original (pre-unlearning) model and writes `saved_models/disentangled_model_best.pth`. |
| `run_revision.py` | Single entry point of all unlearning experiments (phases, resumable, optional job queue). |
| `r3_launch.py` | Thin launcher for `run_revision.py` (avoids heavy imports in spawned DataLoader workers on Windows). |
| `rev/config.py` | Central configuration (paths, targets, scenarios, seeds, monitoring split sizes). |
| `rev/data.py` | Image lists, scenario splits (forget / retain / monitoring / report), feature caches. |
| `rev/model_ops.py`, `rev/std_model.py` | Original-model loading, head state handling and reports; standard ResNet-18 variant. |
| `rev/controllers.py` | Closed-loop unlearners: gated PID, LV-inspired reference, signed variants and the other controllers. |
| `rev/baselines.py` | Fine-tuning, gradient ascent, NegGrad+, RandomLabel, SalUn, SSD and retraining from scratch. |
| `rev/gapso.py` | GA+PSO gain tuning. |
| `rev/metrics.py` | Control metrics. |
| `rev_eval.py` | Additional evaluations from saved models (membership inference, distance to the retrained model, calibration). |
| `rev_summarize.py`, `rev_process.py`, `rev_paper.py` | Summary tables, trajectory (process) metrics, paper figures and tables. |
| `rev_r2_analysis.py`, `rev_r2_neardup.py` | Supplementary analyses; near-duplicate screening. |
| `rev_r3_analysis.py`, `rev_r3_util.py` | Analyses of the independent-seed evaluation, pre-specified decision rules, duplicate checks, figures. |
| `rev_diag.py` | Diagnostics of the original model (writes `diag.txt`). |
| `rev_r4fid.py` | Third revision: replication of the fidelity analysis on seeds 52-61 (retrained references, target sweep, always-retain runs, analysis). |
| `rev_dupcheck.py` | Third revision: effect of the train-validation duplicates on checkpoint selection (original model and retrained references). |
| `data/` | File lists of the splits, per-seed forget/retain partitions, duplicate lists (see `data/README.md`). |
| `docs/analysis_plan.md` | Analysis plan of the second revision, written before the evaluation runs, with a change log. |
| `docs/analysis_plan_round3.md` | Analysis plan of the third revision (fidelity replication on seeds 52-61), written before the runs, with a change log. |
| `results/round3/` | Result summaries of the third-revision analyses (see `results/round3/README.md`). |

## Installation

Python 3.11 was used. A virtual environment is recommended.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**CUDA.** `requirements.txt` pins `torch` and `torchvision` without a CUDA tag. The experiments used the CUDA 12.1
builds (`torch 2.5.1+cu121`, `torchvision 0.20.1+cu121`). To get a GPU build, install PyTorch first from the
matching index and then the remaining requirements, for example:

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Without a GPU the code runs on the CPU, but the full experiments are impractically slow.
All commands below are run from the repository root (the paths `./aerial_data_split`, `./saved_models`
and `./rev_results` are relative to the working directory).

## Data

The images come from the public **Aerial vehicle detection dataset** (llpukojluct, 2022), Kaggle:
<https://www.kaggle.com/datasets/llpukojluct/aerial-vehicle-detection-dataset>
(20,302 RGB images, three classes). The images are not redistributed here; download them from Kaggle.

1. Put the raw images in `<base>/aerial_data/AIRPLANE`, `<base>/aerial_data/DRONE` and
   `<base>/aerial_data/HELICOPTER`.
2. Run `python split_dataset.py`. It splits every class 70/15/15 (seed 42) and writes
   `<base>/aerial_data_split/{train,val,test}/{airplane,drone,helicopter}/...`.

`<base>` is the directory of `split_dataset.py` by default and can be set with the environment variable
`AERIAL_BASE_DIR`. The resulting split has 14,210 / 3,044 / 3,048 images (train / val / test).
`split_dataset.py` shuffles the output of `os.listdir`, whose order is file-system dependent, so a re-run may
produce a different split. To use exactly the split of the article, copy the files named in
`data/splits/{train,val,test}.csv` (relative paths `split/class/file`) into that folder layout.
The per-seed forget/retain partitions of the experiments refer to positions in the sorted list of training
files and are checked against a fingerprint of that list (`data/README.md`).

Environment variables (all optional):

| Variable | Read in | Default | Meaning |
|---|---|---|---|
| `REV_DATA_ROOT` | `rev/config.py`, `train_and_save_model.py` | `./aerial_data_split` | Data root with `train/`, `val/`, `test/` subfolders. |
| `REV_MODEL_PATH` | `rev/config.py` | `./saved_models/disentangled_model_best.pth` | Original (pre-unlearning) model. |
| `REV_OUT` | `rev/config.py`, `rev_paper.py`, `rev_process.py`, `rev_summarize.py` | `./rev_results` | Output directory of the experiments and of the analyses other than `rev_r3_analysis.py`. |
| `NUM_WORKERS` | `rev/config.py`, `data_preparation.py` | 3 on Windows, 4 otherwise | DataLoader workers. |
| `AERIAL_BASE_DIR` | `split_dataset.py` | directory of the script | Base directory with `aerial_data/` (input) and `aerial_data_split/` (output). |
| `REV_NO_PRETRAINED` | `rev/model_ops.py`, `rev/std_model.py` | unset | If set, no pretrained backbone weights are downloaded (for smoke tests). |

`rev_r3_analysis.py` does not read `REV_OUT`; it takes the results directory from its `--out` option (default: `rev_results/` in the script directory).

## Training the original model

The original model is the disentangled-adapter model (`AerialVehicleCNNDisentangled`). The configuration used
for the article (see Section 3.2.3) is batch size 16, learning rate 5e-4, 8 epochs, 3 warm-up epochs, weight
decay 0.01, gradient-norm clipping 0.5, lambda_orth 1e-4, lambda_cont 1e-3:

```bash
python train_and_save_model.py
```

The best-validation checkpoint (epoch 6 in the article) is written to `saved_models/disentangled_model_best.pth`,
which is the default of `REV_MODEL_PATH`. Because the GPU kernels are not deterministic, a retrained model is close
to, but not bit-identical with, the checkpoint used in the article.

The checkpoint used in the article is included as `saved_models/disentangled_model_best.pth` (the default of `REV_MODEL_PATH`), so the unlearning experiments can be run without retraining.

## Reproducing the experiments

All unlearning experiments go through `run_revision.py --phase <phase>`. Each run is one JSON file below
`rev_results/runs/...`; finished runs are skipped on restart (`--force` redoes them). `--quick` runs a smoke test
(2 seeds, 40 iterations, outputs to `rev_results/quick`). Options are listed by `python run_revision.py --help`.

### Phases and their order

| Order | Phase | What it does | Paper |
|---|---|---|---|
| 1 | `prepare` | Feature cache, all (scenario, seed) splits, report of the original model | Sec. 3.2, 3.3.9 |
| 2 | `tune` | GA+PSO tuning of the gated-PID gains (and of the signed gain spaces) | Sec. 3.3.6 |
| 3 | `pilot` | K_P x learning-rate-scale feasibility grid (no GA+PSO), used to choose the fixed gains | Sec. 3.3.6 |
| 4 | `fixgains` | Writes the fixed gains of the proposed controller (`--fix-kp`, default 3; `--fix-lr`, default 2) to `tuning/*_signedc.json` | Sec. 3.3.6 |
| 5 | `main` | Gated PID, LV-inspired reference, gated bang-bang and the signed variants; subset and class x 3 targets x seeds 42-51 | Sec. 4.1-4.3 |
| 6 | `baselines` | FT, gradient ascent, NegGrad+, RandomLabel, SalUn, SSD (LR grid, per-target selection), 5 seeds | Sec. 4.6 |
| 7 | `retrain` | Retraining from scratch (subset, class, class_heli), 5 seeds | Sec. 4.6 |
| 8 | `ablations` | Balanced target, 5 seeds (open-loop NegGrad, bang-bang gate, Fisher mask / adaptive gains / layer-targeting ablations, LV variants) | Sec. 4.4 |
| 9 | `generalization` | class_heli (helicopter forgetting), PID/LV x 3 targets x 5 seeds | Sec. 4.5 |
| 10 | `sweep` | Target sweep (T_f grid; 2-D T_f x T_r grid on subset) | Sec. 4.5 |
| 11 | `std` | Transfer test on a standard ResNet-18 (scopes `fc`, `l4`) | Sec. 4.8 |
| 12 | `r2pilot`, `r2` | Pilot for `dual_ascent_c` / `adaptive_lr_c`; sign-restricted and feedback-optimization variants, 10 seeds | Sec. 4.9 |
| 13 | `r2std` | Class-wise retain-constraint test on the standard ResNet-18 (`l4` scope) | Sec. 4.8 |
| 14 | `r3pilot` | Pilot selection of method parameters (subset, Balanced, seeds 42-43) | Sec. 4.9-4.10 |
| 15 | `r3` | Independent-seed evaluation, 17 methods (+ `signed_p_c_sel`) x {subset, class} x 3 targets x seeds 52-61 | Sec. 4.9-4.10 |
| 16 | `r3fid` | Fidelity runs: class x 3 targets x seeds 42-46 x 8 methods (heads saved under `models/r3fid`) | Sec. 4.9-4.10 |
| 17 | `r3bridge` | `signed_p_c`, class, 3 targets, seeds 42-43 (bridge to the main runs) | Sec. 4.10 |

`--phase all` runs `prepare, tune, main, baselines, retrain, ablations, generalization` only. It does not run
`fixgains`, `sweep`, `std` or the `r2*`/`r3*` phases.

**Important:** `fixgains` must be run after `tune` and before `main`. Otherwise the signed controllers use the
GA+PSO gains written by `tune` instead of the fixed gains of the article. A typical start:

```bash
python run_revision.py --phase prepare
python run_revision.py --phase tune
python run_revision.py --phase fixgains          # after tune, before main
python run_revision.py --phase main
python run_revision.py --phase baselines
python run_revision.py --phase retrain
python run_revision.py --phase ablations
python run_revision.py --phase generalization
python run_revision.py --phase sweep
python run_revision.py --phase std
python run_revision.py --phase r2pilot
python run_revision.py --phase r2
python run_revision.py --phase r2std
```

The independent-seed evaluation is run in this order: `r3pilot` -> `r3` -> `r3fid` -> `r3bridge`
(on Windows use `r3_launch.py`, which takes the same arguments):

```bash
python r3_launch.py --phase r3pilot
python r3_launch.py --phase r3
python r3_launch.py --phase r3fid
python r3_launch.py --phase r3bridge
```

Useful options: `--scenarios`, `--targets`, `--seeds`, `--small-seeds`, `--r3-seeds`, `--r3-methods`,
`--max-iter`, `--tune-budget {full,small}`, `--mode {images,features}`, `--force`, `--quick`, `--verbose`.

### Parallel execution with the job queue

For the `r3*` phases, `--claim` creates an atomic `.claim` file per run, so that several processes started with
the same command share the work. `--claim-shuffle N` sets the seed of the job-order permutation (default: the
process id).

```bash
# start 3-4 times, e.g. in separate terminals
python r3_launch.py --phase r3 --claim
```

### Analysis commands

All analysis scripts read the saved runs and need no new training runs.

```bash
python rev_summarize.py            # summary tables T1-T8 + summary.md      -> rev_results/summary/
python rev_eval.py                 # membership inference, distance to retrain, calibration -> rev_results/eval/
python rev_process.py              # trajectory (process) metrics + figures -> rev_results/process/
python rev_paper.py                # paper figures and tables               -> rev_results/paper/{figs,tables}/
python rev_r2_neardup.py           # near-duplicate screening               -> rev_results/r2/neardup/
python rev_r2_analysis.py all      # runs indep, fidelity, mechanism, stdclass (not paperfigs) -> rev_results/r2/<subcommand>/
python rev_r2_analysis.py paperfigs  # Figure 11 (fidelity) and the seeds 42-51 tracking figure; run after 'fidelity' -> rev_results/r2/
python rev_r3_analysis.py all      # e7, e8, e8r3, bridge, tables, fid, figs, decide -> rev_results/r3/<subcommand>/
```

`rev_r3_analysis.py` subcommands: `tables` (main / paired / offset / superiority / seed-comparison tables),
`decide` (pre-specified decision rules; run `tables`, `bridge`, `e8r3` and `fid` first),
`fid` (fidelity to the retrained models), `e7` and `e7b` (duplicate sensitivity, within-split twins),
`e8` and `e8r3` (re-scoring of pilot grids), `bridge` (`r3bridge` against the main group), `figs`, and `all`
(runs `e7, e8, e8r3, bridge, tables, fid, figs, decide` in that order). `e7b` is not part of `all`
(`--group main` for the primary group of the first seed set, `--group r3` for the independent seeds).
`rev_paper.py` should be run after `rev_eval.py` (`rev_paper.py` reads its output).

### Paper elements and the commands that produce them

The mapping below is by script and output file name; the output files do not carry the manuscript table
numbers. Tables of a section that are not listed are produced by the scripts named for that section.

| Paper element | Command | Output |
|---|---|---|
| Figures 3-10 (Sec. 4.2-4.6) | `rev_paper.py` | `rev_results/paper/figs/` (`fig1_gated_anatomy` ... `fig8_pareto`, in this order) |
| Main, paired, ablation, baseline, fidelity, per-class and sweep tables (Sec. 4.1-4.6) | `rev_paper.py`, `rev_summarize.py` | `rev_results/paper/tables/` (`tab_main`, `tab_paired`, `tab_ablations`, `tab_baselines`, `tab_fidelity`, `tab_perclass`, `tab_sweep`); `rev_results/summary/` |
| Process metrics (reach time, undershoot, bias, ripple) | `rev_process.py` | `rev_results/process/` |
| Membership inference, model health (Sec. 4.7) | `rev_eval.py` | `rev_results/eval/` |
| Fidelity to the retrained model (Sec. 4.6) | `rev_r2_analysis.py fidelity` (also `rev_eval.py` and `rev_paper.py`, which write the per-model distances and `tab_fidelity.csv`) | `rev_results/r2/fidelity/` (`fidelity_summary.csv`, `fidelity.md`); `rev_results/eval/`; `rev_results/paper/tables/tab_fidelity.csv` |
| Fidelity figure (Figure 11, Sec. 4.6) and seeds 42-51 tracking figure | `rev_r2_analysis.py paperfigs` | `rev_results/r2/fidelity/fig_fidelity_paper`, `rev_results/r2/fig_r2_tracking` |
| Standard ResNet-18 (Sec. 4.8) | `run_revision.py --phase std` / `r2std`, then `rev_r2_analysis.py stdclass` | `rev_results/r2/stdclass/` |
| Independent seeds 52-61, paired tests, offset and superiority rules (Sec. 4.9-4.10, Tables A4-A5) | `rev_r3_analysis.py tables`, `decide` | `rev_results/r3/tables/` (`tab_r3_main.csv`, `tab_r3_paired.csv`, `tab_r3_offset.csv`, ...), `rev_results/r3/decisions.md` |
| Bridge runs (Sec. 4.10) | `rev_r3_analysis.py bridge` | `rev_results/r3/bridge/` |
| Fidelity of the r3 methods | `rev_r3_analysis.py fid` | `rev_results/r3/fid/` |
| Tracking and momentum-reset figures (Sec. 4.9) | `rev_r3_analysis.py figs` | `rev_results/r3/figs/` (`fig_r3_tracking`, `fig_r3_tracking_all`, `fig_r3_momentum`) |
| Duplicate and near-duplicate analysis (Sec. 4.10) | `rev_r2_neardup.py`, `rev_r3_analysis.py e7`, `e7b` | `rev_results/r2/neardup/`, `rev_results/r3/e7/` |
| Fidelity replication on seeds 52-61 (Sec. 4.6, third revision) | `rev_r4fid.py setup`, `run`, `eval`, `analyze` (see below) | `rev_results/r4fid/` (`fid.md`, `fid_deviation_overall.csv`, ...); released summaries in `results/round3/` |
| Duplicates and checkpoint selection (Sec. 4.10, third revision) | `rev_dupcheck.py` | `rev_results/r4dup/` (`dupcheck.json`, `dupcheck.md`) |

The lists in `data/duplicates/` are the inputs and results of the duplicate analysis in Section 4.10.
Figures 1-2 (data and training curves of the original model) are not produced by these scripts.

### Third-revision analyses

The fidelity replication on seeds 52-61 follows [`docs/analysis_plan_round3.md`](docs/analysis_plan_round3.md). It reads the
class-level models of the `r3` phase and writes everything to `rev_results/r4fid/` (existing results are not overwritten):

```bash
python rev_r4fid.py setup       # copies of splits, tuning files and feature cache
python rev_r4fid.py run         # retrained references 52-61, always-retain runs, target sweep (resumable)
python rev_r4fid.py eval        # fid_raw.csv
python rev_r4fid.py analyze     # deviations from the sweep curve, decision rule, fid.md
python rev_r4fid.py sanity      # same analysis code on seeds 42-46, compared with rev_results/r3/fid/
python rev_dupcheck.py          # duplicates and checkpoint selection -> rev_results/r4dup/
```

The retrained reference of seed 57 collapsed numerically in the first run and was retrained once (change log of the plan);
the amended primary analysis used `R4FID_OUT=rev_results/r4fid/amend_s57` and `R4FID_RUNSEEDS=57`. Set
`PYTHONIOENCODING=utf-8` on Windows, because some console messages contain non-ASCII characters.

## Computation time and hardware

The experiments were run on a laptop with an NVIDIA GeForce RTX 4050 Laptop GPU. A single closed-loop run
(200 iterations) takes roughly 15-25 s. The independent-seed evaluation (`r3`) consists of 1,080 runs. The planning
estimate before the runs, 7-8 hours, assumed sequential execution (22-25 s per run). The evaluation runs
(1,080 + 120 runs) were completed in about 3.5 hours of wall-clock time with 4 parallel worker processes
(job queue, `--claim`). These figures are approximate and depend on the hardware and on the number of parallel processes.
GA+PSO tuning, the baseline search and retraining add to the total.

## Reproducibility note

The augmentation stream of a run is fully determined by its seed only in the `r3*` phases (`r3pilot`, `r3`,
`r3fid`, `r3bridge`): there the DataLoader workers are re-seeded and each run uses a fresh context. All other
phases (main, baselines, ablations, sweep, generalization, ...) use the earlier loader behaviour with persistent
workers, as in the manuscript, and their augmentation stream is not fully determined by the seed. Deterministic GPU kernels were not enforced (no `use_deterministic_algorithms`,
no `CUBLAS_WORKSPACE_CONFIG`). Because the closed loop can turn small rounding differences into a different
sequence of actions, a repeated run reproduces the original results statistically, not bit for bit.
Runs of seeds 42-51 were made before the worker re-seeding was introduced (Section 4.10).

On rare occasions the GPU raised a CUDA error ("illegal memory access"). `run_revision.py` then ends the process
immediately with exit code 3 and writes no JSON for the run; with the job queue, the unfinished run is picked up
again when the process is restarted. In the reported runs, runs interrupted by a sporadic GPU error, together with the two runs completed by the same process before each error, were repeated (16 runs; see `docs/analysis_plan.md`). A simple restart loop is therefore sufficient, for example:

```bash
# bash; restart a worker whenever it exits with code 3
until python r3_launch.py --phase r3 --claim; rc=$?; [ $rc -ne 3 ]; do :; done
```

## Analysis plan

The rules for the evaluation runs, including the change log, are in
[`docs/analysis_plan.md`](docs/analysis_plan.md). The plan was written before the evaluation runs.
The plan of the third-revision fidelity replication, with its change log, is in
[`docs/analysis_plan_round3.md`](docs/analysis_plan_round3.md); it was also written before the runs.

## Citation and license

If you use this code, please cite the accompanying article; see [`CITATION.cff`](CITATION.cff).
The code is released under the MIT License ([`LICENSE`](LICENSE)). The image data are not part of this
repository; follow the terms of the Kaggle dataset.
