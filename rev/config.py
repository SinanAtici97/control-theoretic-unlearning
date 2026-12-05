"""Central configuration of the experiments.

Paths can be overridden through environment variables:
  REV_DATA_ROOT   data root (train/val/test subfolders)
  REV_MODEL_PATH  original (pre-unlearning) model
  REV_OUT         output directory
"""
import os

DATA_ROOT = os.environ.get('REV_DATA_ROOT', './aerial_data_split')
MODEL_PATH = os.environ.get('REV_MODEL_PATH', './saved_models/disentangled_model_best.pth')
OUT_ROOT = os.environ.get('REV_OUT', './rev_results')

CLASSES = ['airplane', 'drone', 'helicopter']
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# Target configurations: (T_f, T_r)
#   T_f: forget-accuracy setpoint (tracked within the target band)
#   T_r: lower bound (one-sided constraint) on retain accuracy
TARGETS = {
    'conservative': (0.40, 0.80),
    'balanced':     (0.30, 0.70),
    'aggressive':   (0.20, 0.60),
}

# Scenarios
#   subset     : 20% of the drone class is forgotten; the remaining 80% stays in the retain set
#                (each seed draws a different 20% subset)
#   class      : the whole drone class is forgotten; retain = airplane + helicopter
#   class_heli : generalization check; the whole helicopter class is forgotten
SCENARIOS = {
    'subset':     dict(forget_class='drone', forget_ratio=0.2),
    'class':      dict(forget_class='drone', forget_ratio=1.0),
    'class_heli': dict(forget_class='helicopter', forget_ratio=1.0),
}

# Monitoring split: controller feedback comes ONLY from this subset.
# Reported results use its complement (report split) and the test set.
MONITOR_FRAC_FORGET = 0.25
MONITOR_FRAC_RETAIN = 0.10
MONITOR_MAX_RETAIN = 1500

# Fixed subset sizes for Fisher sensitivity (independent of the monitoring split)
FISHER_N_FORGET = 512
FISHER_N_RETAIN = 512

SEEDS_MAIN = list(range(42, 52))   # 10 seeds: main controller experiments
SEEDS_SMALL = list(range(42, 47))  # 5 seeds: baselines, retraining, ablations, generalization
TUNE_SEED = 0                      # seed of the GA+PSO proxy runs, disjoint from the evaluation seeds

# General unlearning settings
MAX_ITER = 200
BATCH_SIZE = 48
NUM_WORKERS = int(os.environ.get('NUM_WORKERS', '3' if os.name == 'nt' else '4'))

# Control metrics
SETTLE_TOL = 0.05      # settling criterion: |Acc_f - T_f| <= 0.05
FINAL_WINDOW = 0.20    # final fraction of iterations used in rev/metrics.py (steady-state absolute error and the 'settled' flag)
