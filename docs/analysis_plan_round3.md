# Analysis plan of the third revision: replication of the fidelity analysis on independent seeds (fixed before the runs)

> English version of the pre-registration written for the third review round. The plan was written on 2026-12-12 before the runs; the reporting rules were not changed after the results were seen. The one change, made after the runs, is logged in the change log at the end with its justification.

## Purpose
In the third review round, Reviewer 1 (point 3) noted that the fidelity analysis rests on a limited set of seeds (42–46) that overlaps with the gain-selection seeds (42–43). This analysis repeats it on seeds 52–61, which were not used for any selection.

## Design (everything not stated here is as in the second-revision plan, `docs/analysis_plan.md`)
- Scenario: class (the drone class is forgotten); seeds 52–61. The corrected environment is used, in which the augmentation stream is fully determined by the seed.
- Retrained references: one per seed 52–61, from `rev/baselines.retrain`, with the same procedure as the references of seeds 42–46 (8 epochs, best validation accuracy on the retained classes).
- Unlearned models: the existing r3 class-level models (`signed_p_c`, `signed_p_c_mr`, `signed_p_c_pos`, `pi_lag_c`, `rprop_c`, `signed_dual_c`, `pid`; three targets). New runs:
  - a target sweep of `signed_p_c` (T_f ∈ {0.05, 0.10, 0.20, …, 0.90}, T_r = 0.6), on the same grid as the sweep for seeds 42–46;
  - `signed_p_always` (three targets).
- Metrics, all on the forget set:
  - agreement with the retrained model and Jensen–Shannon divergence;
  - conditional agreement, i.e. agreement / (1 − fraction of drone predictions);
  - airplane share of the suppressed images;
  - retrain–retrain agreement over seed pairs.
- Deviation from the curve:
  - The curve is built from the new sweep (seeds 52–61). Each run is compared with the curve by linear interpolation at its report-set forget accuracy.
  - Runs outside the range of the curve are excluded.
  - The deviation is averaged over seeds within each target, then over the three targets. This is the same definition as in the second revision.

## Decision rule (fixed in advance; the same as rules 10/11a of the second revision)
- If the mean signed deviation of `pid` is positive: the gap is attributed to the retention schedule if the deviation of `signed_p_always` is greater than 0.5 × the deviation of `pid`. Otherwise no such attribution is made and the result is reported as inconclusive.
- If the deviation of `pid` is ≤ 0, there is no gap to explain, and this is reported.
- Additional descriptive criterion: schemes with constraint-semantic retention that hold the target should have |deviation from the curve| ≤ 0.01.

## Reporting
- The results are reported whatever their direction. The results for seeds 42–46 stay in the text, and those for seeds 52–61 are added beside them.
- The pre-specified quantities are the gap of about 0.03, the conditional agreement of 66–69%, the airplane shares of 71%/41% and the ceiling of 0.817. If any of them differs on seeds 52–61, both seed sets are reported, and the statements in the abstract and conclusions are updated accordingly.
- Outputs are written to `rev_results/r4fid/`; existing result folders are not overwritten.

## Change log

### Change 1 (2026-12-12, after the runs; written before the result of the seed-57 retraining was seen)
- **Justification.** The retrained reference of seed 57 collapsed numerically.
  - In epoch 1 its BatchNorm running statistics became NaN/inf, and its logits were NaN.
  - Its validation accuracy was 0.604 in every epoch, which is a constant single-class prediction. Its retain accuracy was 0.604, against 0.977–0.991 for the other nine references.
  - The argmax of NaN logits is not a model prediction, so the plan's condition of "a retrained reference trained with the same procedure as for seeds 42–46" was not met for this seed.
  - The change was made because of this technical failure, not on the basis of the results. The decision rule gives the same outcome either way: with all seeds, +0.0208 > +0.0146; without seed 57, +0.0353 > +0.0181.
- **Rule.** The seed-57 retraining is run once more with the same procedure, and its outputs go to a separate folder; existing outputs are not overwritten.
  - If it yields a model with finite outputs and a retain accuracy at the level of the other references (≥ 0.95), the primary analysis uses ten seeds with this reference.
  - If it collapses again, seed 57 is excluded from the primary analysis, which then uses nine seeds.
  - In either case, the as-run ten-seed result with the collapsed reference is reported in the repository, and the failure is stated in the text.
- **Outcome.** The seed-57 retraining was valid: finite outputs, retain accuracy 0.987, accuracy 0.985 on the other test classes.
  - The primary analysis uses ten seeds with this reference: `rev_results/r4fid/amend_s57/`, released as `results/round3/fidelity_seeds52-61/`.
  - The as-run result is `results/round3/fidelity_seeds52-61_as_run/`, and the sensitivity analysis without seed 57 is `results/round3/fidelity_seeds52-61_excl57/`.
  - The decision rule gave the same outcome in all three cases.
