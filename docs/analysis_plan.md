# Analysis plan of the second revision (fixed before the evaluation runs)

> This plan was written before the evaluation runs of the second revision (seeds 52–61); changes are logged in Section 5.

Date: 2026-12-04 (night). Purpose: option B of the internal status analysis. This file was written BEFORE the runs; the reporting rules will not be changed after the results have been seen. If a change becomes necessary, it is added to the "Change log" below together with its justification.

## 1. Principles
- The main method (signed_p_c: K_P=3, LR scale 2, constraint-semantic retain, Fisher mask, layer targeting) is **not changed**.
- Existing result groups (main, r2, ...) are not deleted or overwritten. New runs are written to the `r3*` groups.
- All new runs are made in **a single environment**: the augmentation stream is fully determined by the seed (fix of the worker RNG reseeding), and every run uses a fresh context. Comparisons are made only among runs within r3.
- Evaluation seeds are **52-61** (not used in any selection). Pilot selections use seeds **42-43**, the subset scenario and the Balanced target. Fidelity runs use seeds **42-46** (retrain models exist only for these seeds). *(Note added in the third revision: the fidelity analysis was later repeated on seeds 52-61 with new retrained references; see `docs/analysis_plan_round3.md`.)*
- The selection rule is the same for everyone: min(ss_abs + ss_std + 0.5·undershoot + not_reached_fraction).

## 2. Methods (r3)
| Code | Definition | Setting |
|---|---|---|
| signed_p_c | Proposed (unchanged) | existing |
| signed_bang_bang_c | Signed bang-bang, constraint retain | existing |
| pid | Gated PID (GA+PSO gains) | existing |
| bang_bang_hi, bang_bang | Gated bang-bang (1.8 and 1.0) | existing |
| signed_p_c_pos | Negative actuation switched off | existing |
| dual_ascent_c | One-directional dual ascent, λ∈[0,b_max] (inequality form in the literature) | α=0.1 (r2 pilot) |
| adaptive_lr_c | Gated LR adaptation (our construction) | γ re-piloted: {0.001, 0.003, 0.01, 0.03} |
| **signed_dual_c** | Equality-form dual ascent: b=λ, λ⁺=clip(λ+α e_f, −b_max, b_max), λ(0)=0 (the projection acts as anti-windup) | α pilot: {0.03, 0.1, 0.3, 1} |
| **pi_lag_c** | Signed PI-Lagrangian (signed/equality version of Stooke 2020): b=clip(K_P e_f + K_I I_f, ±b_max), conditional integration | (K_P, K_I) pilot: {1.5, 3, 6} × {0.03, 0.1, 0.3} |
| **pi_lag_pos_c** | One-directional PI-Lagrangian (faithful to Stooke, λ≥0): b=max(0, ·) | same grid, separate pilot |
| **rprop_c** | Sign-based adaptive step (Rprop type): b=sign(e_f), forget LR multiplier ν: same sign ×1.2, sign change ×0.5, ν∈[0.1, 10] | standard values, no pilot |
| ***_mr** | Momentum-reset ablation: if the sign of b differs from the previous non-zero b, the forget optimizer state is reset. signed_p_c_mr, signed_bang_bang_c_mr, signed_dual_c_mr, pi_lag_c_mr, rprop_c_mr | settings of the respective method |
| signed_p_always | E6: same gain/LR as signed_p_c, only the retain step is applied at every iteration | — |

All methods use the same operators, Fisher masks, parameter scope, target-dependent LR rule, LR scale 2, b_max=1.8, constraint-semantic retain (except signed_p_always and pid/bang_bang), and restart safety.

## 3. Experiments
| ID | What | Runs |
|---|---|---|
| P | Pilots (signed_dual α; pi_lag and pi_lag_pos 3×3; adaptive_lr γ) | ~52 |
| E-main | All methods (17), two scenarios × three targets × seeds 52-61 | 1020 |
| E-fid | class, three targets, seeds 42-46: signed_p_c, signed_p_always, signed_dual_c, pi_lag_c, rprop_c, signed_p_c_mr | 90 |
| E7 | Sensitivity to duplicate definitions + within-split duplicates (existing data; no runs) | 0 |
| E8 | The old pilot grid of signed_p_c is re-evaluated with the common rule (existing data; no runs) | 0 |

## 4. Reporting rules (independent of the results)
1. All methods and metrics of E-main are reported: forget acc., retain acc., test acc. (forget class / other classes), |a_f−T_f|, spec met (F), retain constraint met, bias, ripple, t_reach, M_u, relearning steps and relearning mass Σ|b⁻|/Σb⁺. Those that do not fit in the main text go to the appendix; no method is removed after the results have been seen.
2. Primary paired tests (Wilcoxon, Holm 7-metric families, n=10, seeds 52-61): signed_p_c against each alternative; also the four main comparisons of the paper (signed_p_c–signed_bang_bang_c, signed_p_c–pid, pid–bang_bang_hi, pid–bang_bang). Momentum ablation: X against X_mr.
3. **Pre-announced adaptation of the claim:** If any signed alternative removes the offset (in the class scenario, |bias| ≤ 0.005 and spec met ≥ 0.9, at all three targets), the claim of the paper is written as "any law with signed actuation removes the offset; one-directional ones cannot"; claims specific to the proportional law are restricted to the metrics that were tested (ripple, reach, undershoot). If an alternative significantly outperforms Signed P on a metric, this is stated explicitly in the text.
4. The momentum ablation does not change the main method; it is reported as a mechanism finding and an implementation recommendation. The undershoot narrative is corrected whatever the outcome.
5. E-fid: the fidelity difference between constraint semantics and retain at every iteration is reported at the three targets (deviation from the paired curve). The difference is reported whichever direction it takes.
6. The results of seeds 42-51 (Tables 7-14) are retained; seeds 52-61 are reported as an independent replication. If the two conflict, both are reported.
7. The E8 result is reported whatever it is (whether or not the common rule selects K_P=3/scale 2).

## 5. Change log

### Change 1 (before the runs started; following an internal review of the analysis plan)
The following replace or extend the items above:
1. **rprop_c:** amplitude b = b_max·sign(e_f) (consistent with signed bang-bang); no step if e_f = 0; sign changes are counted relative to the last non-zero sign. Pilot over ν(0) ∈ {0.3, 1, 3} (common rule).
2. **dual_ascent_c:** α is re-piloted in the r3 environment with the same grid ({0.03, 0.1, 0.3, 1}) (the r2 selection is not used).
3. **LR scale:** the LR scale {1, 2, 4} is added to the pilot grids of signed_dual_c and pi_lag_c (signed_dual: 4×3; pi_lag: 9×3 cells).
4. **Own selection for Signed P (in place of/in addition to E8):** the grid K_P ∈ {1.5, 3, 6} × LR scale ∈ {1, 2, 4} is re-run in r3 with the common rule. If the common rule selects a cell other than K_P=3 / scale 2, it is added to E-main as `signed_p_c_sel` and both are reported; the main method remains signed_p_c. E8 (with the old data) is reported separately.
5. **Bridge:** signed_p_c, class, three targets, seeds 42-43 is run in the r3 environment and compared with the old main results (effect of the environment difference). In the text, 52-61 is described as an "independent replication in the corrected environment".
6. **Additions to E-fid:** pid, signed_p_c_pos; also the retrain–retrain agreement ceiling (pairs of the 5 retrain models; no runs needed).
7. **Additional metrics:** mean |e| after reach (IAE), maximum deviation after reach, t_s and the fraction of runs that settled.
8. **In place of Rule 3 (offset and proportional law):**
   - Offset criterion in the class scenario, at all three targets, with the seed mean: |ss_bias| ≤ 0.005 on the tracking trajectory AND spec met (F) ≥ 0.9 on the report split.
   - The statement "the proportional law is superior" is written for a metric only if signed_p_c is better on that metric than ALL signed alternatives (signed_bang_bang_c, signed_dual_c, pi_lag_c, rprop_c and their _mr versions; signed_p_c_sel if present) with p_Holm < 0.05 in the primary family; otherwise "at least as good as at least one of the alternatives" is stated and the summary is adapted accordingly.
9. **Momentum decision:** if signed_p_c_mr significantly outperforms signed_p_c in undershoot, the summary and conclusion give the mechanism together with the _mr values and the statement "cost 0.11–0.13" is removed; if it does not, the mechanism is still explained.
10. **Fidelity decision (E-fid):** if the deviation of signed_p_always from the curve exceeds half of the deviation of pid, the difference is attributed to the retention schedule (constraint semantics); if it does not, this attribution is not made and the cause of the fidelity difference is stated as "unclear".
11. **Priority and families:** for the new comparisons 52-61 is primary and 42-51 secondary. The Holm 7-metric families are separate for each comparison × scenario × target; no additional correction is applied across methods; this is stated explicitly in the text.
12. **Justification of the pilot scenario** (subset/Balanced, seeds 42-43 for everyone) is given in one sentence in the text.

### Change 2 (before the runs started; following the technical check of an internal code review)
1. **pi_lag_pos_c, made faithful to Stooke:** the integrator is projected onto the non-negative values (I ← max(0, I + e_f)), output λ = max(0, K_P·e_f + K_I·I) (clipped to b_max).
2. **signed_dual_c text:** written as "the ±b_max clipping bounds the accumulation; it does not prevent the overshoot caused by the phase lag of a pure I law" (the claim that the projection is anti-windup is removed).
3. **pi_lag_c:** if the pilot selects the smallest value of K_I, the report states that it is very close to signed_p_c.
4. **rprop_c:** the difference from iRprop⁻ is stated (the step is not skipped on a sign change; a half step is taken).
5. **_mr:** the number of resets is recorded and reported; the rule that no step is taken when b=0 is kept in the pos variants.
6. **Number of methods:** E-main has 17 methods; signed_p_always only in E-fid. pid and the bang_bangs use their own GA+PSO LR scales (exception to LR scale 2).
7. **Restart safety** also applies to the new controllers (added to the list of controllers under the restart condition).
8. **Relearning mass:** in addition to Σ|b⁻|/Σb⁺, a version with the LR multiplier, Σ|b⁻|·ν (adaptive_lr, rprop).
9. **Determinism:** cudnn.deterministic=True, benchmark=False; before the runs, it is verified that the same run is bit-identical when run twice; when the DataLoader is rebuilt, the old workers are shut down (memory leak).
10. **Fidelity outputs** are written under `rev_results/r3/fid/`; the existing `rev_results/r2/fidelity/` is not overwritten. Method for the deviation from the curve: seed mean of signed_p_c in the old sweep group (agreement and JS, forget set), linear interpolation at the report forget accuracy; runs outside the curve range (0.052–0.896) are flagged/excluded; in addition, the seed-paired difference to signed_p_c within r3 is reported.

### Change 3 (during the pilot, with only 3 signed_p_c pilot runs completed)
- A code review found that, in pi_lag_c and pi_lag_pos_c, K_I was always overwritten to 0 because of a configuration-merge bug (the two methods effectively turned into signed_p_c / signed_p_c_pos). The pilot was stopped, the bug was fixed, an assert was added that checks that the selected parameters actually reach the configuration, and the pilot was restarted from where it had stopped. The 3 completed runs are signed_p_c cells that are not affected by this bug and were kept because they were run in the deterministic environment.
- In pi_lag_pos_c, the integrator is additionally stopped at the upper saturation (λ = b_max and e_f > 0) by conditional integration (in addition to the I≥0 projection); this is symmetric to the anti-windup in the signed pi_lag_c.

11a. **Clarification of the E-fid decision criterion:** "deviation" = the signed deviation of the agreement on the forget set from the sweep curve, averaged over the three targets; JS is reported as secondary. The rule is applied only if the mean signed deviation of pid is positive (pid is above the curve); the comparison is literal (signed_p_always > 0.5 × pid). If the deviation of pid is ≤ 0, there is no difference to explain and this is reported.
11. **Duration:** the realistic estimate is 22–25 s/run, ~7–8 hours; thanks to the resume mechanism the runs can be made in pieces. The computer is kept from going to sleep during the runs.

### Change 4 (operational; 2026-12-05 morning, before the evaluation runs; no change to methods or rules)
- A second implementation bug was found in the pilot and fixed: the pilot runs tried to read the selected parameters from a tuning file that the pilot had not yet written (the pilots of signed_dual_c, pi_lag_c, pi_lag_pos_c, dual_ascent_c, adaptive_lr_c and rprop_c failed without running at all). The pilot now takes the base gains from the signedc setting; the cell parameters are written on top.
- For speed, the runs are executed in 3 parallel processes with seed-disjoint partitions (this does not affect the results, since every run is fully determined by its own seed).
- A rare CUDA error ("illegal memory access") in one pi_lag_c pilot process corrupted the process; 27 runs failed (no JSON left). That process had written the pi_lag_c selection with incomplete data (28/54); these 6 tuning files were moved to `rev_results/r3/pilot/partial_pi_lag_1019/`, and the selection was redone after the pilot was completed 54/54. A safeguard was added: no tuning is written with incomplete pilot data; a process with an error ends with rc=1 and is retried.
- Pilot selections (subset/Balanced, seeds 42-43, all complete): signed_p_c K_P=3/scale 1 (→ signed_p_c_sel in E-main); pi_lag_c K_P=6, K_I=0.03 (the smallest K_I of the grid → per Change 2.3 the note "close to signed_p_c" will appear in the report), scale 1.
- 12:17: The chain was switched to job-queue mode (4 workers, atomic claim; `--claim`). The speed-up (rev/data.py: lazy DataLoader construction, parallel rebuild of the two loaders; the r3_launch.py launcher) passed an acceptance test: two completed real r3 runs were re-run with the new code; the head state (33 tensors) and the final metrics were identical. In one trial a difference of ~8e-5 was seen in one intermediate report evaluation, and not in two repetitions; the model weights were identical (numerical volatility of the GPU evaluation; it does not affect the training trajectory). The number of workers and the augmentation stream were not changed.
- 13:05: The rare CUDA "illegal memory access" error was seen 4 times in ~30 min in the 4-worker setup (always in the backbone forward pass, while the image was being transferred to the GPU; no code-bug finding in the single-process code). A process that gets the error now exits immediately (rc=3; the run leaves no JSON, the claim is released) and the chain restarts it without limit. As a safeguard against silent corruption: after the runs have finished, randomly selected r3/r3fid runs will be re-run in a single process and compared bit for bit with the recorded JSON/head state (determinism check); a run that differs is re-run and reported.
- Numbering: if the paired fidelity table were placed in Section 4.6, the automatic table numbering would shift the following tables (Tables 12–13); it is therefore placed in the Appendix (Table A6). Figure 11 (4.6) is safe: in the manuscript version of that time there was no figure after Section 4.6.
- 14:45: A dry run of the determinism check showed that repeating the same run with the same code under load does not give a bit-identical result (cuBLAS; `use_deterministic_algorithms`/`CUBLAS_WORKSPACE_CONFIG` are not set; the closed loop can turn small rounding differences into a different action sequence). The augmentation stream is determined by the seed; reproducibility is statistical. The text and the cover letter were corrected accordingly (the claim "exactly reproducible" was removed). The bit-level check therefore cannot distinguish silent corruption; instead, the last 2 runs finished by the same process immediately before each CUDA error (5 errors × 2 = 10 runs) were moved to `rev_results/r3/quarantine_cuda/` and will be re-run in the final full pass. (The pilot runs before the 10:19 error during the pilot were not re-run because the selection had already been made; this is noted.) The run environment was not changed midway (no switch to deterministic cuBLAS), because more than half of E-main had been completed and the single-environment principle must be kept.
- 16:45 (supplementary entry): 8 GPU errors (CUDA/cuDNN) were seen in the whole chain; the last 2 runs finished by the same process before each of them were quarantined and re-run: 16 runs in total (E-main 12, E-fid 4). The old outputs in quarantine are kept under `rev_results/r3/quarantine_cuda/`; in an internal comparison, 8 of them were effectively identical and the rest were at the level of reproducibility deviation that is not bit-level (the largest was the oscillating signed_dual_c_mr class/aggressive/s53); there is no sign of silent corruption. The rule of item 11a was written before Change 3, before the pilot started (2026-12-04 night).
