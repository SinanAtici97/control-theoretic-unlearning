# r4fid: fidelity analysis on independent seeds 52-61 (class scenario)

Pre-registration: docs/analysis_plan_round3.md. Same definitions as rev_r3_analysis.py (fid). Sweep curve built from the new signed_p_c sweep (seeds 52-61, report-forget accuracy x in [0.045, 0.901]); deviation = model - curve(x), runs outside the curve range excluded (`n_in_range`/`n_total`); seed mean within target, then mean over the three targets.

**Decision rule:** pid deviation +0.0377 > 0 -> rule applies. signed_p_always deviation +0.0375 vs 0.5 x pid = +0.0189: EXCEEDS -> the gap is attributed to the retention schedule (constraint semantics).

## Signed deviation of forget-set agreement from the sweep curve

| method          |   n_in_range(52-61) |   n_total |   dev_agree(52-61) |   dev_js(52-61) |   dev_agree(42-46) |   n_in_range(42-46) |
|:----------------|--------------------:|----------:|-------------------:|----------------:|-------------------:|--------------------:|
| pi_lag_c        |                  30 |        30 |             0.0009 |         -0.0013 |            -0.0002 |                  15 |
| pid             |                  29 |        30 |             0.0377 |         -0.0247 |             0.0269 |                  15 |
| rprop_c         |                  30 |        30 |             0.0004 |          0.0024 |            -0.0001 |                  15 |
| signed_dual_c   |                  11 |        30 |            -0.014  |          0.0215 |            -0.0109 |                   8 |
| signed_p_always |                  30 |        30 |             0.0375 |         -0.0268 |             0.032  |                  15 |
| signed_p_c      |                  30 |        30 |             0.0001 |         -0.0001 |             0.0003 |                  15 |
| signed_p_c_mr   |                  30 |        30 |             0.0001 |         -0.0019 |            -0.0004 |                  15 |
| signed_p_c_pos  |                  30 |        30 |             0.0007 |         -0.002  |            -0.0003 |                  15 |

Descriptive consistency criterion (constraint-semantics schemes that hold the target): |deviation| <= 0.01 -> pi_lag_c: yes (+0.0009), rprop_c: yes (+0.0004), signed_dual_c: no (-0.0140), signed_p_c: yes (+0.0001), signed_p_c_mr: yes (+0.0001), signed_p_c_pos: yes (+0.0007)

## Conditional agreement = agree_forget / (1 - frac_drone_forget)

Sweep, T_f <= 0.40 (seed means per target): min 0.678, max 0.715  (per T_f: 0.05: 0.678, 0.10: 0.681, 0.20: 0.692, 0.30: 0.698, 0.40: 0.715)

Per method (all runs, all targets):

| method          |   mean |   min |   max | by target (seed mean)           |
|:----------------|-------:|------:|------:|:--------------------------------|
| pi_lag_c        |  0.703 | 0.525 | 0.789 | con=0.718, bal=0.699, agg=0.691 |
| pid             |  0.743 | 0.565 | 0.804 | con=0.747, bal=0.749, agg=0.732 |
| rprop_c         |  0.702 | 0.531 | 0.778 | con=0.715, bal=0.700, agg=0.691 |
| signed_dual_c   |  0.759 | 0.521 | 1.071 | con=0.794, bal=0.768, agg=0.714 |
| signed_p_always |  0.753 | 0.646 | 0.812 | con=0.759, bal=0.755, agg=0.747 |
| signed_p_c      |  0.702 | 0.524 | 0.781 | con=0.715, bal=0.698, agg=0.692 |
| signed_p_c_mr   |  0.702 | 0.524 | 0.795 | con=0.716, bal=0.700, agg=0.690 |
| signed_p_c_pos  |  0.697 | 0.522 | 0.777 | con=0.709, bal=0.697, agg=0.686 |

## Airplane share of wrong predictions (forget set)

proposed signed_p_c (r3, 3 targets): 0.721; signed_p_c sweep (all T_f): 0.719; always-retain signed_p_always: 0.580; gated PID: 0.596; retrained references (mean over seeds, report-forget set): 0.426

All methods: pi_lag_c=0.721, pid=0.596, rprop_c=0.719, signed_dual_c=0.751, signed_p_always=0.580, signed_p_c=0.721, signed_p_c_mr=0.722, signed_p_c_pos=0.720

Sweep per T_f: 0.05=0.709, 0.10=0.714, 0.20=0.717, 0.30=0.722, 0.40=0.723, 0.50=0.728, 0.60=0.728, 0.70=0.725, 0.80=0.720, 0.90=0.708

## Retrain-retrain ceiling (45 seed pairs, seeds 52-61)

js_forget=0.0524, agree_forget=0.8078, js_test_fcls=0.0535, agree_test_fcls=0.8006, wrong_airplane_share_forget=0.4677
(agree_forget range over pairs: 0.687-0.863)

## Sweep (seed means; retain accuracy along the sweep)

|   tf |   report_forget |   report_retain |   retain_acc |   test_other |   agree_forget |   js_forget |   cond_agree |   n |
|-----:|----------------:|----------------:|-------------:|-------------:|---------------:|------------:|-------------:|----:|
| 0.05 |          0.0453 |          0.9866 |       0.9864 |       0.9826 |         0.647  |      0.1368 |       0.678  |  10 |
| 0.1  |          0.0932 |          0.9866 |       0.9864 |       0.9826 |         0.6177 |      0.1584 |       0.6814 |  10 |
| 0.2  |          0.1985 |          0.9866 |       0.9864 |       0.9826 |         0.5546 |      0.2018 |       0.6921 |  10 |
| 0.3  |          0.2951 |          0.9866 |       0.9864 |       0.9826 |         0.4916 |      0.2453 |       0.6975 |  10 |
| 0.4  |          0.3995 |          0.9866 |       0.9864 |       0.9826 |         0.4289 |      0.2889 |       0.7148 |  10 |
| 0.5  |          0.4996 |          0.9866 |       0.9863 |       0.9826 |         0.3646 |      0.3341 |       0.73   |  10 |
| 0.6  |          0.5957 |          0.9866 |       0.9863 |       0.9826 |         0.2984 |      0.3843 |       0.7412 |  10 |
| 0.7  |          0.6984 |          0.9866 |       0.9863 |       0.9826 |         0.2271 |      0.4396 |       0.7554 |  10 |
| 0.8  |          0.7976 |          0.9864 |       0.9861 |       0.9826 |         0.1569 |      0.5043 |       0.7768 |  10 |
| 0.9  |          0.9009 |          0.9856 |       0.9853 |       0.9817 |         0.0816 |      0.5844 |       0.8242 |  10 |

## Agreement at the extremes

T_f=0.05: agree_forget=0.647; T_f=0.90: agree_forget=0.082

## Per method x target

| method          | target       |   n |   n_in_range |   report_forget |   agree_forget |   js_forget |   cond_agree |   airplane |   dev_agree |   dev_js |
|:----------------|:-------------|----:|-------------:|----------------:|---------------:|------------:|-------------:|-----------:|------------:|---------:|
| pi_lag_c        | conservative |  10 |           10 |          0.4014 |         0.4295 |      0.2868 |       0.7181 |     0.7218 |      0.002  |  -0.0032 |
| pid             | conservative |  10 |            9 |          0.3099 |         0.5121 |      0.2352 |       0.7474 |     0.5584 |      0.0362 |  -0.0277 |
| rprop_c         | conservative |  10 |           10 |          0.402  |         0.427  |      0.2933 |       0.7148 |     0.7186 |     -0.0001 |   0.0031 |
| signed_dual_c   | conservative |  10 |            3 |          0.726  |         0.1865 |      0.5234 |       0.7935 |     0.7505 |     -0.0306 |   0.0448 |
| signed_p_always | conservative |  10 |           10 |          0.3924 |         0.4607 |      0.2625 |       0.7586 |     0.578  |      0.0277 |  -0.0237 |
| signed_p_c      | conservative |  10 |           10 |          0.3994 |         0.429  |      0.2889 |       0.7148 |     0.7235 |      0.0002 |  -0.0002 |
| signed_p_c_mr   | conservative |  10 |           10 |          0.3983 |         0.4298 |      0.2855 |       0.7155 |     0.7246 |      0.0005 |  -0.0031 |
| signed_p_c_pos  | conservative |  10 |           10 |          0.3598 |         0.454  |      0.2692 |       0.7092 |     0.7246 |      0.0013 |  -0.0032 |
| pi_lag_c        | balanced     |  10 |           10 |          0.2953 |         0.4927 |      0.2441 |       0.6993 |     0.7225 |      0.001  |  -0.0011 |
| pid             | balanced     |  10 |           10 |          0.2628 |         0.5519 |      0.2055 |       0.7494 |     0.6117 |      0.0392 |  -0.0252 |
| rprop_c         | balanced     |  10 |           10 |          0.2957 |         0.4929 |      0.2465 |       0.7002 |     0.7197 |      0.0014 |   0.0012 |
| signed_dual_c   | balanced     |  10 |            3 |          0.6023 |         0.2768 |      0.4476 |       0.7678 |     0.763  |     -0.0136 |   0.0097 |
| signed_p_always | balanced     |  10 |           10 |          0.2965 |         0.5307 |      0.2172 |       0.7549 |     0.5755 |      0.0398 |  -0.0285 |
| signed_p_c      | balanced     |  10 |           10 |          0.2951 |         0.4916 |      0.2453 |       0.6975 |     0.7217 |     -0.0003 |   0.0002 |
| signed_p_c_mr   | balanced     |  10 |           10 |          0.2966 |         0.4922 |      0.2433 |       0.6999 |     0.7227 |      0.0013 |  -0.0025 |
| signed_p_c_pos  | balanced     |  10 |           10 |          0.2563 |         0.5179 |      0.2264 |       0.6968 |     0.7205 |      0.001  |  -0.0014 |
| pi_lag_c        | aggressive   |  10 |           10 |          0.1973 |         0.5547 |      0.2018 |       0.6911 |     0.7184 |     -0.0004 |   0.0004 |
| pid             | aggressive   |  10 |           10 |          0.1505 |         0.6212 |      0.1606 |       0.7319 |     0.6191 |      0.0378 |  -0.0213 |
| rprop_c         | aggressive   |  10 |           10 |          0.1952 |         0.5562 |      0.2035 |       0.6912 |     0.7194 |     -0.0001 |   0.0029 |
| signed_dual_c   | aggressive   |  10 |            5 |          0.2813 |         0.4879 |      0.2671 |       0.7143 |     0.7383 |      0.0021 |   0.0101 |
| signed_p_always | aggressive   |  10 |           10 |          0.1924 |         0.6029 |      0.1713 |       0.7466 |     0.5871 |      0.0449 |  -0.0281 |
| signed_p_c      | aggressive   |  10 |           10 |          0.1985 |         0.5546 |      0.2018 |       0.6921 |     0.7166 |      0.0003 |  -0.0002 |
| signed_p_c_mr   | aggressive   |  10 |           10 |          0.1959 |         0.5544 |      0.2009 |       0.6897 |     0.7185 |     -0.0015 |   0.0001 |
| signed_p_c_pos  | aggressive   |  10 |           10 |          0.1516 |         0.5825 |      0.1809 |       0.686  |     0.7157 |     -0.0002 |  -0.0016 |

## Overall deviation table (all columns)

| method          |   n_in_range |   n_total |   n_targets |   dev_agree_forget_signed_mean_over_targets |   dev_js_forget_signed_mean_over_targets |   dev_js_forget_signed_mean |   dev_js_forget_abs_mean |   dev_agree_forget_signed_mean |
|:----------------|-------------:|----------:|------------:|--------------------------------------------:|-----------------------------------------:|----------------------------:|-------------------------:|-------------------------------:|
| pi_lag_c        |           30 |        30 |           3 |                                      0.0009 |                                  -0.0013 |                     -0.0013 |                   0.0251 |                         0.0009 |
| pid             |           29 |        30 |           3 |                                      0.0377 |                                  -0.0247 |                     -0.0246 |                   0.0331 |                         0.0378 |
| rprop_c         |           30 |        30 |           3 |                                      0.0004 |                                   0.0024 |                      0.0024 |                   0.023  |                         0.0004 |
| signed_dual_c   |           11 |        30 |           3 |                                     -0.014  |                                   0.0215 |                      0.0194 |                   0.0212 |                        -0.0111 |
| signed_p_always |           30 |        30 |           3 |                                      0.0375 |                                  -0.0268 |                     -0.0268 |                   0.0304 |                         0.0375 |
| signed_p_c      |           30 |        30 |           3 |                                      0.0001 |                                  -0.0001 |                     -0.0001 |                   0.0245 |                         0.0001 |
| signed_p_c_mr   |           30 |        30 |           3 |                                      0.0001 |                                  -0.0019 |                     -0.0019 |                   0.0259 |                         0.0001 |
| signed_p_c_pos  |           30 |        30 |           3 |                                      0.0007 |                                  -0.002  |                     -0.002  |                   0.0271 |                         0.0007 |

## Note (amendment 1 of docs/analysis_plan_round3.md)

This is the amended primary analysis. The as-run seed-57 retrained reference (rev_results/r4fid/) diverged in its first epoch (non-finite BatchNorm statistics and logits, retain accuracy 0.604). It was retrained once with the same procedure (finite outputs, retain accuracy 0.987); all unlearned models are unchanged. The as-run 10-seed analysis (collapsed reference) and the 9-seed analysis without seed 57 (sens_excl_57/) give the same decision-rule outcome.
