# r4fid: fidelity analysis on independent seeds 52-61 (class scenario)

Pre-registration: docs/analysis_plan_round3.md. Same definitions as rev_r3_analysis.py (fid). Sweep curve built from the new signed_p_c sweep (seeds 52-61, report-forget accuracy x in [0.045, 0.901]); deviation = model - curve(x), runs outside the curve range excluded (`n_in_range`/`n_total`); seed mean within target, then mean over the three targets.

**Decision rule:** pid deviation +0.0292 > 0 -> rule applies. signed_p_always deviation +0.0208 vs 0.5 x pid = +0.0146: EXCEEDS -> the gap is attributed to the retention schedule (constraint semantics).

## Signed deviation of forget-set agreement from the sweep curve

| method          |   n_in_range(52-61) |   n_total |   dev_agree(52-61) |   dev_js(52-61) |   dev_agree(42-46) |   n_in_range(42-46) |
|:----------------|--------------------:|----------:|-------------------:|----------------:|-------------------:|--------------------:|
| pi_lag_c        |                  27 |        30 |             0.0005 |         -0.0018 |            -0.0002 |                  15 |
| pid             |                  27 |        30 |             0.0292 |         -0.0242 |             0.0269 |                  15 |
| rprop_c         |                  27 |        30 |             0.0009 |          0.002  |            -0.0001 |                  15 |
| signed_dual_c   |                   8 |        30 |            -0.0061 |          0.0192 |            -0.0109 |                   8 |
| signed_p_always |                  27 |        30 |             0.0208 |         -0.0264 |             0.032  |                  15 |
| signed_p_c      |                  27 |        30 |             0.0001 |         -0.0007 |             0.0003 |                  15 |
| signed_p_c_mr   |                  27 |        30 |             0.0002 |         -0.0026 |            -0.0004 |                  15 |
| signed_p_c_pos  |                  27 |        30 |             0.0007 |         -0.0027 |            -0.0003 |                  15 |

Descriptive consistency criterion (constraint-semantics schemes that hold the target): |deviation| <= 0.01 -> pi_lag_c: yes (+0.0005), rprop_c: yes (+0.0009), signed_dual_c: yes (-0.0061), signed_p_c: yes (+0.0001), signed_p_c_mr: yes (+0.0002), signed_p_c_pos: yes (+0.0007)

## Conditional agreement = agree_forget / (1 - frac_drone_forget)

Sweep, T_f <= 0.40 (seed means per target): min 0.686, max 0.720  (per T_f: 0.05: 0.686, 0.10: 0.689, 0.20: 0.700, 0.30: 0.703, 0.40: 0.720)

Per method (all runs, all targets):

| method          |   mean |   min |   max | by target (seed mean)           |
|:----------------|-------:|------:|------:|:--------------------------------|
| pi_lag_c        |  0.708 | 0.525 | 0.789 | con=0.721, bal=0.705, agg=0.699 |
| pid             |  0.72  | 0.082 | 0.804 | con=0.692, bal=0.741, agg=0.727 |
| rprop_c         |  0.709 | 0.531 | 0.778 | con=0.720, bal=0.707, agg=0.699 |
| signed_dual_c   |  0.764 | 0.521 | 1.071 | con=0.796, bal=0.775, agg=0.722 |
| signed_p_always |  0.736 | 0.542 | 0.812 | con=0.739, bal=0.739, agg=0.731 |
| signed_p_c      |  0.708 | 0.524 | 0.781 | con=0.720, bal=0.703, agg=0.700 |
| signed_p_c_mr   |  0.708 | 0.524 | 0.795 | con=0.721, bal=0.706, agg=0.697 |
| signed_p_c_pos  |  0.704 | 0.522 | 0.777 | con=0.715, bal=0.703, agg=0.693 |

## Airplane share of wrong predictions (forget set)

proposed signed_p_c (r3, 3 targets): 0.721; signed_p_c sweep (all T_f): 0.719; always-retain signed_p_always: 0.580; gated PID: 0.596; retrained references (mean over seeds, report-forget set): 0.490

All methods: pi_lag_c=0.721, pid=0.596, rprop_c=0.719, signed_dual_c=0.751, signed_p_always=0.580, signed_p_c=0.721, signed_p_c_mr=0.722, signed_p_c_pos=0.720

Sweep per T_f: 0.05=0.709, 0.10=0.714, 0.20=0.717, 0.30=0.722, 0.40=0.723, 0.50=0.728, 0.60=0.728, 0.70=0.725, 0.80=0.720, 0.90=0.708

## Retrain-retrain ceiling (45 seed pairs, seeds 52-61)

js_forget=0.0537, agree_forget=0.7298, js_test_fcls=0.0545, agree_test_fcls=0.7218, wrong_airplane_share_forget=0.5244
(agree_forget range over pairs: 0.246-0.859)

## Sweep (seed means; retain accuracy along the sweep)

|   tf |   report_forget |   report_retain |   retain_acc |   test_other |   agree_forget |   js_forget |   cond_agree |   n |
|-----:|----------------:|----------------:|-------------:|-------------:|---------------:|------------:|-------------:|----:|
| 0.05 |          0.0453 |          0.9866 |       0.9864 |       0.9826 |         0.6544 |      0.1337 |       0.6857 |  10 |
| 0.1  |          0.0932 |          0.9866 |       0.9864 |       0.9826 |         0.6246 |      0.1554 |       0.689  |  10 |
| 0.2  |          0.1985 |          0.9866 |       0.9864 |       0.9826 |         0.5606 |      0.1989 |       0.6995 |  10 |
| 0.3  |          0.2951 |          0.9866 |       0.9864 |       0.9826 |         0.4958 |      0.2431 |       0.7034 |  10 |
| 0.4  |          0.3995 |          0.9866 |       0.9864 |       0.9826 |         0.4319 |      0.2868 |       0.7197 |  10 |
| 0.5  |          0.4996 |          0.9866 |       0.9863 |       0.9826 |         0.3661 |      0.3321 |       0.7328 |  10 |
| 0.6  |          0.5957 |          0.9866 |       0.9863 |       0.9826 |         0.2988 |      0.3827 |       0.7421 |  10 |
| 0.7  |          0.6984 |          0.9866 |       0.9863 |       0.9826 |         0.227  |      0.4384 |       0.755  |  10 |
| 0.8  |          0.7976 |          0.9864 |       0.9861 |       0.9826 |         0.1559 |      0.5032 |       0.7717 |  10 |
| 0.9  |          0.9009 |          0.9856 |       0.9853 |       0.9817 |         0.0808 |      0.5842 |       0.8158 |  10 |

## Agreement at the extremes

T_f=0.05: agree_forget=0.654; T_f=0.90: agree_forget=0.081

## Per method x target

| method          | target       |   n |   n_in_range |   report_forget |   agree_forget |   js_forget |   cond_agree |   airplane |   dev_agree |   dev_js |
|:----------------|:-------------|----:|-------------:|----------------:|---------------:|------------:|-------------:|-----------:|------------:|---------:|
| pi_lag_c        | conservative |  10 |           10 |          0.4014 |         0.4315 |      0.2846 |       0.7215 |     0.7218 |      0.0011 |  -0.0038 |
| pid             | conservative |  10 |            9 |          0.3099 |         0.4567 |      0.2382 |       0.692  |     0.5584 |      0.0326 |  -0.0256 |
| rprop_c         | conservative |  10 |           10 |          0.402  |         0.4304 |      0.292  |       0.7204 |     0.7186 |      0.0004 |   0.0029 |
| signed_dual_c   | conservative |  10 |            3 |          0.726  |         0.1875 |      0.5346 |       0.796  |     0.7505 |     -0.0297 |   0.0486 |
| signed_p_always | conservative |  10 |           10 |          0.3924 |         0.4484 |      0.2617 |       0.7391 |     0.578  |      0.0124 |  -0.0234 |
| signed_p_c      | conservative |  10 |           10 |          0.3994 |         0.4319 |      0.2868 |       0.7196 |     0.7235 |      0.0002 |  -0.0008 |
| signed_p_c_mr   | conservative |  10 |           10 |          0.3983 |         0.4331 |      0.2835 |       0.7208 |     0.7246 |      0.0008 |  -0.0039 |
| signed_p_c_pos  | conservative |  10 |           10 |          0.3598 |         0.4581 |      0.2681 |       0.7153 |     0.7246 |      0.0019 |  -0.004  |
| pi_lag_c        | balanced     |  10 |           10 |          0.2953 |         0.4967 |      0.2417 |       0.705  |     0.7225 |      0.0008 |  -0.0016 |
| pid             | balanced     |  10 |           10 |          0.2628 |         0.5458 |      0.2013 |       0.7408 |     0.6117 |      0.0282 |  -0.0258 |
| rprop_c         | balanced     |  10 |           10 |          0.2957 |         0.4981 |      0.2445 |       0.7073 |     0.7197 |      0.0023 |   0.0005 |
| signed_dual_c   | balanced     |  10 |            3 |          0.6023 |         0.2823 |      0.4705 |       0.7748 |     0.763  |      0.0008 |   0.0019 |
| signed_p_always | balanced     |  10 |           10 |          0.2965 |         0.5192 |      0.2159 |       0.7389 |     0.5755 |      0.024  |  -0.0287 |
| signed_p_c      | balanced     |  10 |           10 |          0.2951 |         0.4958 |      0.2431 |       0.7034 |     0.7217 |     -0.0003 |  -0.0005 |
| signed_p_c_mr   | balanced     |  10 |           10 |          0.2966 |         0.4965 |      0.2406 |       0.706  |     0.7227 |      0.0014 |  -0.0036 |
| signed_p_c_pos  | balanced     |  10 |           10 |          0.2563 |         0.5226 |      0.2226 |       0.7032 |     0.7205 |      0.0008 |  -0.0022 |
| pi_lag_c        | aggressive   |  10 |           10 |          0.1973 |         0.5607 |      0.1991 |       0.6985 |     0.7184 |     -0.0004 |  -0.0001 |
| pid             | aggressive   |  10 |           10 |          0.1505 |         0.6167 |      0.1576 |       0.7266 |     0.6191 |      0.0269 |  -0.0212 |
| rprop_c         | aggressive   |  10 |           10 |          0.1952 |         0.5623 |      0.2006 |       0.6988 |     0.7194 |      0      |   0.0025 |
| signed_dual_c   | aggressive   |  10 |            5 |          0.2813 |         0.4941 |      0.2713 |       0.722  |     0.7383 |      0.0106 |   0.0072 |
| signed_p_always | aggressive   |  10 |           10 |          0.1924 |         0.5902 |      0.1703 |       0.7313 |     0.5871 |      0.0261 |  -0.0271 |
| signed_p_c      | aggressive   |  10 |           10 |          0.1985 |         0.5606 |      0.1989 |       0.6996 |     0.7166 |      0.0003 |  -0.0007 |
| signed_p_c_mr   | aggressive   |  10 |           10 |          0.1959 |         0.5605 |      0.198  |       0.6972 |     0.7185 |     -0.0015 |  -0.0004 |
| signed_p_c_pos  | aggressive   |  10 |           10 |          0.1516 |         0.5885 |      0.1771 |       0.6932 |     0.7157 |     -0.0005 |  -0.0021 |

## Overall deviation table (all columns)

| method          |   n_in_range |   n_total |   n_targets |   dev_agree_forget_signed_mean_over_targets |   dev_js_forget_signed_mean_over_targets |   dev_js_forget_signed_mean |   dev_js_forget_abs_mean |   dev_agree_forget_signed_mean |
|:----------------|-------------:|----------:|------------:|--------------------------------------------:|-----------------------------------------:|----------------------------:|-------------------------:|-------------------------------:|
| pi_lag_c        |           27 |        30 |           3 |                                      0.0005 |                                  -0.0018 |                     -0.0018 |                   0.0243 |                         0.0005 |
| pid             |           27 |        30 |           3 |                                      0.0292 |                                  -0.0242 |                     -0.0242 |                   0.0334 |                         0.0291 |
| rprop_c         |           27 |        30 |           3 |                                      0.0009 |                                   0.002  |                      0.002  |                   0.0217 |                         0.0009 |
| signed_dual_c   |            8 |        30 |           3 |                                     -0.0061 |                                   0.0192 |                      0.0162 |                   0.0171 |                        -0.0031 |
| signed_p_always |           27 |        30 |           3 |                                      0.0208 |                                  -0.0264 |                     -0.0264 |                   0.031  |                         0.0208 |
| signed_p_c      |           27 |        30 |           3 |                                      0.0001 |                                  -0.0007 |                     -0.0007 |                   0.0234 |                         0.0001 |
| signed_p_c_mr   |           27 |        30 |           3 |                                      0.0002 |                                  -0.0026 |                     -0.0026 |                   0.0251 |                         0.0002 |
| signed_p_c_pos  |           27 |        30 |           3 |                                      0.0007 |                                  -0.0027 |                     -0.0027 |                   0.0263 |                         0.0007 |

## Caveat: retrained reference for seed 57 is degenerate

The seed-57 retrain collapsed (BN running statistics became non-finite during epoch 1; validation accuracy constant 0.6039, retain acc 0.604 vs 0.977-0.991 for the other nine references). The tables above follow the pre-registered design (all 10 seeds, as-run). A sensitivity analysis excluding seed 57 is in `sens_excl_57/` (not pre-registered; reported alongside). Retrain-retrain ceiling: 0.730 (45 pairs, incl. seed 57) vs 0.804 (36 pairs, excl. seed 57).
