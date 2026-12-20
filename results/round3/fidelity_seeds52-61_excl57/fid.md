# r4fid: fidelity analysis on independent seeds 52-61 (class scenario) -- SENSITIVITY, seeds [57] excluded

Pre-registration: docs/analysis_plan_round3.md. Same definitions as rev_r3_analysis.py (fid). Sweep curve built from the new signed_p_c sweep (seeds 52-61, report-forget accuracy x in [0.045, 0.901]); deviation = model - curve(x), runs outside the curve range excluded (`n_in_range`/`n_total`); seed mean within target, then mean over the three targets.

**Decision rule:** pid deviation +0.0362 > 0 -> rule applies. signed_p_always deviation +0.0353 vs 0.5 x pid = +0.0181: EXCEEDS -> the gap is attributed to the retention schedule (constraint semantics).

## Signed deviation of forget-set agreement from the sweep curve

| method          |   n_in_range(52-61) |   n_total |   dev_agree(52-61) |   dev_js(52-61) |   dev_agree(42-46) |   n_in_range(42-46) |
|:----------------|--------------------:|----------:|-------------------:|----------------:|-------------------:|--------------------:|
| pi_lag_c        |                  27 |        27 |             0.0006 |         -0.0012 |            -0.0002 |                  15 |
| pid             |                  27 |        27 |             0.0362 |         -0.0237 |             0.0269 |                  15 |
| rprop_c         |                  27 |        27 |             0.0005 |          0.0026 |            -0.0001 |                  15 |
| signed_dual_c   |                   8 |        27 |            -0.0115 |          0.0194 |            -0.0109 |                   8 |
| signed_p_always |                  27 |        27 |             0.0353 |         -0.0257 |             0.032  |                  15 |
| signed_p_c      |                  27 |        27 |             0.0001 |         -0.0001 |             0.0003 |                  15 |
| signed_p_c_mr   |                  27 |        27 |             0.0001 |         -0.002  |            -0.0004 |                  15 |
| signed_p_c_pos  |                  27 |        27 |             0.0007 |         -0.0022 |            -0.0003 |                  15 |

Descriptive consistency criterion (constraint-semantics schemes that hold the target): |deviation| <= 0.01 -> pi_lag_c: yes (+0.0006), rprop_c: yes (+0.0005), signed_dual_c: no (-0.0115), signed_p_c: yes (+0.0001), signed_p_c_mr: yes (+0.0001), signed_p_c_pos: yes (+0.0007)

## Conditional agreement = agree_forget / (1 - frac_drone_forget)

Sweep, T_f <= 0.40 (seed means per target): min 0.683, max 0.720  (per T_f: 0.05: 0.683, 0.10: 0.687, 0.20: 0.698, 0.30: 0.703, 0.40: 0.720)

Per method (all runs, all targets):

| method          |   mean |   min |   max | by target (seed mean)           |
|:----------------|-------:|------:|------:|:--------------------------------|
| pi_lag_c        |  0.708 | 0.525 | 0.789 | con=0.723, bal=0.704, agg=0.697 |
| pid             |  0.75  | 0.565 | 0.804 | con=0.760, bal=0.754, agg=0.737 |
| rprop_c         |  0.708 | 0.531 | 0.778 | con=0.720, bal=0.706, agg=0.697 |
| signed_dual_c   |  0.77  | 0.521 | 1.071 | con=0.805, bal=0.781, agg=0.723 |
| signed_p_always |  0.756 | 0.646 | 0.812 | con=0.761, bal=0.758, agg=0.749 |
| signed_p_c      |  0.707 | 0.524 | 0.781 | con=0.720, bal=0.703, agg=0.698 |
| signed_p_c_mr   |  0.707 | 0.524 | 0.795 | con=0.721, bal=0.705, agg=0.695 |
| signed_p_c_pos  |  0.703 | 0.522 | 0.777 | con=0.715, bal=0.702, agg=0.691 |

## Airplane share of wrong predictions (forget set)

proposed signed_p_c (r3, 3 targets): 0.721; signed_p_c sweep (all T_f): 0.720; always-retain signed_p_always: 0.583; gated PID: 0.613; retrained references (mean over seeds, report-forget set): 0.434

All methods: pi_lag_c=0.722, pid=0.613, rprop_c=0.719, signed_dual_c=0.754, signed_p_always=0.583, signed_p_c=0.721, signed_p_c_mr=0.722, signed_p_c_pos=0.721

Sweep per T_f: 0.05=0.709, 0.10=0.715, 0.20=0.717, 0.30=0.723, 0.40=0.724, 0.50=0.729, 0.60=0.729, 0.70=0.726, 0.80=0.723, 0.90=0.710

## Retrain-retrain ceiling (36 seed pairs, seeds 52-61)

js_forget=0.0537, agree_forget=0.8037, js_test_fcls=0.0545, agree_test_fcls=0.7973, wrong_airplane_share_forget=0.4750
(agree_forget range over pairs: 0.687-0.859)

## Sweep (seed means; retain accuracy along the sweep)

|   tf |   report_forget |   report_retain |   retain_acc |   test_other |   agree_forget |   js_forget |   cond_agree |   n |
|-----:|----------------:|----------------:|-------------:|-------------:|---------------:|------------:|-------------:|----:|
| 0.05 |          0.0454 |          0.9867 |       0.9864 |       0.9826 |         0.652  |      0.1337 |       0.6833 |   9 |
| 0.1  |          0.0934 |          0.9867 |       0.9864 |       0.9826 |         0.6223 |      0.1554 |       0.6866 |   9 |
| 0.2  |          0.1997 |          0.9867 |       0.9864 |       0.9826 |         0.5587 |      0.1989 |       0.6983 |   9 |
| 0.3  |          0.2968 |          0.9867 |       0.9864 |       0.9826 |         0.4941 |      0.2431 |       0.7027 |   9 |
| 0.4  |          0.401  |          0.9867 |       0.9864 |       0.9826 |         0.431  |      0.2868 |       0.7201 |   9 |
| 0.5  |          0.5006 |          0.9867 |       0.9864 |       0.9826 |         0.3664 |      0.3321 |       0.735  |   9 |
| 0.6  |          0.5966 |          0.9867 |       0.9864 |       0.9826 |         0.2995 |      0.3827 |       0.7457 |   9 |
| 0.7  |          0.699  |          0.9867 |       0.9863 |       0.9826 |         0.228  |      0.4384 |       0.7602 |   9 |
| 0.8  |          0.7973 |          0.9865 |       0.9861 |       0.9826 |         0.1576 |      0.5032 |       0.7791 |   9 |
| 0.9  |          0.901  |          0.9857 |       0.9853 |       0.9816 |         0.0819 |      0.5842 |       0.8283 |   9 |

## Agreement at the extremes

T_f=0.05: agree_forget=0.652; T_f=0.90: agree_forget=0.082

## Per method x target

| method          | target       |   n |   n_in_range |   report_forget |   agree_forget |   js_forget |   cond_agree |   airplane |   dev_agree |   dev_js |
|:----------------|:-------------|----:|-------------:|----------------:|---------------:|------------:|-------------:|-----------:|------------:|---------:|
| pi_lag_c        | conservative |   9 |            9 |          0.4026 |         0.4315 |      0.2846 |       0.7229 |     0.723  |      0.0017 |  -0.0031 |
| pid             | conservative |   9 |            9 |          0.3444 |         0.4982 |      0.2382 |       0.7597 |     0.6112 |      0.0329 |  -0.0249 |
| rprop_c         | conservative |   9 |            9 |          0.4043 |         0.4284 |      0.292  |       0.7198 |     0.7175 |     -0.0003 |   0.0035 |
| signed_dual_c   | conservative |   9 |            2 |          0.741  |         0.1756 |      0.5346 |       0.8046 |     0.7535 |     -0.04   |   0.0488 |
| signed_p_always | conservative |   9 |            9 |          0.3948 |         0.4603 |      0.2617 |       0.761  |     0.5814 |      0.0258 |  -0.0227 |
| signed_p_c      | conservative |   9 |            9 |          0.401  |         0.431  |      0.2868 |       0.72   |     0.7238 |      0.0002 |  -0.0002 |
| signed_p_c_mr   | conservative |   9 |            9 |          0.4002 |         0.4319 |      0.2835 |       0.7213 |     0.7247 |      0.0007 |  -0.0032 |
| signed_p_c_pos  | conservative |   9 |            9 |          0.3643 |         0.4548 |      0.2681 |       0.715  |     0.7248 |      0.0015 |  -0.0033 |
| pi_lag_c        | balanced     |   9 |            9 |          0.296  |         0.4955 |      0.2417 |       0.7039 |     0.7232 |      0.0006 |  -0.0009 |
| pid             | balanced     |   9 |            9 |          0.2602 |         0.557  |      0.2013 |       0.7539 |     0.6105 |      0.0385 |  -0.0252 |
| rprop_c         | balanced     |   9 |            9 |          0.2978 |         0.4958 |      0.2445 |       0.7062 |     0.7193 |      0.0019 |   0.0012 |
| signed_dual_c   | balanced     |   9 |            2 |          0.6444 |         0.2519 |      0.4705 |       0.7814 |     0.7682 |     -0.0043 |   0.0019 |
| signed_p_always | balanced     |   9 |            9 |          0.2988 |         0.5314 |      0.2159 |       0.7583 |     0.5768 |      0.0383 |  -0.0279 |
| signed_p_c      | balanced     |   9 |            9 |          0.2968 |         0.4941 |      0.2431 |       0.7027 |     0.7225 |     -0.0003 |   0.0002 |
| signed_p_c_mr   | balanced     |   9 |            9 |          0.298  |         0.4951 |      0.2406 |       0.7053 |     0.7234 |      0.0014 |  -0.0029 |
| signed_p_c_pos  | balanced     |   9 |            9 |          0.2551 |         0.5227 |      0.2226 |       0.7022 |     0.721  |      0.0008 |  -0.0015 |
| pi_lag_c        | aggressive   |   9 |            9 |          0.1988 |         0.5583 |      0.1991 |       0.697  |     0.719  |     -0.0006 |   0.0004 |
| pid             | aggressive   |   9 |            9 |          0.1499 |         0.6256 |      0.1576 |       0.7367 |     0.6177 |      0.0371 |  -0.0209 |
| rprop_c         | aggressive   |   9 |            9 |          0.1961 |         0.5605 |      0.2006 |       0.6974 |     0.7201 |     -0      |   0.003  |
| signed_dual_c   | aggressive   |   9 |            4 |          0.2911 |         0.4847 |      0.2713 |       0.7225 |     0.7407 |      0.0098 |   0.0077 |
| signed_p_always | aggressive   |   9 |            9 |          0.1946 |         0.6035 |      0.1703 |       0.7493 |     0.5893 |      0.0419 |  -0.0266 |
| signed_p_c      | aggressive   |   9 |            9 |          0.1997 |         0.5587 |      0.1989 |       0.6983 |     0.7172 |      0.0003 |  -0.0002 |
| signed_p_c_mr   | aggressive   |   9 |            9 |          0.1968 |         0.5584 |      0.198  |       0.6954 |     0.7191 |     -0.0018 |   0.0001 |
| signed_p_c_pos  | aggressive   |   9 |            9 |          0.1505 |         0.5878 |      0.1771 |       0.6914 |     0.7165 |     -0.0002 |  -0.0018 |

## Overall deviation table (all columns)

| method          |   n_in_range |   n_total |   n_targets |   dev_agree_forget_signed_mean_over_targets |   dev_js_forget_signed_mean_over_targets |   dev_js_forget_signed_mean |   dev_js_forget_abs_mean |   dev_agree_forget_signed_mean |
|:----------------|-------------:|----------:|------------:|--------------------------------------------:|-----------------------------------------:|----------------------------:|-------------------------:|-------------------------------:|
| pi_lag_c        |           27 |        27 |           3 |                                      0.0006 |                                  -0.0012 |                     -0.0012 |                   0.0241 |                         0.0006 |
| pid             |           27 |        27 |           3 |                                      0.0362 |                                  -0.0237 |                     -0.0237 |                   0.0329 |                         0.0362 |
| rprop_c         |           27 |        27 |           3 |                                      0.0005 |                                   0.0026 |                      0.0026 |                   0.0215 |                         0.0005 |
| signed_dual_c   |            8 |        27 |           3 |                                     -0.0115 |                                   0.0194 |                      0.0165 |                   0.0173 |                        -0.0062 |
| signed_p_always |           27 |        27 |           3 |                                      0.0353 |                                  -0.0257 |                     -0.0257 |                   0.0305 |                         0.0353 |
| signed_p_c      |           27 |        27 |           3 |                                      0.0001 |                                  -0.0001 |                     -0.0001 |                   0.0232 |                         0.0001 |
| signed_p_c_mr   |           27 |        27 |           3 |                                      0.0001 |                                  -0.002  |                     -0.002  |                   0.0249 |                         0.0001 |
| signed_p_c_pos  |           27 |        27 |           3 |                                      0.0007 |                                  -0.0022 |                     -0.0022 |                   0.0261 |                         0.0007 |
