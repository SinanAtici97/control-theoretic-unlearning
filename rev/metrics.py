"""Control metrics computed on the monitoring-split trajectory.

All metrics use values measured at every iteration (the same sampling for the PID and
LV-inspired controllers, so results are comparable).

  rise_time        : first iteration with a_f <= T_f (None if never reached; not the paper's reach time, which uses T_f + 0.05 (rev_process.py))
  forget_margin    : max(0, T_f - min_{k>=rise} a_f); transient undershoot below the target
  settling_time    : first k after which |a_f - T_f| <= tol holds until the end
  settled          : settling_time <= (1 - FINAL_WINDOW)*K
  sse_forget       : mean |a_f - T_f| over the last FINAL_WINDOW fraction (steady-state absolute error; the paper's steady-state bias is
                      computed in rev_process.py)
  sse_retain_viol  : mean max(0, T_r - a_r) over the last FINAL_WINDOW fraction
  track_err_forget : |a_f(K) - T_f|
  retain_violation : max(0, T_r - a_r(K))
  forget_ok        : a_f(K) <= T_f + tol;  retain_ok: a_r(K) >= T_r;  both_ok
  crossings        : number of sign changes of (a_f - T_f), i.e. crossings of the target line
  tv_forget_tail   : sum |delta a_f| over the second half of the run (total variation; an oscillation measure, not the paper's ripple)
  itae_forget/retain: sum k*|e(k)| / K  (normalized per iteration)
"""
from typing import Dict, Optional

import numpy as np

from . import config as C


def control_metrics(hist: Dict, T_f: float, T_r: float, tol: float = None,
                    window: float = None) -> Dict:
    tol = C.SETTLE_TOL if tol is None else tol
    window = C.FINAL_WINDOW if window is None else window
    it = np.asarray(hist['iter'], dtype=float)
    af = np.asarray(hist['a_f'], dtype=float)
    ar = np.asarray(hist['a_r'], dtype=float)
    K = it[-1] if len(it) else 0
    n = len(af)
    w = max(1, int(round(n * window)))

    below = np.where(af <= T_f)[0]
    rise = float(it[below[0]]) if len(below) else None
    margin = float(max(0.0, T_f - af[below[0]:].min())) if len(below) else 0.0

    inside = np.abs(af - T_f) <= tol
    settle = None
    if inside[-1]:
        j = n - 1
        while j > 0 and inside[j - 1]:
            j -= 1
        settle = float(it[j])
    settled = settle is not None and settle <= (1 - window) * K

    e = af - T_f
    s = np.sign(e)
    s = s[s != 0]
    crossings = int(np.sum(s[1:] != s[:-1])) if len(s) > 1 else 0
    half = max(2, n // 2)
    tv = float(np.abs(np.diff(af[-half:])).sum())

    er_viol = np.maximum(0.0, T_r - ar)
    return dict(
        rise_time=rise, forget_margin=margin, settling_time=settle, settled=bool(settled),
        sse_forget=float(np.abs(af[-w:] - T_f).mean()),
        sse_retain_viol=float(er_viol[-w:].mean()),
        sse_retain_abs=float(np.abs(ar[-w:] - T_r).mean()),
        track_err_forget=float(abs(af[-1] - T_f)),
        retain_violation=float(er_viol[-1]),
        forget_ok=bool(af[-1] <= T_f + tol), retain_ok=bool(ar[-1] >= T_r),
        both_ok=bool(af[-1] <= T_f + tol and ar[-1] >= T_r),
        crossings=crossings, tv_forget_tail=tv,
        itae_forget=float(np.sum(it * np.abs(af - T_f)) / max(K, 1)),
        itae_retain=float(np.sum(it * er_viol) / max(K, 1)),
        retain_min=float(ar.min()),
        final_a_f=float(af[-1]), final_a_r=float(ar[-1]),
    )


def tracking_cost(a_f: float, a_r: float, T_f: float, T_r: float) -> float:
    """Target-tracking cost shared by baseline checkpoint selection and the GA+PSO fitness."""
    return abs(a_f - T_f) + 2.0 * max(0.0, T_r - a_r)
