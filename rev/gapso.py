"""GA+PSO tuning of the PID gains.

The proxy run uses the same settings as the experiments (Fisher masks enabled). Fitness
rewards target tracking:
    J = mean over the last 30% of iterations of [ |a_f - T_f| + 2*max(0, T_r - a_r) ],  fitness = -J
The search space has 7 dimensions: 6 gains plus a log2 learning-rate scale. The proxy seed
(TUNE_SEED) is separate from the evaluation seeds. The number of evaluations and the wall
time are recorded for cost reporting.

Default budget: GA 10 individuals x 6 generations = 60 evaluations, PSO 8 particles x 8
iterations = 64 evaluations (at most 124 proxy runs of 100 iterations; repeated candidates are cached).
"""
import time
from dataclasses import asdict, dataclass
from typing import Dict, List

import numpy as np

from .controllers import PIDConfig, PIDUnlearner
from .metrics import tracking_cost
from .model_ops import load_head_state, params_finite

SPACE = [('Kp_f', 0.3, 3.5), ('Ki_f', 0.05, 0.60), ('Kd_f', 0.05, 0.80),
         ('Kp_r', 1.0, 6.0), ('Ki_r', 0.2, 1.2), ('Kd_r', 0.1, 0.7),
         ('log2_lr_scale', -2.0, 2.0)]   # learning-rate scale 0.25x-4x
# Signed PID: lower bound 0 for Ki and Kd, so the tuner can switch off the integral/derivative term
SPACE_SIGNED = [('Kp_f', 0.3, 8.0), ('Ki_f', 0.0, 0.5), ('Kd_f', 0.0, 2.0),
                ('Kp_r', 1.0, 6.0), ('Ki_r', 0.2, 1.2), ('Kd_r', 0.1, 0.7),
                ('log2_lr_scale', -2.0, 2.0)]
SPACES = {'gated': SPACE, 'signed': SPACE_SIGNED}
DEFAULTS = {'gated': [1.80, 0.30, 0.50, 3.00, 0.50, 0.30, 0.0],
            'signed': [3.00, 0.05, 0.30, 3.00, 0.50, 0.30, 0.0]}


@dataclass
class TuneConfig:
    ga_pop: int = 10
    ga_gens: int = 6
    elite: int = 2
    cx_prob: float = 0.8
    mut_prob: float = 0.25
    mut_sigma: float = 0.15
    pso_particles: int = 8
    pso_iters: int = 8
    w: float = 0.5
    c1: float = 1.5
    c2: float = 1.5
    w_decay: float = 0.97
    proxy_iter: int = 100
    tail: float = 0.30
    seed: int = 0


class Tuner:
    def __init__(self, model, original_head, ctx, T_f, T_r, cfg: TuneConfig, base: PIDConfig = None,
                 space: str = 'gated'):
        self.model, self.orig, self.ctx, self.T_f, self.T_r, self.cfg = model, original_head, ctx, T_f, T_r, cfg
        self.base = base or PIDConfig()
        self.space_name = space
        self.SPACE = SPACES[space]
        self.LO = np.array([x[1] for x in self.SPACE]); self.HI = np.array([x[2] for x in self.SPACE])
        self.rng = np.random.default_rng(cfg.seed)
        self.cache: Dict[tuple, float] = {}
        self.history: List[Dict] = []
        self.n_eval = 0

    def _params(self, v):
        d = {n: float(x) for (n, _, _), x in zip(self.SPACE, v)}
        d['lr_scale'] = float(2.0 ** d.pop('log2_lr_scale'))
        return d

    def fitness(self, v) -> float:
        v = np.clip(v, self.LO, self.HI)
        key = tuple(np.round(v, 4))
        if key in self.cache:
            return self.cache[key]
        load_head_state(self.model, self.orig)
        self.ctx.forget_src.reseed(self.cfg.seed * 7 + 1)
        self.ctx.retain_src.reseed(self.cfg.seed * 7 + 2)
        pc = PIDConfig(**{**asdict(self.base), **self._params(v)})
        res = PIDUnlearner(self.model, self.ctx, self.T_f, self.T_r, pc).run(self.cfg.proxy_iter)
        h = res['history']
        n = max(1, int(len(h['a_f']) * self.cfg.tail))
        if res.get('diverged') or res.get('skipped_steps', 0) > 0 or not params_finite(self.model):
            J = 10.0                       # diverging candidate: heavy penalty
        else:
            J = float(np.mean([tracking_cost(f, r, self.T_f, self.T_r)
                               for f, r in zip(h['a_f'][-n:], h['a_r'][-n:])]))
        fit = -J
        self.cache[key] = fit
        self.n_eval += 1
        self.history.append(dict(eval=self.n_eval, fitness=fit, **self._params(v),
                                 final_a_f=h['a_f'][-1], final_a_r=h['a_r'][-1],
                                 diverged=bool(J >= 10.0)))
        return fit

    def run(self, verbose=True) -> Dict:
        c = self.cfg
        t0 = time.time()
        # GA
        LO, HI, SPACE = self.LO, self.HI, self.SPACE
        pop = self.rng.uniform(LO, HI, size=(c.ga_pop, len(SPACE)))
        pop[0] = np.clip(DEFAULTS[self.space_name], LO, HI)
        fit = np.array([self.fitness(v) for v in pop])
        for gen in range(c.ga_gens - 1):
            order = np.argsort(-fit)
            new = [pop[i].copy() for i in order[:c.elite]]
            while len(new) < c.ga_pop:
                def tour():
                    idx = self.rng.choice(len(pop), 3, replace=False)
                    return pop[idx[np.argmax(fit[idx])]]
                a, b = tour(), tour()
                if self.rng.random() < c.cx_prob:            # BLX-0.5
                    lo, hi = np.minimum(a, b), np.maximum(a, b)
                    d = hi - lo
                    child = self.rng.uniform(lo - 0.5 * d, hi + 0.5 * d)
                else:
                    child = a.copy()
                m = self.rng.random(len(SPACE)) < c.mut_prob
                child = child + m * self.rng.normal(0, c.mut_sigma, len(SPACE)) * (HI - LO)
                new.append(np.clip(child, LO, HI))
            pop = np.array(new)
            fit = np.array([self.fitness(v) for v in pop])
            if verbose:
                print(f"    [GA gen {gen + 2}/{c.ga_gens}] best J={-fit.max():.4f}  evals={self.n_eval}")
        # PSO, initialized from the best GA individuals
        order = np.argsort(-fit)
        x = np.array([pop[order[i % len(pop)]] for i in range(c.pso_particles)])
        x[1:] += self.rng.normal(0, 0.05, x[1:].shape) * (HI - LO)
        x = np.clip(x, LO, HI)
        v = np.zeros_like(x)
        pbest, pfit = x.copy(), np.array([self.fitness(p) for p in x])
        g = pbest[np.argmax(pfit)].copy(); gfit = pfit.max()
        w = c.w
        for t in range(c.pso_iters - 1):
            r1, r2 = self.rng.random(x.shape), self.rng.random(x.shape)
            v = w * v + c.c1 * r1 * (pbest - x) + c.c2 * r2 * (g - x)
            x = np.clip(x + v, LO, HI)
            f = np.array([self.fitness(p) for p in x])
            imp = f > pfit
            pbest[imp], pfit[imp] = x[imp], f[imp]
            if pfit.max() > gfit:
                g, gfit = pbest[np.argmax(pfit)].copy(), pfit.max()
            w *= c.w_decay
            if verbose:
                print(f"    [PSO it {t + 2}/{c.pso_iters}] best J={-gfit:.4f}  evals={self.n_eval}")
        load_head_state(self.model, self.orig)
        return dict(best=self._params(g), best_J=float(-gfit), n_eval=self.n_eval, space=self.space_name,
                    wall_sec=time.time() - t0, history=self.history, config=asdict(c))
