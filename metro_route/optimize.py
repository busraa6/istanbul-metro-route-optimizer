"""Least crowded route within a time budget, found three ways.

The problem: among all routes from A to B whose expected time is at most `budget` minutes, find the one with the
least crowd exposure (crowd-weighted ride minutes). This is a resource-constrained shortest path problem.

- exact:   enumerate every loop-free route within the budget (Router.simple_paths) and take the best.
- sweep:   run A* with the cost  time + lam * crowd  for a grid of lam values, keep the best route within budget.
           This is the parametric (Lagrangian) approach; it finds only routes on the convex hull of the
           time-crowd trade-off.
- bayes:   Bayesian optimisation of (lam, tau) with the objective  crowd + penalty * max(0, time - budget),
           each evaluation being one A* search, as in the original project but with this objective.
"""

import math
import warnings

import numpy as np

from .route import Router

LAMBDAS = [0.0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32]


def exact(router: Router, origin, goal, budget):
    """Least crowded route within budget as (minutes, crowd, transfers, path), and the number of routes checked."""
    paths = router.simple_paths(origin, goal, budget)
    if not paths:
        return None, 0
    return min(paths, key=lambda p: (round(p[1], 9), p[0])), len(paths)  # least crowd, then fastest


def sweep(router: Router, origin, goal, budget, lambdas=LAMBDAS):
    best = None
    for lam in lambdas:
        r = router.search(origin, goal, lam=lam, astar=True)
        if r and r.minutes <= budget + 1e-9 and (best is None or (r.crowd, r.minutes) < (best.crowd, best.minutes)):
            best = r
    return best


def bayes(router: Router, origin, goal, budget, n_init=5, n_iter=15, seed=0, penalty=100.0):
    from bayes_opt import BayesianOptimization

    found = {}

    def objective(lam, tau):
        r = router.search(origin, goal, lam=lam, tau=tau, astar=True)
        if r is None:
            return -1e6
        found[(lam, tau)] = r
        return -(r.crowd + penalty * max(0.0, r.minutes - budget))

    opt = BayesianOptimization(objective, {"lam": (0.0, 32.0), "tau": (0.0, 15.0)}, random_state=seed, verbose=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        opt.maximize(init_points=n_init, n_iter=n_iter)
    feasible = [r for r in found.values() if r.minutes <= budget + 1e-9]
    return min(feasible, key=lambda r: (r.crowd, r.minutes)) if feasible else None


def pareto(router: Router, origin, goal, max_minutes):
    """Routes within max_minutes that no other route beats on both time and crowd exposure."""
    paths = sorted(router.simple_paths(origin, goal, max_minutes), key=lambda p: (p[0], p[1]))
    front, best_crowd = [], math.inf
    for t, c, k, path in paths:
        if c < best_crowd - 1e-9:
            front.append((t, c, k, path))
            best_crowd = c
    return front


def gap(found, best):
    """Relative excess crowd exposure of a found route over the exact optimum (0 = optimal)."""
    if found is None:
        return np.nan
    c = found.crowd if hasattr(found, "crowd") else found[1]
    return 0.0 if best <= 1e-9 and c <= 1e-9 else (c - best) / max(best, 1e-9)
