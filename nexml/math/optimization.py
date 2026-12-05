"""Optimization theory: Lagrangian weights, constrained action selection."""

from __future__ import annotations

import numpy as np


def lagrangian_weights(
    gains: np.ndarray, costs: np.ndarray, risks: np.ndarray, budget: float
) -> tuple[float, float]:
    gains = np.asarray(gains, dtype=float)
    costs = np.asarray(costs, dtype=float)
    risks = np.asarray(risks, dtype=float)
    if len(gains) == 0:
        return 0.05, 0.5
    g_std = max(np.std(gains), 1e-6)
    c_std = max(np.std(costs), 1e-6)
    r_std = max(np.std(risks), 1e-6)
    lam1 = g_std / (c_std * max(budget, 0.01))
    lam2 = g_std / (r_std * max(budget, 0.01))
    scale = max(lam1 + lam2, 1e-6)
    return float(lam1 / scale), float(lam2 / scale)


def constrained_action_selection(
    gains: np.ndarray, costs: np.ndarray, risks: np.ndarray,
    cost_budget: float, risk_budget: float,
) -> tuple[int, dict]:
    gains = np.asarray(gains, dtype=float)
    costs = np.asarray(costs, dtype=float)
    risks = np.asarray(risks, dtype=float)
    lam1, lam2 = lagrangian_weights(gains, costs, risks, max(cost_budget, risk_budget))
    J = gains - lam1 * costs - lam2 * risks
    feasible = (costs <= cost_budget) & (risks <= risk_budget)
    if not feasible.any():
        feasible = np.ones_like(gains, dtype=bool)
    idx_feasible = np.where(feasible)[0]
    best = idx_feasible[np.argmax(J[idx_feasible])]
    return int(best), {
        "lambda_cost": lam1,
        "lambda_risk": lam2,
        "J_scores": J.tolist(),
        "selected_index": int(best),
    }


def simulated_annealing_rank(
    items: list[str], score_fn, iterations: int = 1000, temp: float = 1.0, seed: int = 42
) -> list[str]:
    rng = np.random.default_rng(seed)
    if len(items) < 2:
        return list(items)
    current = items[:]
    current_score = score_fn(current)
    best, best_score = current[:], current_score
    for _ in range(iterations):
        i, j = rng.integers(0, len(current), size=2)
        current[i], current[j] = current[j], current[i]
        new_score = score_fn(current)
        if new_score >= current_score or rng.random() < np.exp((new_score - current_score) / max(temp, 1e-6)):
            current_score = new_score
            if new_score > best_score:
                best, best_score = current[:], new_score
        else:
            current[i], current[j] = current[j], current[i]
        temp *= 0.995
    return best
