"""Bayesian optimization of NEXML configuration parameters.

v1.0.8: More descriptive lambda_source when tuning fails to improve objective.
"""

from __future__ import annotations

import numpy as np

try:
    import optuna
    _HAS_OPTUNA = True
except ImportError:  # pragma: no cover
    _HAS_OPTUNA = False


_DEFAULT_LAMBDA_COST = 0.05
_DEFAULT_LAMBDA_RISK = 0.5


def tune_lambdas(
    validation_results: list[dict],
    higher_is_better: bool = True,
    n_trials: int = 30,
    seed: int = 42,
    gain_scale: float = 1.0,
) -> dict:
    """Tune λ₁ (cost), λ₂ (risk) to produce EXACTLY ONE clear winner.

    Returns:
        {"lambda_cost": float, "lambda_risk": float, "lambda_source": str}
        where lambda_source is "tuned" or a descriptive "default (...)".
    """
    if not validation_results:
        return _defaults("default (empty validation)")

    if higher_is_better:
        gains = np.array(
            [r["metric"] - r["baseline_metric"] for r in validation_results], dtype=float
        )
    else:
        gains = np.array(
            [r["baseline_metric"] - r["metric"] for r in validation_results], dtype=float
        )
    costs = np.array(
        [min(r["cost_seconds"] / 60.0, 1.0) for r in validation_results], dtype=float
    )
    risks = np.array([r["risk"] for r in validation_results], dtype=float)

    # No action has positive gain → tuning cannot help; return defaults.
    gains = gains / gain_scale
    if not np.any(gains > 0):
        return _defaults("default (no action beat baseline)")

    # Lexicographic objective:
    #   1) Prefer accepted_count == 1 (highest priority)
    #   2) Among configurations with accepted_count == 1, maximize gain
    #   3) If accepted_count != 1, score = -|accepted_count - 1| * penalty
    def objective(lam1: float, lam2: float) -> float:
        J = gains - lam1 * costs - lam2 * risks
        accepted = int((J > 0).sum())
        if accepted == 1:
            # Excellent: one clear winner. Score = its gain.
            return float(gains[J > 0][0])
        if accepted == 0:
            # Bad: nothing works. Score strictly below any 1-accepted solution.
            return -100.0
        # 2+ accepted: heavily penalize, so tuning pushes toward exactly 1.
        accepted_gains = np.sort(gains[J > 0])[::-1]
        best = float(accepted_gains[0])
        return best - 0.1 * (accepted - 1)

    # Baseline: λ = 0 (unpenalized). If tuning can't beat this, stay at 0.
    zero_score = objective(0.0, 0.0)

    if not _HAS_OPTUNA:
        best = {"lambda_cost": 0.0, "lambda_risk": 0.0}
        best_score = zero_score
        for lam1 in np.linspace(0.0, 0.5, 11):
            for lam2 in np.linspace(0.0, 2.0, 11):
                score = objective(float(lam1), float(lam2))
                if score > best_score + 1e-9:
                    best_score = score
                    best = {"lambda_cost": float(lam1), "lambda_risk": float(lam2)}
        if best["lambda_cost"] == 0.0 and best["lambda_risk"] == 0.0:
            return _defaults("default (tuning did not improve objective)")
        return {
            "lambda_cost": best["lambda_cost"],
            "lambda_risk": best["lambda_risk"],
            "lambda_source": "tuned",
        }

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def optuna_obj(trial):
        lam1 = trial.suggest_float("lambda_cost", 0.0, 0.5)
        lam2 = trial.suggest_float("lambda_risk", 0.0, 2.0)
        return objective(lam1, lam2)

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    study.optimize(optuna_obj, n_trials=n_trials, show_progress_bar=False)

    best_lam1 = float(study.best_params["lambda_cost"])
    best_lam2 = float(study.best_params["lambda_risk"])
    best_score = float(study.best_value)

    # If tuning didn't beat λ = 0, return defaults to avoid false "tuned" label.
    if best_score <= zero_score + 1e-9:
        return _defaults("default (tuning did not improve objective)")

    return {"lambda_cost": best_lam1, "lambda_risk": best_lam2, "lambda_source": "tuned"}


def _defaults(source: str) -> dict:
    return {
        "lambda_cost": _DEFAULT_LAMBDA_COST,
        "lambda_risk": _DEFAULT_LAMBDA_RISK,
        "lambda_source": source,
    }
