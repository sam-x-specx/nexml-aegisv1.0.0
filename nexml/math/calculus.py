"""Calculus: derivatives, integrals, cumulative error analysis."""

from __future__ import annotations

import numpy as np


def numerical_derivative(y: np.ndarray, x: np.ndarray | None = None) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if len(y) < 2:
        return np.zeros_like(y)
    if x is None:
        return np.gradient(y)
    return np.gradient(y, np.asarray(x, dtype=float))


def numerical_partial_derivatives(f, point: np.ndarray, h: float = 1e-5) -> np.ndarray:
    point = np.asarray(point, dtype=float)
    grad = np.zeros_like(point)
    for i in range(len(point)):
        e = np.zeros_like(point)
        e[i] = h
        grad[i] = (f(point + e) - f(point - e)) / (2 * h)
    return grad


def trapezoidal_integral(y: np.ndarray, x: np.ndarray | None = None) -> float:
    y = np.asarray(y, dtype=float)
    if len(y) == 0:
        return 0.0
    if x is None:
        x = np.arange(len(y), dtype=float)
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def cumulative_error_integral(
    errors: np.ndarray, reference_errors: np.ndarray | None = None
) -> dict:
    errors = np.asarray(errors, dtype=float)
    integral = trapezoidal_integral(errors)
    deriv = numerical_derivative(errors)
    peak_rate = float(np.max(np.abs(deriv))) if len(deriv) else 0.0
    if reference_errors is not None and len(reference_errors) > 0:
        ref_integral = trapezoidal_integral(np.asarray(reference_errors, dtype=float))
        ratio = integral / ref_integral if ref_integral != 0 else float("inf")
    else:
        ratio = float("nan")
    return {
        "integral": integral,
        "peak_rate_of_change": peak_rate,
        "ratio_vs_reference": ratio,
    }
