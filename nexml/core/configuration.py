"""NEXML configuration."""

from dataclasses import dataclass
from typing import Literal


@dataclass
class NEXMLConfig:
    task: Literal["classification", "regression"] = "classification"
    drift_alpha: float = 0.05
    effect_size_threshold: float = 0.10
    importance_weight: float = 0.4
    drift_weight: float = 0.4
    error_weight: float = 0.2
    cost_lambda: float = 0.05
    risk_lambda: float = 0.5
    validation_chunks: int = 5
    min_performance_gain: float = 0.005
    metric: str = ""

    auto_tune: bool = True
    # FFT drift only means something when rows are an ordered time series.
    # Off by default; enable it for time-ordered data.
    spectral_drift: bool = False
    bayesian_diagnosis: bool = True
    information_ranking: bool = True
    graph_root_cause: bool = True
    conformal_bounds: bool = True
    label_quality: bool = True

    def resolved_metric(self) -> str:
        if self.metric:
            return self.metric
        return "f1" if self.task == "classification" else "mae"

    def higher_is_better(self) -> bool:
        """F1 is higher-better; MAE/RMSE are lower-better; R² is higher-better."""
        if self.task == "classification":
            return True
        return self.resolved_metric() in ("r2",)
