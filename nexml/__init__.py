"""NEXML — Nonlinear Evolutionary eXtensible Mathematical Learning.

NEXML v1.0.0 "Aegis"
Model-agnostic ML failure diagnosis, label quality analysis,
and validated recovery. Works for classification and regression.

Quickstart:
    >>> from nexml import NEXML
    >>> engine = NEXML(model=trained_model, task="classification")
    >>> engine.fit(reference_data=X_train, reference_target=y_train)
    >>> report = engine.analyze(
    ...     new_data=X_new, new_target=y_new,
    ...     recent_labeled_data=X_recent, recent_labeled_target=y_recent,
    ...     validation_data=X_val, validation_target=y_val,
    ... )
    >>> print(report.plain_english)
"""

from nexml.core.engine import NEXML
from nexml.core.configuration import NEXMLConfig

__version__ = "1.0.0"
__codename__ = "Aegis"
__author__ = "NEXML Research"
__license__ = "MIT"

__all__ = ["NEXML", "NEXMLConfig", "__version__", "__codename__"]