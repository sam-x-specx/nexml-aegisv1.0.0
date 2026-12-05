# NEXML v1.0.0 — "Aegis"

**Nonlinear Evolutionary eXtensible Mathematical Learning**

Model-agnostic ML failure diagnosis, label quality analysis, and validated recovery — for **classification and regression**.

```bash
pip install nexml
```

## Quickstart (classification)

```python
from nexml import NEXML

engine = NEXML(model=trained_model, task="classification")
engine.fit(reference_data=X_train, reference_target=y_train)
report = engine.analyze(new_data=X_new, new_target=y_new)

print(report.plain_english)         # L1: one-sentence verdict
print(report.summary())             # L2: engineering report
report.expert_diagnostics()         # L3: full math
```

## Quickstart (regression)

```python
engine = NEXML(model=regressor, task="regression")
engine.fit(reference_data=X_train, reference_target=y_train)
report = engine.analyze(new_data=X_new, new_target=y_new)
print(report.plain_english)   # "reduced mae from 18432.51 to 12104.77"
```

## What it does

1. **Detection** — KS/chi-square drift, PCA/SVD multivariate drift, FFT spectral drift, missingness, unseen categories.
2. **Diagnosis** — Bayesian cause probabilities, information-theoretic ranking, graph PageRank, segment analysis.
3. **Label Quality** — confidence-learning noise detection (classification) / residual-quantile detection (regression), kNN consistency.
4. **Recovery** — 6 candidate corrective actions, validated on held-out data.
5. **Validation** — EGFDR objective `J(a) = gain − λ₁·cost − λ₂·risk`, 95% bootstrap CIs, task-aware metric direction.
6. **Reporting** — three progressive layers (L1 / L2 / L3).

## License

MIT
