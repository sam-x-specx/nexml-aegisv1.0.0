<<<<<<< HEAD
# NEXML v1.0.0 — Aegis
=======
# NEXML v1.0.0 — "Aegis"
>>>>>>> 163dcb8c58b8042027ea5b044e4e4c91bceebfa2

**Nonlinear Evolutionary eXtensible Mathematical Learning**

A model-agnostic machine learning reliability and recovery framework for **classification and regression**.

NEXML Aegis helps identify machine learning failures, investigate data and label-quality issues, diagnose potential causes, and evaluate corrective actions using held-out validation.

---

## Installation

Install NEXML using pip:

```bash
pip install nexml
```

## Key Features

NEXML Aegis provides six major capabilities:

### 1. Drift Detection

Identifies changes in incoming data using:

- Kolmogorov–Smirnov (KS) tests
- Chi-square drift detection
- PCA and SVD multivariate drift analysis
- FFT spectral drift analysis
- Missing-value detection
- Unseen-category detection

### 2. Failure Diagnosis

Investigates potential contributors to model degradation using:

- Bayesian cause probabilities
- Information-theoretic ranking
- Graph-based PageRank analysis
- Segment-level analysis

### 3. Label Quality Analysis

Investigates potential target-label quality issues using:

- Confidence-learning noise detection for classification
- Residual-quantile detection for regression
- k-Nearest Neighbors (kNN) consistency analysis

### 4. Validated Recovery

Evaluates six candidate corrective actions and compares their performance using held-out validation data.

### 5. Recovery Validation

Uses the EGFDR objective:

\[
J(a) = gain - \lambda_1 \cdot cost - \lambda_2 \cdot risk
\]

Recovery decisions incorporate:

- Performance improvement
- Recovery cost
- Estimated risk
- 95% bootstrap confidence intervals
- Task-aware metric direction

### 6. Progressive Reporting

Provides three levels of diagnostic reporting:

| Level | Description |
|---|---|
| L1 | Plain-English diagnostic verdict |
| L2 | Engineering summary and recommendations |
| L3 | Detailed mathematical diagnostics |

---

## Quickstart

### Classification

```python
from nexml import NEXML

# Initialize NEXML
engine = NEXML(
    model=trained_model,
    task="classification"
)

# Learn the reference data
engine.fit(
    reference_data=X_train,
    reference_target=y_train
)

# Analyze incoming data
report = engine.analyze(
    new_data=X_new,
    new_target=y_new
)

# L1: Plain-English verdict
print(report.plain_english)

# L2: Engineering report
print(report.summary())

# L3: Expert mathematical diagnostics
report.expert_diagnostics()
```

### Regression

```python
from nexml import NEXML

# Initialize NEXML
engine = NEXML(
    model=regressor,
    task="regression"
)

# Learn the reference data
engine.fit(
    reference_data=X_train,
    reference_target=y_train
)

# Analyze incoming data
report = engine.analyze(
    new_data=X_new,
    new_target=y_new
)

# Display diagnostic verdict
print(report.plain_english)
```

Example verdict:

```text
Reduced MAE from 18432.51 to 12104.77
```

*The model, training data, and new data variables in these examples should be supplied by the user.*

---

## How NEXML Works

NEXML follows a diagnostic and recovery workflow:

1. **Reference Learning** — Establishes a reference from training data and its targets.
2. **Monitoring and Detection** — Analyzes new data for drift and distribution changes.
3. **Failure Diagnosis** — Investigates possible contributors to model degradation.
4. **Label Quality Analysis** — Identifies potentially problematic labels.
5. **Recovery Evaluation** — Compares candidate corrective actions.
6. **Validation** — Evaluates recovery candidates on held-out data.
7. **Reporting** — Produces L1, L2, and L3 diagnostic reports.

---

## Supported Tasks

| Task | Support |
|---|---|
| Classification | Yes |
| Regression | Yes |
| Feature Drift Analysis | Yes |
| Label Quality Analysis | Yes |
| Recovery Evaluation | Yes |
| Held-out Validation | Yes |

---

## Technology Stack

- Python
- NumPy
- Pandas
- SciPy
- Scikit-learn

---

## Project Information

**Project:** NEXML Aegis  
**Version:** 1.0.0  
**License:** MIT  
**Repository:** [GitHub — NEXML Aegis](https://github.com/sam-x-specx/nexml-aegisv1.0.0)

---

## License

This project is licensed under the MIT License.

See the [LICENSE](LICENSE) file for details.

---

**NEXML Aegis — Diagnose. Validate. Recover.**
