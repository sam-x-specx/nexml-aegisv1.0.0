"""L3: full mathematical evidence.

v1.0.5: shows whether λ was analysis-driven or default.
"""

from __future__ import annotations


def _gain_ci(v: dict) -> str:
    lo, hi = v.get("gain_ci_lower"), v.get("gain_ci_upper")
    if lo is None or hi is None or lo != lo or hi != hi:
        return ""
    return f" (95% CI {lo:+.4f}, {hi:+.4f})"


def format_expert_diagnostics(report) -> str:
    lines = ["🔬 EXPERT DIAGNOSTICS (L3)", "=" * 60, ""]
    d = report.diagnosis
    meta = report.metadata

    lines.append("1. Top features by evidence score")
    for f in d.get("top_features", []):
        lines.append(
            f"   {f['feature']}: statistic={f.get('statistic', 0):.4f}, "
            f"evidence={f.get('evidence_score', 0):.4f}, "
            f"cause_p={f.get('cause_probability', 'n/a')}"
        )
    lines.append("")

    lines.append("2. Share of drift evidence per feature (Beta-Binomial posterior, normalised)")
    for b in d.get("bayesian_cause_probabilities", [])[:5]:
        lines.append(f"   {b['feature']}: evidence share = {b['cause_probability']:.4f}")
    lines.append("")

    lines.append("3. Information-theoretic ranking")
    for r in d.get("information_ranking", [])[:5]:
        lines.append(
            f"   {r['feature']}: ΔH={r['entropy_change']:.4f}, "
            f"KL={r['kl_divergence']:.4f}, MI={r['mutual_info']:.4f}, "
            f"info_score={r['information_score']:.4f}"
        )
    lines.append("")

    lines.append("4. Graph root-cause PageRank")
    for r in d.get("graph_pagerank", [])[:5]:
        lines.append(f"   {r['feature']}: pagerank={r['pagerank']:.4f}, rank={r['cause_rank']}")
    lines.append("")

    lines.append("5. Multivariate drift signals")
    for k, v in d.get("multivariate_drift", {}).items():
        lines.append(f"   {k}: {v:.4f}")
    lines.append("")

    spectral = d.get("spectral_drift", {})
    if spectral:
        lines.append("6. Spectral (FFT) drift")
        for col, sig in spectral.items():
            lines.append(
                f"   {col}: dist={sig.get('spectral_distance', 0):.4f}, "
                f"entropy_Δ={sig.get('entropy_change', 0):.4f}, "
                f"freq_shift={sig.get('dominant_frequency_shift', 0)}"
            )
        lines.append("")

    label_q = d.get("label_quality", {})
    if label_q:
        lines.append("7. Label quality")
        cs = label_q.get("consistency_score", float("nan"))
        lines.append(
            f"   samples={label_q.get('n_samples', 0)}, "
            f"suspects={label_q.get('n_suspects', 0)} "
            f"({label_q.get('suspect_rate', 0):.2%}), "
            f"consistency={cs:.4f}, verdict={label_q.get('verdict', 'n/a')}"
        )
        for s in label_q.get("top_suspects", [])[:3]:
            lines.append(
                f"   - index {s['index']}: given={s['given_label']}, "
                f"predicted={s['predicted_label']}, conf={s['confidence']:.3f}"
            )
        lines.append("")

    lines.append("8. Validation results with 95% bootstrap confidence intervals")
    for v in report.validation:
        if v.get("recommended"):
            flag = "RECOMMENDED"
        elif v.get("acceptable"):
            flag = "accepted"
        else:
            flag = "rejected"
        lines.append(
            f"   [{flag}] {v['action']}: "
            f"metric={v['metric']:.4f} "
            f"(CI: {v.get('metric_ci_lower', v['metric']):.4f}–{v.get('metric_ci_upper', v['metric']):.4f}), "
            f"gain={v['gain']:+.4f}{_gain_ci(v)}, risk={v['risk']:.4f}, "
            f"cost={v['cost_seconds']:.2f}s, J={v['J']:+.4f}"
        )
    lines.append("")

    lines.append("9. Auto-tuned EGFDR weights")
    lambda_source = meta.get("lambda_source", "unknown")
    if lambda_source == "tuned":
        source_tag = "(analysis-driven)"
    elif lambda_source.startswith("default ("):
        # The string already has parentheses, e.g. "default (no action beat baseline)"
        source_tag = lambda_source.replace("default ", "")
    elif lambda_source.startswith("default"):
        source_tag = "(default)"
    else:
        source_tag = f"({lambda_source})"
    lines.append(f"   λ_cost = {meta.get('lambda_cost', 'n/a')}  {source_tag}")
    lines.append(f"   λ_risk = {meta.get('lambda_risk', 'n/a')}  {source_tag}")
    lines.append(f"   primary_metric = {meta.get('primary_metric', 'n/a')}")
    lines.append(f"   score_on_held_out_reference = {meta.get('baseline_on_reference', 'n/a')}")
    lines.append(f"   score_on_training_data (not a baseline) = {meta.get('baseline_on_training', 'n/a')}")
    lines.append(f"   task = {meta.get('task', 'n/a')}")
    lines.append(f"   n_reference = {meta.get('n_reference', 'n/a')}")
    lines.append(f"   n_new = {meta.get('n_new', 'n/a')}")
    lines.append(f"   n_retrain = {meta.get('n_retrain', 'n/a')}")
    lines.append(f"   n_validation = {meta.get('n_validation', 'n/a')}")
    lines.append(f"   validation_is_independent = {meta.get('validation_is_independent', 'n/a')}")
    lines.append(f"   validation_chunks = {meta.get('validation_chunks', 'n/a')}")
    lines.append("")

    shift = d.get("label_shift", {})
    if shift:
        lines.append("10. Label (target) shift")
        lines.append(
            f"   detected={shift.get('shift_detected')}, "
            f"effect={shift.get('effect_size', float('nan')):.4f}, "
            f"p={shift.get('p_value', float('nan')):.3g}"
        )
        if shift.get("kind") == "classification":
            lines.append(f"   classes={shift.get('classes')}")
            lines.append(f"   reference_rates={[round(x, 4) for x in shift.get('reference_rates', [])]}")
            lines.append(f"   new_rates={[round(x, 4) for x in shift.get('new_rates', [])]}")
        lines.append("")

    errs = meta.get("stage_errors") or []
    if errs:
        lines.append("11. Stages that failed (missing from this report)")
        for e in errs:
            lines.append(f"   - {e}")
        lines.append("")

    lines.append("=" * 60)
    lines.append("END EXPERT DIAGNOSTICS")
    return "\n".join(lines)
