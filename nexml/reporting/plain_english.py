"""L1: natural-language executive summary."""

from __future__ import annotations


def build_plain_english(report) -> str:
    lines = ["PLAIN ENGLISH SUMMARY", "=" * 40, ""]
    meta = report.metadata
    is_regression = meta.get("task", "classification") == "regression"

    top = report.diagnosis.get("top_features", [])
    if top:
        names = [f["feature"] for f in top[:3]]
        lines.append(f"What changed: the features {', '.join(repr(n) for n in names)} shifted significantly.")
        bayes = report.diagnosis.get("bayesian_cause_probabilities", [])
        if bayes:
            # This is each feature's share of the measured univariate drift
            # evidence, not a causal probability, so word it that way.
            p = bayes[0]["cause_probability"]
            if len(top) == 1:
                lines.append(f"Main driver: {bayes[0]['feature']!r} (the only feature with significant drift).")
            else:
                lines.append(f"Main driver: {bayes[0]['feature']!r} (≈{p:.0%} of the measured drift evidence).")
    else:
        lines.append("What changed: no significant feature drift detected.")

    shift = report.diagnosis.get("label_shift", {})
    if shift.get("shift_detected"):
        if shift.get("kind") == "classification" and len(shift.get("classes", [])) == 2:
            lines.append(
                f"Label shift: the rate of class {shift['classes'][1]!r} changed from "
                f"{shift['reference_rates'][1]:.1%} to {shift['new_rates'][1]:.1%}."
            )
        elif shift.get("kind") == "regression":
            lines.append(
                f"Label shift: the target mean changed from {shift['reference_mean']:.3g} "
                f"to {shift['new_mean']:.3g}."
            )
        else:
            lines.append("Label shift: the class distribution changed significantly.")

    label_q = report.diagnosis.get("label_quality", {})
    if label_q and label_q.get("n_suspects", 0) > 0:
        lines.append(
            f"Label concern: {label_q['n_suspects']} suspected mislabeled samples "
            f"({label_q.get('suspect_rate', 0):.1%})."
        )

    accepted = [v for v in report.validation if v.get("acceptable")]
    rejected = [v for v in report.validation if not v.get("acceptable")]
    metric_name = meta.get("primary_metric", "metric").upper()

    def _ok(x):
        return x is not None and x == x

    baseline_ref = meta.get("baseline_on_reference")
    bm = meta.get("baseline_metric")
    if _ok(baseline_ref):
        lines.append(f"Reference {metric_name} (held-out reference data): {baseline_ref:.3f}")
    if _ok(bm):
        lines.append(f"Current {metric_name} (new production data): {bm:.3f}")
        if _ok(baseline_ref):
            drop = (baseline_ref - bm) if meta.get("higher_is_better", True) else (bm - baseline_ref)
            if drop > 0.05:
                lines.append(f"⚠️  Warning: performance dropped in production ({metric_name} change: {drop:.3f}).")

    lines.append("")
    if accepted:
        best = accepted[0]
        verb = "reduced" if is_regression else "improved"
        prec = 2 if is_regression else 3
        gain_txt = f"gain {best['gain']:+.{prec}f}"
        if _ok(best.get("gain_ci_lower")):
            gain_txt += f", 95% CI of gain {best['gain_ci_lower']:+.{prec}f} to {best['gain_ci_upper']:+.{prec}f}"
        lines.append(
            f"What to do: {best['action']} is validated. "
            f"It {verb} {metric_name} from {best['baseline_metric']:.{prec}f} to {best['metric']:.{prec}f} "
            f"({gain_txt})."
        )
        if rejected:
            names = ", ".join(r["action"] for r in rejected[:3])
            lines.append(f"What NOT to do: {names} — not enough validated improvement.")
    else:
        lines.append("What to do: no candidate passed validation. Investigate data pipeline or collect more labels.")
        lq = report.diagnosis.get("label_quality", {})
        if lq.get("verdict") == "poor":
            lines.append(
                f"→ Root cause suspected: LABEL QUALITY IS POOR "
                f"({lq.get('suspect_rate', 0):.1%} of labels suspect). "
                f"Fix labeling before retraining."
            )
        elif report.diagnosis.get("quality_issues"):
            issues = {q["issue"] for q in report.diagnosis["quality_issues"]}
            if "missing_value_increase" in issues:
                lines.append("→ Root cause suspected: MISSINGNESS INCREASE. Investigate data source.")
            elif "unseen_categories" in issues:
                lines.append("→ Root cause suspected: UNSEEN CATEGORIES. Review encoding.")

    errs = report.diagnosis.get("stage_errors") or meta.get("stage_errors")
    if errs:
        lines.append("")
        lines.append(f"⚠️  {len(errs)} analysis stage(s) failed and are missing from this report (see L3).")

    lines.append("")
    lines.append(f"Verdict: {report.validation_status.upper()}. Developer approval required before deployment.")
    return "\n".join(lines)
