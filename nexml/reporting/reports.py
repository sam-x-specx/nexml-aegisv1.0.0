"""Structured report objects.

v1.0.5: distinguishes RECOMMENDED (single winner) from accepted (met the bar).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field


@dataclass
class NEXMLReport:
    diagnosis: dict
    recommendations: list[str]
    validation: list[dict]
    validation_status: str
    summary_text: str = ""
    plain_english: str = ""
    metadata: dict = field(default_factory=dict)

    def summary(self) -> str:
        return self.summary_text

    def expert_diagnostics(self) -> str:
        from nexml.reporting.expert_diagnostics import format_expert_diagnostics
        return format_expert_diagnostics(self)

    def to_dict(self) -> dict:
        return {
            "diagnosis": self.diagnosis,
            "recommendations": self.recommendations,
            "validation": self.validation,
            "validation_status": self.validation_status,
            "plain_english": self.plain_english,
            "metadata": self.metadata,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

    @property
    def recommended_action(self) -> dict | None:
        """Return the single recommended action, or None if rejected."""
        for v in self.validation:
            if v.get("recommended"):
                return v
        return None


def _gain_ci(v: dict) -> str:
    lo, hi = v.get("gain_ci_lower"), v.get("gain_ci_upper")
    if lo is None or hi is None or lo != lo or hi != hi:
        return ""
    return f" [95% CI {lo:+.4f}, {hi:+.4f}]"


def build_report(
    diagnosis: dict, recommendations: list[str], validation: list[dict]
) -> NEXMLReport:
    accepted = [v for v in validation if v.get("acceptable")]
    status = "validated" if accepted else "rejected"

    # v1.0.5: mark exactly one action as recommended (highest J among accepted)
    recommended_action = None
    if accepted:
        recommended_action = accepted[0]["action"]
        for v in validation:
            v["recommended"] = (v["action"] == recommended_action)

    lines = ["NEXML Model Reliability Report", "=" * 40, "", "Diagnosis:"]
    if diagnosis.get("top_features"):
        for f in diagnosis["top_features"][:5]:
            lines.append(
                f"  - {f['feature']}: drift={f.get('statistic', 0):.3f}, "
                f"evidence={f.get('evidence_score', 0):.3f}"
            )
    else:
        lines.append("  - No significant feature drift detected.")

    label_q = diagnosis.get("label_quality", {})
    if label_q:
        lines.append("")
        lines.append("Label quality:")
        lines.append(
            f"  - suspects: {label_q.get('n_suspects', 0)} "
            f"({label_q.get('suspect_rate', 0):.1%}), "
            f"verdict={label_q.get('verdict', 'n/a')}"
        )

    shift = diagnosis.get("label_shift", {})
    if shift.get("shift_detected"):
        lines.append("")
        lines.append(
            f"Label shift: detected (effect={shift.get('effect_size', 0):.3f}, "
            f"p={shift.get('p_value', 1):.2g})"
        )

    if diagnosis.get("quality_issues"):
        lines.append("")
        lines.append("Data quality issues:")
        for q in diagnosis["quality_issues"][:5]:
            lines.append(f"  - {q['feature']}: {q['issue']}")

    lines.append("")
    lines.append("Candidate recovery actions (raw):")
    for r in recommendations:
        lines.append(f"  - {r}")

    lines.append("")
    lines.append("Validation results (ranked by J):")
    for v in validation:
        if v.get("recommended"):
            flag = "RECOMMENDED"
        elif v.get("acceptable"):
            flag = "accepted"
        else:
            flag = "rejected"
        lines.append(
            f"  [{flag}] {v['action']}: metric={v['metric']:.4f} "
            f"(baseline={v['baseline_metric']:.4f}, gain={v['gain']:+.4f}{_gain_ci(v)}, "
            f"risk={v['risk']:.4f}, J={v['J']:+.4f})"
        )

    lines.append("")
    lines.append(f"Validation status: {status}")

    return NEXMLReport(
        diagnosis=diagnosis,
        recommendations=recommendations,
        validation=validation,
        validation_status=status,
        summary_text="\n".join(lines),
    )
