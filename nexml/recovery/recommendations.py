"""Map diagnosis evidence to candidate corrective actions."""

from __future__ import annotations


def generate_candidate_actions(diagnosis: dict, task: str = "classification") -> list[str]:
    actions = set()
    for issue in diagnosis.get("quality_issues", []):
        if issue["issue"] == "missing_value_increase":
            actions.add("impute_adjust")
        if issue["issue"] == "unseen_categories":
            actions.add("encoding_revision")

    top_features = diagnosis.get("top_features", [])
    if top_features and top_features[0].get("evidence_score", 0) > 0.5:
        actions.add("retrain_recent")

    if diagnosis.get("degraded_segments"):
        actions.add("segment_specific_handling")

    label_quality = diagnosis.get("label_quality", {})
    if label_quality.get("verdict") in ("poor", "moderate"):
        actions.add("label_cleanup")

    if task == "classification":
        actions.add("recalibrate")
    return sorted(actions)
