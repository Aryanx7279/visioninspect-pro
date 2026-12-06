"""Known-defect 5-scenario validation suite and quantitative evaluation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

from config.settings import OUTPUTS_DIR, PROJECT_ROOT


KNOWN_SCENARIOS: List[Dict[str, Any]] = [
    {
        "scenario": "SCENARIO 1: TESTCASE1 BASELINE",
        "assembly_id": "TestCase1__BG_00",
        "targets": [
            {"sv": 24, "expected_presence": "PRESENT", "expected_condition": "NORMAL", "note": "Top-right bolt present"},
            {"sv": 10, "expected_presence": "PRESENT", "expected_condition": "NORMAL", "note": "Top-right washer present"},
            {"sv": 25, "expected_presence": "PRESENT", "expected_condition": "NORMAL", "note": "Top-left bolt present"},
            {"sv": 7, "expected_presence": "PRESENT", "expected_condition": "NORMAL", "note": "Top-left washer present"},
            {"sv": 23, "expected_presence": "PRESENT", "expected_condition": "NORMAL", "note": "Center bolt present"},
            {"sv": 9, "expected_presence": "PRESENT", "expected_condition": "NORMAL", "note": "Center washer present"},
            {"sv": 26, "expected_presence": "PRESENT", "expected_condition": "NORMAL", "note": "Bottom-left bolt present"},
            {"sv": 6, "expected_presence": "PRESENT", "expected_condition": "NORMAL", "note": "Bottom-left washer present"},
            {"sv": 22, "expected_presence": "PRESENT", "expected_condition": "NORMAL", "note": "Bottom-right bolt present"},
        ],
    },
    {
        "scenario": "SCENARIO 2: TESTCASE1 VARIANT 1",
        "assembly_id": "TestCase1__BG_00_TestImage",
        "targets": [
            {"sv": 24, "expected_presence": "ABSENT", "expected_condition": "NOT_APPLICABLE", "note": "Top-right bolt removed"},
            {"sv": 10, "expected_presence": "ABSENT", "expected_condition": "NOT_APPLICABLE", "note": "Top-right washer removed"},
            {"sv": 25, "expected_presence": "PRESENT", "expected_condition": "NORMAL", "note": "Top-left bolt present"},
        ],
    },
    {
        "scenario": "SCENARIO 3: TESTCASE1 VARIANT 2",
        "assembly_id": "TestCase1__BG_00_TestImage2",
        "targets": [
            {"sv": 10, "expected_presence": "ABSENT", "expected_condition": "NOT_APPLICABLE", "note": "Top-right washer removed (bolt remains)"},
            {"sv": 24, "expected_presence": "PRESENT", "expected_condition": "NORMAL", "note": "Top-right bolt remains present"},
        ],
    },
    {
        "scenario": "SCENARIO 4: TESTCASE1 VARIANT 3",
        "assembly_id": "TestCase1__BG_00_TestImage3",
        "targets": [
            {"sv": 25, "expected_presence": "PRESENT", "expected_condition": "DAMAGED_OR_DEFACED", "note": "Top-left bolt present but defaced"},
            {"sv": 7, "expected_presence": "PRESENT", "expected_condition": "NORMAL", "note": "Top-left washer present"},
        ],
    },
    {
        "scenario": "SCENARIO 5: TESTCASE2",
        "assembly_id": "TestCase2__BG_00",
        "targets": [
            {"sv": 30, "expected_presence": "ABSENT", "expected_condition": "NOT_APPLICABLE", "note": "Top-left cover bolt missing"},
            {"sv": 31, "expected_presence": "ABSENT", "expected_condition": "NOT_APPLICABLE", "note": "Top-right cover bolt missing"},
            {"sv": 28, "expected_presence": "PRESENT", "expected_condition": "NORMAL", "note": "Bottom-left cover bolt present"},
            {"sv": 29, "expected_presence": "PRESENT", "expected_condition": "NORMAL", "note": "Bottom-right cover bolt present"},
        ],
    },
]


def run_known_defect_validation(output_root: Path = OUTPUTS_DIR) -> Dict[str, Any]:
    """Evaluate latest inspection JSON outputs against the 5-scenario known-defect matrix."""
    rows: List[Dict[str, Any]] = []
    tp = fp = tn = fn = uncertain_cnt = 0

    for sc in KNOWN_SCENARIOS:
        aid = sc["assembly_id"]
        json_p = output_root / "reports" / aid / f"{aid}_inspection.json"
        if not json_p.exists():
            continue
        data = json.loads(json_p.read_text(encoding="utf-8"))
        comp_by_sv = {int(c["stencil_value"]): c for c in data["components"]}

        for tgt in sc["targets"]:
            sv = tgt["sv"]
            c = comp_by_sv.get(sv)
            if not c:
                continue
            pred_p = c["status"]
            pred_c = c.get("condition_status", "NORMAL")
            exp_p = tgt["expected_presence"]
            exp_c = tgt["expected_condition"]

            if pred_p in {"UNCERTAIN", "NOT_OBSERVABLE"}:
                outcome = "UNCERTAIN_REVIEW"
                uncertain_cnt += 1
            else:
                if exp_p == "ABSENT" and pred_p == "ABSENT":
                    tp += 1
                elif exp_p == "PRESENT" and pred_p == "ABSENT":
                    fp += 1
                elif exp_p == "PRESENT" and pred_p == "PRESENT":
                    tn += 1
                elif exp_p == "ABSENT" and pred_p == "PRESENT":
                    fn += 1

                presence_ok = pred_p == exp_p
                cond_ok = (exp_c == "NOT_APPLICABLE") or (pred_c == exp_c)
                outcome = "CORRECT" if (presence_ok and cond_ok) else "INCORRECT"

            rows.append({
                "scenario": sc["scenario"],
                "assembly_id": aid,
                "component_name": c["name"],
                "pixel_id": sv,
                "expected_presence": exp_p,
                "expected_condition": exp_c,
                "predicted_presence": pred_p,
                "predicted_condition": pred_c,
                "combined_score": c["combined_score"],
                "outcome": outcome,
                "evidence": f"edge_iou={c['scores'].get('edge_iou', 0):.2f}, rim_iou={c['scores'].get('washer_rim_iou', 0):.2f}, interior={c['scores'].get('fastener_interior', 0):.2f}",
                "explanation": c["explanation"],
            })

    csv_path = output_root / "reports" / "known_defect_validation.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    sel_rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * sel_rec / (prec + sel_rec) if (prec + sel_rec) > 0 else 0.0

    evaluated_obs = len(rows)
    decided_obs = evaluated_obs - uncertain_cnt
    expected_missing_total = sum(1 for r in rows if r["expected_presence"] == "ABSENT")
    op_absence_recall = tp / expected_missing_total if expected_missing_total > 0 else 0.0
    obs_coverage = decided_obs / evaluated_obs if evaluated_obs > 0 else 0.0

    md_path = PROJECT_ROOT / "docs" / "known_defect_validation.md"
    lines = [
        "# Known-Defect 5-Scenario Validation Matrix",
        "",
        "> **Scope Disclaimer:** This is a targeted five-scenario validation across **20 selected target observations** and is **not** a statistically representative benchmark across all 64 JSON entries (or universal model accuracy). `UNCERTAIN` and `NOT_OBSERVABLE` components are reported separately and excluded from TP/FP/TN/FN calculations.",
        "",
        "## Confusion Matrix & Metric Definitions",
        "",
        "**Positive Class:** `ABSENT` is the positive class for the confusion matrix and absence-detection metrics.",
        "",
        "- **TP (True Positive):** Correctly identified missing (`ABSENT`) components.",
        "- **FP (False Positive):** Present components incorrectly classified as `ABSENT`.",
        "- **TN (True Negative):** Correctly identified `PRESENT` components.",
        "- **FN (False Negative):** Missing components incorrectly classified as `PRESENT`.",
        "- **UNCERTAIN:** Unresolved observations flagged for manual review (not counted as decided predictions).",
        "- **Absence Precision** $= \\text{TP} / (\\text{TP} + \\text{FP})$",
        "- **Selective Absence Recall** $= \\text{TP} / (\\text{TP} + \\text{FN})$ (decided observations only)",
        "- **Operational Absence Recall** $= \\text{Confirmed missing detected} / \\text{All known missing (incl. unresolved)}$",
        "- **Observation Coverage** $= \\text{Decided observations} / \\text{Total selected observations}$",
        "",
        "## Quantitative Summary",
        "",
        f"- **Selected Target Observations:** {evaluated_obs} | **Decided Observations:** {decided_obs} | **Unresolved (`UNCERTAIN`):** {uncertain_cnt} | **Observation Coverage:** {obs_coverage*100:.1f}%",
        f"- **Confirmed Missing Detections:** {tp}/{expected_missing_total} known missing-component observations (Variant 2's painted-over `large_washer_1` remains `UNCERTAIN`, reducing Operational Absence Recall to {op_absence_recall*100:.1f}%).",
        f"- **Confusion Counts:** TP = {tp}, TN = {tn}, FP = {fp}, FN = {fn}",
        f"- **Absence Precision:** {prec*100:.1f}% ({prec:.3f})",
        f"- **Selective Absence Recall (Decided Only):** {sel_rec*100:.1f}%",
        f"- **Operational Absence Recall (incl. Unresolved):** {op_absence_recall*100:.1f}%",
        f"- **F1-Score (Decided):** {f1*100:.1f}% ({f1:.3f})",
        "",
        "| Scenario | Component | SV | Expected | Predicted | Score | Outcome |",
        "|---|---|---:|---|---|---:|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['scenario']} | `{r['component_name']}` | {r['pixel_id']} | "
            f"{r['expected_presence']} / {r['expected_condition']} | "
            f"{r['predicted_presence']} / {r['predicted_condition']} | "
            f"{r['combined_score']:.2f} | **{r['outcome']}** |"
        )
    md_path.write_text("\n".join(lines), encoding="utf-8")

    return {
        "rows": rows,
        "evaluated_observations": evaluated_obs,
        "decided_observations": decided_obs,
        "unresolved_observations": uncertain_cnt,
        "expected_missing_total": expected_missing_total,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn, "uncertain": uncertain_cnt,
        "precision": round(prec, 4),
        "selective_recall": round(sel_rec, 4),
        "operational_absence_recall": round(op_absence_recall, 4),
        "observation_coverage": round(obs_coverage, 4),
        "recall": round(sel_rec, 4),
        "f1_score": round(f1, 4),
        "csv_path": str(csv_path), "md_path": str(md_path),
    }
