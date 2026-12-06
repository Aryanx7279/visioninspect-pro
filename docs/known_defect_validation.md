# Known-Defect 5-Scenario Validation Matrix

> **Scope Disclaimer:** This is a targeted five-scenario validation across **20 selected target observations** and is **not** a statistically representative benchmark across all 64 JSON entries (or universal model accuracy). `UNCERTAIN` and `NOT_OBSERVABLE` components are reported separately and excluded from TP/FP/TN/FN calculations.

## Confusion Matrix & Metric Definitions

**Positive Class:** `ABSENT` is the positive class for the confusion matrix and absence-detection metrics.

- **TP (True Positive):** Correctly identified missing (`ABSENT`) components.
- **FP (False Positive):** Present components incorrectly classified as `ABSENT`.
- **TN (True Negative):** Correctly identified `PRESENT` components.
- **FN (False Negative):** Missing components incorrectly classified as `PRESENT`.
- **UNCERTAIN:** Unresolved observations flagged for manual review (not counted as decided predictions).
- **Absence Precision** $= \text{TP} / (\text{TP} + \text{FP})$
- **Selective Absence Recall** $= \text{TP} / (\text{TP} + \text{FN})$ (decided observations only)
- **Operational Absence Recall** $= \text{Confirmed missing detected} / \text{All known missing (incl. unresolved)}$
- **Observation Coverage** $= \text{Decided observations} / \text{Total selected observations}$

## Quantitative Summary

- **Selected Target Observations:** 20 | **Decided Observations:** 19 | **Unresolved (`UNCERTAIN`):** 1 | **Observation Coverage:** 95.0%
- **Confirmed Missing Detections:** 4/5 known missing-component observations (Variant 2's painted-over `large_washer_1` remains `UNCERTAIN`, reducing Operational Absence Recall to 80.0%).
- **Confusion Counts:** TP = 4, TN = 15, FP = 0, FN = 0
- **Absence Precision:** 100.0% (1.000)
- **Selective Absence Recall (Decided Only):** 100.0%
- **Operational Absence Recall (incl. Unresolved):** 80.0%
- **F1-Score (Decided):** 100.0% (1.000)

| Scenario | Component | SV | Expected | Predicted | Score | Outcome |
|---|---|---:|---|---|---:|---|
| SCENARIO 1: TESTCASE1 BASELINE | `hex nut style 1 gradeab_iso-7_BRep_1.021` | 24 | PRESENT / NORMAL | PRESENT / NORMAL | 0.63 | **CORRECT** |
| SCENARIO 1: TESTCASE1 BASELINE | `large_washer_1` | 10 | PRESENT / NORMAL | PRESENT / NORMAL | 0.75 | **CORRECT** |
| SCENARIO 1: TESTCASE1 BASELINE | `hex nut style 1 gradeab_iso-7_BRep_1.017` | 25 | PRESENT / NORMAL | PRESENT / NORMAL | 0.69 | **CORRECT** |
| SCENARIO 1: TESTCASE1 BASELINE | `large_washer_4` | 7 | PRESENT / NORMAL | PRESENT / NORMAL | 0.64 | **CORRECT** |
| SCENARIO 1: TESTCASE1 BASELINE | `hex nut style 1 gradeab_iso-7_BRep_1.020` | 23 | PRESENT / NORMAL | PRESENT / NORMAL | 0.68 | **CORRECT** |
| SCENARIO 1: TESTCASE1 BASELINE | `large_washer_2` | 9 | PRESENT / NORMAL | PRESENT / NORMAL | 0.75 | **CORRECT** |
| SCENARIO 1: TESTCASE1 BASELINE | `hex nut style 1 gradeab_iso-7_BRep_1.018` | 26 | PRESENT / NORMAL | PRESENT / NORMAL | 0.72 | **CORRECT** |
| SCENARIO 1: TESTCASE1 BASELINE | `large_washer_5` | 6 | PRESENT / NORMAL | PRESENT / NORMAL | 0.73 | **CORRECT** |
| SCENARIO 1: TESTCASE1 BASELINE | `hex nut style 1 gradeab_iso-7_BRep_1.019` | 22 | PRESENT / NORMAL | PRESENT / NORMAL | 0.76 | **CORRECT** |
| SCENARIO 2: TESTCASE1 VARIANT 1 | `hex nut style 1 gradeab_iso-7_BRep_1.021` | 24 | ABSENT / NOT_APPLICABLE | ABSENT / NOT_APPLICABLE | 0.13 | **CORRECT** |
| SCENARIO 2: TESTCASE1 VARIANT 1 | `large_washer_1` | 10 | ABSENT / NOT_APPLICABLE | ABSENT / NOT_APPLICABLE | 0.13 | **CORRECT** |
| SCENARIO 2: TESTCASE1 VARIANT 1 | `hex nut style 1 gradeab_iso-7_BRep_1.017` | 25 | PRESENT / NORMAL | PRESENT / NORMAL | 0.69 | **CORRECT** |
| SCENARIO 3: TESTCASE1 VARIANT 2 | `large_washer_1` | 10 | ABSENT / NOT_APPLICABLE | UNCERTAIN / CONDITION_UNCERTAIN | 0.64 | **UNCERTAIN_REVIEW** |
| SCENARIO 3: TESTCASE1 VARIANT 2 | `hex nut style 1 gradeab_iso-7_BRep_1.021` | 24 | PRESENT / NORMAL | PRESENT / NORMAL | 0.75 | **CORRECT** |
| SCENARIO 4: TESTCASE1 VARIANT 3 | `hex nut style 1 gradeab_iso-7_BRep_1.017` | 25 | PRESENT / DAMAGED_OR_DEFACED | PRESENT / DAMAGED_OR_DEFACED | 0.69 | **CORRECT** |
| SCENARIO 4: TESTCASE1 VARIANT 3 | `large_washer_4` | 7 | PRESENT / NORMAL | PRESENT / NORMAL | 0.68 | **CORRECT** |
| SCENARIO 5: TESTCASE2 | `Bolts_M8_2` | 30 | ABSENT / NOT_APPLICABLE | ABSENT / NOT_APPLICABLE | 0.46 | **CORRECT** |
| SCENARIO 5: TESTCASE2 | `Bolts_M8_1` | 31 | ABSENT / NOT_APPLICABLE | ABSENT / NOT_APPLICABLE | 0.39 | **CORRECT** |
| SCENARIO 5: TESTCASE2 | `Bolts_M8_4` | 28 | PRESENT / NORMAL | PRESENT / NORMAL | 0.70 | **CORRECT** |
| SCENARIO 5: TESTCASE2 | `Bolts_M8_3` | 29 | PRESENT / NORMAL | PRESENT / NORMAL | 0.59 | **CORRECT** |