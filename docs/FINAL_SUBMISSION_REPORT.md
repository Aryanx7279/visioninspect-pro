# VISIONINSPECT PRO — Final Engineering Submission Report

**Compiled PDF Package:** [VISIONINSPECT_PRO_Final_Submission.pdf](../outputs/reports/VISIONINSPECT_PRO_Final_Submission.pdf)  
**Engineering Audit:** [final_engineering_audit.md](final_engineering_audit.md)  
**Component Inventory:** [component_inventory.csv](component_inventory.csv)  
**Known-Defect Validation:** [known_defect_validation.md](known_defect_validation.md)

---

## 1. Dataset Overview
![Dataset Overview Grid](../outputs/annotated/dataset_overview_grid.png)

## 2. Batch Inspection Results (Latest Verified Run)
| Assembly ID | Expected | Present | Absent | Uncertain | NotObs | Defaced | Reg | Verdict | Runtime |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| `TestCase1__BG_00` | 32 | 13 | 0 | 1 | 18 | 0 | `GOOD` | **REVIEW REQUIRED** | 16.35s |
| `TestCase1__BG_00_TestImage` | 32 | 10 | 2 | 2 | 18 | 0 | `ACCEPTABLE` | **FAIL** | 15.43s |
| `TestCase1__BG_00_TestImage2` | 32 | 12 | 0 | 2 | 18 | 0 | `GOOD` | **REVIEW REQUIRED** | 15.41s |
| `TestCase1__BG_00_TestImage3` | 32 | 12 | 0 | 2 | 18 | 1 | `GOOD` | **FAIL** | 15.51s |
| `TestCase2__BG_00` | 32 | 6 | 2 | 0 | 24 | 0 | `ACCEPTABLE` | **FAIL** | 10.59s |

## 3. Quantitative Evaluation (Targeted 5-Scenario Validation — ABSENT = Positive Class)
- **Selected Target Observations:** 20 | **Decided:** 19 | **Unresolved (`UNCERTAIN`):** 1 | **Observation Coverage:** 95%
- **TP:** 4 | **TN:** 15 | **FP:** 0 | **FN:** 0
- **Absence Precision:** 100% | **Selective Absence Recall:** 100% | **Operational Absence Recall:** 80% | **F1-Score:** 100%

## 4. Visual Inspection Outputs
### TestCase1 Baseline (`TestCase1__BG_00`)
![TestCase1 Baseline](../outputs/annotated/TestCase1__BG_00/comparison_result.png)

### TestCase1 Variant 1 (`TestCase1__BG_00_TestImage`)
![TestCase1 Variant 1](../outputs/annotated/TestCase1__BG_00_TestImage/comparison_result.png)

### TestCase1 Variant 2 (`TestCase1__BG_00_TestImage2`)
![TestCase1 Variant 2](../outputs/annotated/TestCase1__BG_00_TestImage2/comparison_result.png)

### TestCase1 Variant 3 (`TestCase1__BG_00_TestImage3`)
![TestCase1 Variant 3](../outputs/annotated/TestCase1__BG_00_TestImage3/comparison_result.png)

### TestCase2 (`TestCase2__BG_00`)
![TestCase2](../outputs/annotated/TestCase2__BG_00/comparison_result.png)
