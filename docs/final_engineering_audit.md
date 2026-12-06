# Final Engineering Audit (`docs/final_engineering_audit.md`)

## 1. Audit Baseline (`VISIONINSPECT_PRO_Final_Submission.pdf` v1)

An end-to-end technical audit was performed on the existing `VISIONINSPECT PRO` codebase, `dataset/` (5 inspection pairs across `TestCase1` and `TestCase2`), and the baseline submission PDF.

### Discovered Defects & Root Causes

| # | Area | Baseline Defect Observed | Root Cause | Fix Implemented |
|---|---|---|---|---|
| 1 | **Observability vs. Uncertainty** | Empty-mask and micro-sliver components (`18–24` per assembly) were lumped into `UNCERTAIN` alongside ambiguous observable parts. | `component_detector.py` lacked an explicit `NOT_OBSERVABLE` status distinct from `UNCERTAIN`. | Added explicit `NOT_OBSERVABLE` status for empty masks (`0 px`), micro-slivers (`< 450 px` or `< 18 px`), and sparse disconnected fragments (`< 8%` fill ratio). |
| 2 | **Verdict Consistency** | `TestCase1__BG_00` and `TestCase1__BG_00_TestImage3` previously reported `FAIL` with `0` absent components. | `deviation_analyzer.py` / `decision_engine.py` triggered `FAIL` on uncalibrated 2D contour bbox differences (`misaligned_cnt > 0`) rather than true component absence or damage. | Unified `decision_engine.py` so `FAIL` requires confirmed `ABSENT` or `DAMAGED_OR_DEFACED`, while uncalibrated 2D deviations are reported separately. |
| 3 | **Defaced Bolt vs. Missing Bolt** | `BG_00_TestImage3` (defaced top-left bolt `SV=25`) was not distinguished from normal or missing bolts. | No physical condition assessment existed separate from presence detection. | Added `condition_status` (`NORMAL`, `DAMAGED_OR_DEFACED`, `CONDITION_UNCERTAIN`, `NOT_APPLICABLE`) inspecting eroded fastener interior dark fraction & chromatic anomaly (`SV=25`: `dark_frac=0.78`, `chroma=15.4`). |
| 4 | **Empty Mounting Holes (`TestCase2`)** | Missing top cover bolts (`Bolts_M8_1`, `Bolts_M8_2`) in `TestCase2/BG_00.png` were classified `UNCERTAIN` instead of `ABSENT`. | Circular mounting hole rims yielded `edge_iou ≈ 0.44` and `ssim ≈ 0.75`, masking the absence of a 3D bolt head. | Added `fastener_interior` scoring on the `40%`-eroded fastener core; empty smooth holes (`int=0.21–0.45`, `edge_iou=0.44–0.45`) are separated from installed hex bolts (`int=0.61–0.95`). |
| 5 | **Washer-under-Bolt Overlap (`TestImage2`)** | `BG_00_TestImage2.png` (top-right washer removed, bolt present) classified `large_washer_1` (`SV=10`) as `PRESENT`. | `detect_components` evaluated the full rectangular bbox of `large_washer_1`, which encloses the installed bolt (`SV=24`). | Added annular outer-rim evaluation (`washer_rim_iou`, `annular_grad`), dropping `SV=10` on `TestImage2` from `PRESENT` (`0.64`) to `UNCERTAIN` (`rim=0.47`) for manual review. |
| 6 | **Registration Quality Gating** | All 5 pairs were labeled `GOOD` based solely on `ecc_cc >= 0.48`. | No geometric alignment residual check or SIFT fallback existed. | Added SIFT+RANSAC fallback, `ecc_converged` flag, and Foreground Chamfer Edge Residual (`mean_edge_residual_px`); `TestCase1__BG_00_TestImage` (`7.65 px`) and `TestCase2__BG_00` (`6.39 px`) are now conservatively graded `ACCEPTABLE`. |
| 7 | **Probability Language** | `confidence` was presented without clarifying its heuristic nature. | Matching scores were linearly rescaled into `[0, 1]` without statistical calibration. | Renamed to `heuristic_confidence` and documented explicitly as an uncalibrated multi-cue evidence score. |

---

## 2. Registration Quality Assessment and Acceptance Criteria

Inspection of `src/image_registration.py` and `config/settings.py` confirms the following actual registration thresholds:

1. **Feature-Based Registration (`ORB + RANSAC` with `SIFT` fallback):**
   - Configured in `RegistrationConfig`: `min_good_matches = 12`, `min_inliers = 10`, `min_inlier_ratio_good = 0.35`, `max_reproj_error_good = 4.5 px`.
   - Across all 5 dataset scenarios, ORB and SIFT yielded **0 RANSAC inliers** (`orb_matching_status = INSUFFICIENT`) due to the CAD-to-Real material/color domain gap (blue/yellow synthetic CAD vs. uniform matte gray painted metal).
2. **Gradient-Domain ECC Fallback (`ECC_GRADIENT_FALLBACK`):**
   - When feature correspondence fails, the pipeline automatically invokes `cv2.findTransformECC` on smoothed Sobel gradient magnitude maps (`ecc_iterations = 150`, `ecc_eps = 1e-5`).
   - **Provisional / Diagnostic Acceptance Criteria** (implemented in `register_cad_to_real`):
     - `GOOD`: `ecc_converged == True`, `ecc_correlation >= 0.60`, and `mean_edge_residual_px <= 3.5 px` (tight planar Chamfer edge alignment).
     - `ACCEPTABLE`: `ecc_correlation >= 0.34` and `mean_edge_residual_px <= 9.0 px` (moderate alignment; local 3D parallax present).
     - `POOR`: `ecc_correlation >= 0.22` (downgrades all component decisions to `UNCERTAIN`).
     - `FAILED`: No plausible homography or `ecc_correlation < 0.22` (downgrades all component decisions to `UNCERTAIN`).
   - **Important Distinction:** ECC optimization convergence (`ecc_converged = True`) does **not** prove accurate 3D alignment. A global 2D homography cannot model out-of-plane 3D depth parallax; therefore, ECC fallback grading is a **provisional geometric diagnostic** combining gradient correlation with the post-warp Foreground Chamfer Edge Residual (`2.87–7.65 px` across the 5 scenarios) and visual overlay verification.

---

## 3. Remaining Known Limitations

1. **Painted-Over Washer Edge (`TestImage2`):** Direct pixel-level forensic inspection of `TestCase1__BG_00_TestImage2` (`SV=10 large_washer_1`) confirmed that the digital paint-over darkened the washer annulus (`mean=90.9` vs plate `104.7`, `contrast=-13.7`), creating an artificial patch-edge gradient (`rim_iou=0.446` raw / `0.47` aligned, `annular_grad=0.96`). Because reliable automatic absence classification is not justified without fabricating thresholds, `large_washer_1` is retained as `UNCERTAIN / CONDITION_UNCERTAIN` (`REVIEW REQUIRED`), yielding `4/5` confirmed missing detections (`80%` operational absence recall, `100%` selective recall on `19/20` decided observations).
2. **Registration Diagnostics Separation:** All 5 scenarios use `ECC_GRADIENT_FALLBACK` with `0` ORB/SIFT RANSAC inliers; registration status is now gated by both `ecc_converged`, `ecc_correlation`, and `mean_edge_residual_px` (`<= 3.5 px` for `GOOD`, otherwise `ACCEPTABLE`), with explicit `orb_matching_status` and `visual_overlay_assessment` fields.
3. **Single-View 2D Occlusion:** `18/32` components in `TestCase1` and `24/32` in `TestCase2` are `NOT_OBSERVABLE` from a single frontal 2D view; multi-view RGB-D/3D inspection is required for full assembly coverage (see `docs/future_3d_inspection_architecture.md`).
4. **No Complete Ground-Truth File:** Only the 5 known-defect scenarios (`20` selected target observations) have verified ground truth; full-assembly statistical benchmarking requires per-part ground-truth labels.
