# Known Limitations

1. **No Machine-Readable Ground Truth:** The supplied dataset contains no ground-truth component presence CSV/JSON. Quantitative Precision/Recall/F1 benchmarking is therefore limited unless ground-truth labels are supplied.
2. **Occluded & Micro-Sliver Parts:** Components with empty masks (`0 px`) or sparse/micro-sliver masks (`< 450 px` or `< 8%` fill ratio across a large bbox) cannot be reliably verified from a single 2D frontal photograph and are explicitly marked `UNCERTAIN`.
3. **Empty Hole vs. Bolt Ambiguity:** In `TestCase2/BG_00.png`, missing top cover bolts leave sharp circular mounting holes whose rim edges yield `edge_iou ≈ 0.44`. The system conservatively flags these as `UNCERTAIN` (`REVIEW REQUIRED`) rather than falsely claiming `PRESENT`.
4. **Overlapping Washer/Bolt Edges:** When a washer is removed while the bolt remains (`BG_00_TestImage2.png`), the bolt's outer edge partially overlaps the washer's inner boundary, reducing the washer's score without always dropping below the absence threshold.
5. **Uncalibrated 2D Measurements:** All deviation metrics are reported in image-space pixels; physical millimeter tolerances require camera calibration and 3D sensing (see `docs/future_3d_inspection_architecture.md`).
