# Algorithm Comparison & Selection

| Method | Strengths | Limitations on CAD-to-Real Dataset | Role in Hybrid Model |
|---|---|---|---|
| **ORB Local Features** | Fast binary descriptors; rotation/scale invariant on textured scenes. | Fails on smooth/matte painted metal (`good_matches <= 12`) due to CAD-to-Real color & texture gap. | Diagnostic metric & coarse registration attempt. |
| **Gradient-Domain ECC** | Invariant to uniform color/lighting shifts; aligns structural edges cleanly. | Requires reasonable initial overlap; sensitive to extreme viewpoint changes. | Primary registration fallback (`ecc_cc = 0.62–0.65`). |
| **Edge IoU (Dilated)** | Strongest domain-invariant geometric cue across CAD blue/yellow vs Real gray metal. | Empty circular holes still produce outer rim edges (`~0.44`). | Primary detection weight (`0.50`). |
| **Masked SSIM** | Captures local structural luminance patterns. | Can be high (`0.69–0.76`) even on empty holes or flat plates. | Secondary structural weight (`0.20`). |
| **Edge Template Matching** | Captures spatial edge layout and local alignment offset. | Sensitive to scale/perspective shifts. | Alignment refinement & weight (`0.15`). |
| **Gradient Correlation** | High specificity when alignment is sub-pixel exact. | Drops sharply under 2–4 px 3D parallax. | Supporting weight (`0.10`). |
| **Contour Similarity (Hu)** | Scale/rotation invariant shape descriptor. | Sensitive to broken Canny contours or background edges. | Supporting weight (`0.05`). |
