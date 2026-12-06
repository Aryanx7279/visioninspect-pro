# Future 3D CAD-to-Physical Inspection Architecture (Problem Statement 2)

> **Scope Clarification:** The current VISIONINSPECT PRO platform implements **2D image-space** CAD-to-Real registration and verification from single RGB photographs. The 3D pipeline described below is a **proposed future architecture** and is **not yet implemented**.

## Limitations of a Single Uncalibrated 2D RGB Photograph

1. **Perspective & Depth Ambiguity:** A single 2D homography is exact only for planar surfaces; 3D assemblies with protruding fasteners, recessed pockets, and side covers exhibit parallax that cannot be modeled by one global 2D projective transform.
2. **Occluded Interior Components:** Back-side or interior nuts/washers are invisible or reduced to tiny edge slivers in a single frontal view.
3. **No True Metric Scale:** Without intrinsic camera calibration ($K$) and extrinsic pose ($R, t$) or depth sensing, pixel displacements cannot be converted into physical millimeter tolerances.
4. **Illumination & Material Sensitivity:** Specular metallic highlights and uniform paint colors obscure subtle geometric defects (e.g., missing washers under bolt heads or shallow blind holes).

## Proposed 3D Inspection Pipeline

```mermaid
flowchart TD
    CAD["3D CAD Model (STEP / IGES / STL)"] --> MESH["CAD Mesh & B-Rep Extraction (Open3D / CadQuery)"]
    MESH --> SAMPLE["Uniform Point Cloud Sampling + Part Labels"]
    CAM["Multi-View RGB-D / Stereo Cameras"] --> CAL["Intrinsic & Extrinsic Calibration (OpenCV)"]
    CAL --> DEPTH["Stereo / Structured-Light Depth & Point Cloud"]
    DEPTH --> FILTER["Statistical & Voxel Downsampling (Open3D)"]
    SAMPLE --> REG3D["Global FPFH + RANSAC + Point-to-Plane ICP"]
    FILTER --> REG3D
    REG3D --> POSE["6-DoF Rigid Transformation & Part Pose Estimation"]
    POSE --> DIST["Signed Point-to-Mesh Surface Deviation"]
    DIST --> TOL["GD&T Manufacturing Tolerance Verification (mm)"]
    TOL --> HEAT3D["3D Deviation Heatmap & QA Report"]
```

## Recommended 3D Stack & Stages

1. **CAD Geometry & Mesh Processing (`Open3D`, `trimesh`, `cadquery` / `OCP`):** Import STEP/IGES assemblies, preserve per-part B-Rep IDs, tessellate watertight meshes, and sample labeled reference point clouds.
2. **Camera Calibration & Multi-View Acquisition:** Estimate camera intrinsics ($f_x, f_y, c_x, c_y$, distortion coefficients) via ChArUco/checkerboard calibration and extrinsics across calibrated multi-view rigs or robot-mounted RGB-D sensors.
3. **Point Cloud Generation & Filtering (`Open3D`):** Fuse multi-view depth maps / stereo disparity into a metric 3D point cloud; apply voxel grid downsampling, statistical outlier removal, and plane segmentation to remove fixtures/background.
4. **CAD-to-Point-Cloud Registration:** Compute FPFH (Fast Point Feature Histograms) + RANSAC for coarse global alignment, followed by **Point-to-Plane ICP (Iterative Closest Point)** to estimate the rigid 6-DoF transformation $T \in SE(3)$.
5. **3D Pose & Dimensional Verification:** Segment observed points per CAD part, estimate per-component 6-DoF pose error ($\Delta x, \Delta y, \Delta z$ in mm and $\Delta \text{roll}, \Delta \text{pitch}, \Delta \text{yaw}$ in degrees), and compute signed point-to-mesh distances against GD&T manufacturing tolerances.
6. **3D Deviation Heatmaps & QA Reporting:** Render interactive 3D color-mapped deviation meshes and export per-part pass/fail tolerance tables.
