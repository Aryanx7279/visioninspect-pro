# Technical Architecture (`VISIONINSPECT PRO`)

## System Overview

VISIONINSPECT PRO separates computer vision processing (`src/`), configuration (`config/`), and presentation (`app.py`, `pages/`).

```mermaid
flowchart LR
    A["Dataset Discovery & Validator"] --> B["CAD Mask & Geometry Extractor"]
    A --> C["Configurable Preprocessing"]
    B --> D["CAD-to-Real Registration (ORB + RANSAC / Gradient ECC)"]
    C --> D
    D -->|GOOD / ACCEPTABLE| E["Hybrid Component Detector"]
    D -->|POOR / FAILED| F["Mark Affected Parts UNCERTAIN"]
    E --> G["Decision & Explainability Engine"]
    E --> H["2D Deviation Analyzer"]
    G --> I["Visualizations & Heatmap"]
    G --> J["JSON / CSV / ReportLab PDF"]
```

## Module Responsibilities

- `src/data_loader.py`: Recursive dataset discovery and multi-schema JSON parsing.
- `src/dataset_validator.py`: File completeness, resolution checks, and stencil encoding detection.
- `src/mask_processor.py`: Connected-component speck filtering and geometric descriptor extraction.
- `src/cad_extractor.py`: Deterministic color palette, CAD annotations, and mask/crop export.
- `src/preprocessing.py`: Aspect-preserving resize, Gaussian denoising, CLAHE, Canny/Sobel edges, sharpness estimation.
- `src/image_registration.py`: ORB+RANSAC homography, plausibility checks, and gradient-domain ECC fallback.
- `src/component_detector.py` + `src/feature_matching.py` + `src/template_matching.py` + `src/similarity.py`: Multi-cue local evidence extraction with visibility/fragment guards.
- `src/decision_engine.py` & `src/explainability.py`: Calibrated classification (`PRESENT`, `ABSENT`, `UNCERTAIN`) and diagnostic rationales.
- `src/deviation_analyzer.py`: Uncalibrated 2D image-space centroid, size, area, and orientation deltas.
- `src/visualization.py` & `src/heatmap_generator.py`: Annotated overlays, registered wireframe, difference heatmap, and 2x2 inspection board.
- `src/report_generator.py`: JSON, CSV, Batch CSV/JSON, and ReportLab PDF reports.
