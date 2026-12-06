# Dataset Forensics & Analysis (`dataset/`)

## 1. Dataset Structure & Inventory

Recursive inspection of `dataset/` reveals **2 assembly directories** containing **4 inspection pairs** (plus 1 baseline real image in the root directory):

```
dataset/
├── 0000.json                 # Part-to-stencil mapping for TestCase1 (32 entries)
├── FG_00.png                 # CAD foreground rendering (4032 x 3024, RGBA)
├── Mask_00_00.bmp            # CAD component segmentation mask (4032 x 3024, RGB)
├── BG_00.png                 # Real physical assembly photo - baseline (4032 x 3024, RGBA)
├── BG_00_TestImage.png       # Real assembly variant 1: top-right bolt & washer removed
├── BG_00_TestImage2.png      # Real assembly variant 2: top-right washer removed (bolt present)
├── BG_00_TestImage3.png      # Real assembly variant 3: top-left bolt head occluded/defaced
└── TestCase2/
    ├── 0000.json             # Part-to-stencil mapping for TestCase2 (32 entries)
    ├── FG_00.png             # CAD foreground rendering (2902 x 2176, RGBA)
    ├── Mask_00_00.bmp        # CAD component segmentation mask (2902 x 2176, RGB)
    └── BG_00.png             # Real physical assembly photo (2902 x 2176, RGBA; 2 top cover bolts missing)
```

> **Schema Note:** The supplied dataset uses `FG_00.png` (CAD), `BG_00*.png` (Real), `Mask_00_00.bmp` (Mask), and `0000.json` (Part mapping) rather than the `*_CAD.png`, `*_Real.jpeg`, `*_Mask.png`, `*_PartNamesToPixelMap.json` naming convention. The `data_loader` module is designed to support **both** naming conventions automatically.

---

## 2. Image Resolutions, Formats & Channels

| Group | File | Format | Resolution (W x H) | Channels / Mode | Notes |
|---|---|---|---|---|---|
| **TestCase1** | `FG_00.png` | PNG | `4032 x 3024` | RGBA (4 ch, uint8) | Alpha channel is uniformly 255; black (`0,0,0`) background |
| **TestCase1** | `BG_00.png` | PNG | `4032 x 3024` | RGBA (4 ch, uint8) | Alpha uniformly 255; cluttered patterned fabric background |
| **TestCase1** | `BG_00_TestImage.png` | PNG | `4032 x 3024` | RGBA (4 ch, uint8) | Top-right bolt + washer digitally removed |
| **TestCase1** | `BG_00_TestImage2.png` | PNG | `4032 x 3024` | RGBA (4 ch, uint8) | Alpha min=0, max=255; top-right washer removed |
| **TestCase1** | `BG_00_TestImage3.png` | PNG | `4032 x 3024` | RGBA (4 ch, uint8) | Top-left bolt head defaced/removed |
| **TestCase1** | `Mask_00_00.bmp` | BMP | `4032 x 3024` | RGB (3 ch, uint8) | Stencil ID encoded in Red channel (`B=0, G=0, R=StencilValue`) |
| **TestCase2** | `FG_00.png` | PNG | `2902 x 2176` | RGBA (4 ch, uint8) | Alpha uniformly 255; black (`0,0,0`) background |
| **TestCase2** | `BG_00.png` | PNG | `2902 x 2176` | RGBA (4 ch, uint8) | Alpha uniformly 255; cushion & room background |
| **TestCase2** | `Mask_00_00.bmp` | BMP | `2902 x 2176` | RGB (3 ch, uint8) | Stencil ID encoded in Red channel (`B=0, G=0, R=StencilValue`) |

---

## 3. Mask Encoding & JSON Schema Analysis

### JSON Structure
Both `0000.json` files use a top-level dictionary mapping a mask filename key to a list of component objects:
```json
{
  "Mask_00_00.bmp": [
    { "NodeId": 0, "Name": "side_cover", "StencilValue": 1 },
    ...
  ]
}
```
- **TestCase1 (`dataset/0000.json`)**: Top-level key is `"Mask_00_00.bmp"`, matching the mask filename on disk. Contains **32** component entries (`StencilValue` 1–32).
- **TestCase2 (`dataset/TestCase2/0000.json`)**: Top-level key is `"0000_00.bmp"`, which **differs** from the actual filename `Mask_00_00.bmp` on disk. Robust parsing falls back to the first list entry when an exact filename key match is absent. Contains **32** component entries (`StencilValue` 1–32).

### Mask Pixel Encoding
- Background pixel value: **`(0, 0, 0)`** (`StencilValue = 0`).
  - TestCase1 background: `9,276,427` pixels (`76.1%` of `12,192,768` total pixels).
  - TestCase2 background: `4,022,494` pixels (`63.7%` of `6,314,752` total pixels).
- Component pixels: `B = 0`, `G = 0`, `R = StencilValue` (range `1..32`).
- Unmapped non-zero mask values: **0** in both datasets (every non-zero pixel corresponds to a valid JSON `StencilValue`).

---

## 4. Component Inventory & Empty / Micro-Mask Findings

### TestCase1 (`dataset/`)
- **Expected components in JSON:** 32
- **Components with non-zero mask pixels:** 29
- **Empty masks (0 pixels, occluded/out-of-view in this CAD camera angle):** 3
  - `SV=29`: `hex nut style 1 gradeab_iso-7_BRep_1.001`
  - `SV=30`: `hex nut style 1 gradeab_iso-7_BRep_1.002`
  - `SV=31`: `hex nut style 1 gradeab_iso-7_BRep_1.027`
- **Micro / heavily occluded sliver masks (< 500 px):** 11 components (e.g., `hex nut ...004` = 18 px, `M10_nuts_2` = 72 px, `M8_nuts_4` = 84 px, `M10_nuts_1` = 105 px, `M8_nuts_2` = 109 px, `M8_nuts_5` = 114 px, `M10_nuts_3` = 199 px, `M10_nuts_4` = 211 px, `M8_nuts_6` = 267 px, `M10_nuts_5` = 291 px, `slanted_plate` = 358 px, `M8_nuts_1` = 394 px). These are mostly back-side or interior fasteners barely visible through slots or edges.

### TestCase2 (`dataset/TestCase2/`)
- **Expected components in JSON:** 32
- **Components with non-zero mask pixels:** 22
- **Empty masks (0 pixels):** 10
  - `SV=1` (`Side cover 2`), `SV=3` (`Large_washer-2`), `SV=6` (`Large_washer-5`), `SV=10` (`Nuts_M10_5`), `SV=12` (`Nuts_M10_3`), `SV=13` (`Nuts_M10_2`), `SV=18` (`Bolts_M10_2`), `SV=20` (`Nuts_M8_6`), `SV=26` (`Bolts_M8_6`), `SV=27` (`Bolts_M8_5`).
- **Micro / heavily occluded sliver masks (< 500 px):** 9 components (`Nuts_M10_4` = 24 px, `Nuts_M8_1` = 30 px, `Large_washer-4` = 37 px, `Large_washer-3` = 40 px, `Large_washer-1` = 58 px, `Nuts_M10_1` = 60 px, `Nuts_M8_5` = 66 px, `Nuts_M8_4` = 122 px, `Nuts_M8_3` = 129 px).

---

## 5. Dataset Limitations & CAD-to-Real Visual Differences

1. **Stray / Fragmented Mask Pixels:** Several components (e.g. `Bolts_M8_3`, `Bolts_M8_4`, `hex nut ...021`, `large_washer_3`) contain isolated 1–10 px fragments far from the main component body due to stencil rendering edge artifacts or partial occlusion behind another part. Raw min/max bounding boxes over all mask pixels are therefore severely inflated unless filtered by connected-component analysis.
2. **Large Domain Gap in Color & Material:**
   - In CAD (`FG_00.png`), parts are color-coded (teal-blue box, magenta/pink side cover, yellow-gold bolts) against a pure black background.
   - In Real (`BG_00*.png`), the entire assembly is painted uniform matte gray metal, with metallic specular highlights on fasteners and a textured/cluttered real-world background (patterned cloth, cushion, wall outlet, laptop).
   - **Implication:** Direct RGB color matching or raw pixel intensity difference fails; structural edge, gradient, local feature, and normalized structural similarity cues must be used, with CAD-foreground masking to suppress real-world background clutter during registration.
3. **Slight 3D Viewpoint & Perspective Differences:** Even though `FG_00.png` and `BG_00.png` are captured from similar frontal angles, minor camera translation, scale, and out-of-plane 3D perspective differences exist. A single 2D homography approximates planar faces well (e.g., the front plate and side cover) but cannot perfectly warp 3D depth-offset edges.
4. **Occluded & Tiny Internal Components:** Many nuts/washers (`< 500 px`) are internal or edge-occluded. They cannot be reliably verified from a single 2D frontal view and must be flagged as `UNCERTAIN` rather than `ABSENT`.
5. **No Machine-Readable Ground Truth Label File:** There is no ground-truth CSV/JSON of component presence labels. Visual inspection of the supplied test images confirms:
   - `TestCase1 / BG_00.png`: Complete front assembly.
   - `TestCase1 / BG_00_TestImage.png`: Missing top-right bolt & washer (`hex nut ...021` + `large_washer_1` / `large_washer_3` region).
   - `TestCase1 / BG_00_TestImage2.png`: Missing top-right washer (`large_washer_1` region), bolt present.
   - `TestCase1 / BG_00_TestImage3.png`: Top-left bolt head (`hex nut ...017`) defaced/absent, washer (`large_washer_4`) present.
   - `TestCase2 / BG_00.png`: Missing top-left and top-right cover bolts (`Bolts_M8_2` and `Bolts_M8_1`); bottom two bolts (`Bolts_M8_4` and `Bolts_M8_3`) present.
