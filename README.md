# KusumNet

A lightweight medical image segmentation model for brain tumor segmentation on the BraTS 2021 dataset. KusumNet is built on top of the Ultralytics YOLO instance segmentation framework and introduces three custom modules — **TuaAttention**, **Scalseq**, and **Zoomcat** — to improve multi-scale feature extraction and spatial attention.

---

## Architecture Overview

KusumNet follows a backbone–neck–head design with 452 layers and **12.0M parameters** at **40.1 GFLOPs**.

### Backbone

The backbone is a hierarchical feature extractor built from **TuaBottleneck** blocks, which replace standard C2f/Bottleneck blocks. Each stage downsamples spatially while expanding channel depth:

| Stage | Output Channels | Block | Repeats |
|-------|----------------|-------|---------|
| Stem | 16 | Conv 3×3 s2 | 1 |
| Stage 1 | 32 | TuaBottleneck | 3 |
| Stage 2 | 64 | TuaBottleneck | 6 |
| Stage 3 | 128 | TuaBottleneck | 6 |
| Stage 4 | 256 | TuaBottleneck | 3 |
| SPPF | 256 | SPPF k=5 | 1 |

### Custom Modules

**TuaAttention** is the core attention block inside each TuaBottleneck. It combines:
- A pair of dilated convolution branches (dilation=2 and dilation=4) applied in parallel to capture multi-scale context
- A deformable convolution (DeformableConv2d, dilation=2) for spatially adaptive feature sampling
- LayerNorm + GELU activations throughout, with residual connections

**TuaBottleneck** wraps TuaAttention in a transformer-style block with two sub-layers: an attention sub-layer and an MLP sub-layer, each preceded by LayerNorm and followed by a residual add (when input and output channels match).

**Scalseq** is a scale-attention fusion module placed in the neck. It receives concatenated P3/P4/P5 feature maps, projects each to a common channel width, and computes soft per-scale attention weights via a squeeze-and-softmax operation before fusing the three scales together.

**Zoomcat** is a zoom-aware context aggregation module. For a given feature map it simultaneously computes a downsampled (pooled) view, the original-scale view, and an upsampled view, then concatenates and projects them — giving the segmentation head local and global spatial context at once.

### Head

The head is a FPN-style decoder with C2f refinement blocks, followed by the three custom fusion modules before the final segmentation output:

```
P5 → Upsample → Concat(P3_feat) → C2f(128)        [P4-level]
P4-level → Upsample → Concat(P2_feat) → C2f(64)   [P3-level]

P3-level + P4-level(up×2) + P5(up×4) → Concat
→ Scalseq(64, 128, 256)   # scale-attention fusion
→ Zoomcat(64)             # zoom context aggregation

+ skip projections from P4-level and P5
→ KusumSegment(nc=1, nm=32, npr=64)
```

---

## Dataset

**BraTS 2021 Task 1** — brain tumor segmentation from multi-parametric MRI.

| Setting | Value |
|---------|-------|
| Total patients | 250 |
| Train patients | 200 |
| Val patients | 50 |
| Random seed | 42 |
| MRI modalities | FLAIR, T1CE, T2 |
| Input format | 3-channel PNG (one modality per channel) |
| Image size | 320 × 320 |
| Label format | YOLO polygon (instance segmentation) |
| Slices (train) | ~33,273 |
| Slices (val) | ~8,100 |

Axial slices with fewer than 100 foreground pixels in the segmentation mask are skipped. The binary tumor mask (all non-zero labels merged) is converted to a polygon contour with `cv2.approxPolyDP` (ε = 0.2% of arc length).

---

## Training

| Hyperparameter | Value |
|----------------|-------|
| Epochs | 70 |
| Batch size | 16 |
| Image size | 320 |
| Optimizer | AdamW |
| Learning rate (lr0) | 0.001 |
| LR final ratio (lrf) | 0.01 |
| Momentum | 0.937 |
| Weight decay | 0.0005 |
| Warmup epochs | 3 |
| AMP | ✓ |
| Mosaic augmentation | 1.0 |
| Flip UD / LR | 0.5 / 0.5 |
| GPU | NVIDIA Tesla T4 (14.9 GB) |
| Training time | ~10.9 hours |

---

## Results

Evaluated on the 8,100-slice validation set using the best checkpoint (`best.pt`).

| Metric | Score |
|--------|-------|
| Box mAP50 | 0.946 |
| Box mAP50-95 | 0.756 |
| Mask mAP50 | 0.946 |
| Mask mAP50-95 | 0.683 |
| Precision | 0.932 |
| Recall | 0.876 |

Inference speed: **2.7 ms** per image (320×320, Tesla T4).

---

## Model Stats

| Property | Value |
|----------|-------|
| Parameters | 12,015,686 |
| GFLOPs (thop) | 40.1 |
| Layers | 452 (406 at inference) |
| Weights file size | 24.5 MB |
| Peak GPU memory | ~12.93 GB (training) / ~4.89 GB (steady state) |

---

## File Structure

```
KusumNet/
├── kusumnet.yaml          # Model architecture definition
├── brats.yaml             # Dataset config (paths, class names)
├── dfem_parts.py          # DeformableConv2d
├── TuaAttention.py        # DilatedConvBranch + TuaAttention
├── TuaBottleneck.py       # Transformer-style bottleneck
├── saclseq.py             # Scalseq — scale-attention fusion
├── zoomcat.py             # Zoomcat — zoom context aggregation
└── logs/KusumNet/
    ├── model_stats.json
    ├── dataset_stats.txt
    ├── timing.txt
    └── final_metrics.json
```

Training outputs are saved to `BraTS_Benchmark/KusumNet/weights/`:
- `best.pt` — best validation checkpoint
- `last.pt` — final epoch checkpoint

---

## Usage

### Training

```python
from ultralytics import YOLO

# Inject custom modules first (see main script)
write_modules()
inject_modules()

model = YOLO("kusumnet.yaml")
model.train(
    data="brats.yaml",
    epochs=70,
    imgsz=320,
    batch=16,
    optimizer="AdamW",
)
```

### Inference

```python
from ultralytics import YOLO

model = YOLO("BraTS_Benchmark/KusumNet/weights/best.pt")
results = model.predict(source="path/to/slice.png", imgsz=320, conf=0.25)
```

> **Note:** The custom modules (`TuaBottleneck`, `Scalseq`, `Zoomcat`) must be injected into the Ultralytics namespace before loading any checkpoint. Call `inject_modules()` from the training script before running inference.

---

## Requirements

```
ultralytics>=8.4
nibabel
opencv-python
numpy
torch>=2.0
thop
scipy
```

---

## Notes

- KusumNet uses `KusumSegment`, a patched subclass of Ultralytics `Segment`, to correct the input channel count mismatch that arises from the non-standard head input concatenation (448 → 64 channels). This patch must be applied before training or loading weights.
- The three input channels correspond to FLAIR, T1CE, and T2 modalities respectively. T1 is intentionally excluded as T1CE provides a contrast-enhanced superset of that information for tumor delineation.
- Slice-level evaluation (Dice, IoU, HD95) is computed by rasterising predicted polygon masks back to pixel space and comparing against ground-truth masks derived from the NIfTI segmentation files.
