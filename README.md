# 🧠 Pupil Contraction Detection using YOLOv8 + U-Net

Detect and measure **pupil contraction events** from surgical eye videos.  
The pipeline uses a two-stage deep learning approach:
1. **YOLOv8** — locates the pupil in each frame (bounding box)
2. **Custom U-Net** — segments the exact pupil boundary
3. **Ellipse fitting** — measures pupil diameter per frame 
4. **Signal analysis** — detects contraction events from the diameter curve

---

## 📁 Project Structure (Google Drive)

```
Pupil_Project/
│
├── 0_raw_data/
│   ├── videos/                        # Original surgical videos (.mp4/.avi)
│   └── extracted_frames/              # Frames extracted at 5 FPS
│       ├── case_709/
│       ├── case_3201/
│       └── ...
│
├── 1_annotations/
│   ├── detection_yolo/
│   │   ├── images/                    # Labeled images
│   │   ├── labels/train/              # YOLO format bounding box labels
│   │   └── boundingboxing.zip
│   └── segmentation_coco/
│       ├── annotations/instances_Train.json
│       └── segmentation.zip
│
├── 2_datasets/
│   ├── detection_dataset/             # YOLO train/val split
│   │   ├── images/train | val
│   │   ├── labels/train | val
│   │   └── data.yaml
│   └── segmentation_dataset/
│       └── masks/train | val          # Binary masks (0/255)
│
├── 3_models/
│   ├── yolo_detection/
│   │   └── exp/weights/best.pt        # Trained YOLOv8 weights
│   └── segmentation/
│       ├── best_unet.pth              # Best U-Net checkpoint
│       └── last_unet.pth
│
└── 4_outputs/
    ├── detection_results/all_frames/labels/   # YOLO inference labels
    ├── final_videos/                          # Annotated MP4 per case
    └── diameter_data/                         # CSV (frame, diameter)
```

---

## 🚀 How to Run

### Option A — Google Colab (Recommended)

1. Open `pupil_contraction_detection.ipynb` in **Google Colab**
2. Enable **GPU** runtime: `Runtime → Change runtime type → T4 GPU`
3. Run cells top-to-bottom — each STEP is clearly marked
4. Place your raw videos in `Pupil_Project/0_raw_data/videos/` on Drive
5. Place annotation zips in the paths shown in STEP 2

### You only need to run each STEP once:
| STEP | What it does | Run again? |
|------|-------------|-----------|
| 1 | Mount Drive + create folders | ✅ Every session |
| 2A | Unzip annotations | ❌ Once |
| 2B | Extract frames from videos | ❌ Once (resume-safe) |
| 3A | Build YOLO dataset | ❌ Once |
| 3B | Train YOLOv8 | ❌ Once |
| 4 | YOLO inference on all frames | ❌ Once (resume-safe) |
| 5 | Generate segmentation masks | ❌ Once |
| 6 | Train U-Net | ❌ Once |
| 7 | Validate U-Net visually | Optional |
| 8 | Run full pipeline (diameter) | ✅ Per case |
| 9 | Detect contraction events | ✅ Per case |
| 10 | Generate alert video | ✅ Per case |

---

## 🧩 Pipeline Architecture

```
Raw Videos
    │
    ▼
[STEP 2B] Frame Extraction (5 FPS, resume-safe)
    │
    ├──────────────────────────────────────────────┐
    │                                              │
    ▼                                              ▼
[STEP 3] YOLOv8 Training                  [STEP 5] Mask Generation
    (bounding box detection)                (COCO → binary masks)
    │                                              │
    ▼                                              ▼
[STEP 4] YOLO Inference on All Frames    [STEP 6] U-Net Training
    (saves .txt label per frame)               (pupil segmentation)
    │                                              │
    └──────────────────┬───────────────────────────┘
                       │
                       ▼
               [STEP 8] Combined Pipeline
               YOLO BBox → crop → U-Net → mask → ellipse fit → diameter
                       │
                       ▼
               [STEP 9] Signal Processing
               Smooth → filter outliers → detect drops → contraction events
                       │
                       ▼
               [STEP 10] Alert Video
               MP4 with "CONTRACTION DETECTED" overlay
```

---

## ⚙️ Model Details

### YOLOv8 (Detection)
- Model: `yolov8n.pt` (nano, fast)
- Classes: `0=pupil`, `1=tool`
- Input: 640×640
- Epochs: 50 | Batch: 16 | Conf threshold: 0.3

### U-Net (Segmentation)
- Custom lightweight encoder-decoder
- Encoder depth: 4 (64 → 128 → 256 → 512 channels)
- Loss: BCE + Dice (weighted equally)
- Input: 512×512 (cropped from YOLO bbox)
- Epochs: 30 | Batch: 8 | LR: 1e-4
- Output: binary mask (pupil = white, background = black)

### Diameter Measurement
- Fit ellipse to largest contour in U-Net mask
- Diameter = `max(major_axis, minor_axis)` in pixels
- Invalidation: skip if axis < 5px or contour area < 50px²

### Contraction Detection
- Smooth signal (rolling mean, window=10)
- Filter outliers (keep 40–140px range)
- Detect events: local drop > 12% over 20-frame window
- Merge nearby events within 40 frames to avoid duplicates

---

## 📦 Requirements

These are pre-installed in Google Colab. For local use:

```bash
pip install ultralytics
pip install torch torchvision
pip install opencv-python
pip install pandas numpy matplotlib tqdm
```

---

## 📊 Output Files

| File | Description |
|------|-------------|
| `4_outputs/final_videos/{case}_FINAL.mp4` | Annotated video with green ellipse + diameter |
| `4_outputs/diameter_data/{case}_FINAL.csv` | Per-frame diameter data |
| `4_outputs/final_videos/{case}_FINAL_ALERT.mp4` | Alert video with contraction overlays |

---

## 🔧 Troubleshooting

**Google Drive disconnects mid-run**  
→ All inference steps (YOLO, U-Net) are resume-safe — re-run and they skip already-processed files.

**U-Net predictions are all black**  
→ Check that masks in STEP 5 are non-empty (`mask.max() > 0`).  
→ Make sure images and masks are aligned (same filename stem).

**Diameter is N/A for many frames**  
→ YOLO may have missed the pupil. Lower `conf=0.3` in STEP 4 or retrain.

**Contraction events not detected**  
→ Lower `THRESHOLD` in STEP 9 (try 0.08).  
→ Adjust `DIAM_MIN`/`DIAM_MAX` to match your actual diameter range.

---

## 👨‍💻 Author

Built as a capstone project for automated pupil response analysis in surgical video.
