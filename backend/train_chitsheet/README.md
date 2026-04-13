# Train custom model: Book & Chitsheet

## Book (no training needed)

**Book** is already detected by the main app using the built-in COCO model (class 73). Just run the backend as usual; books will show with an **orange** box and trigger a **yellow** alert.

---

## Chitsheet (cheat sheet) – custom training

To detect **chitsheets**, you need to train a small YOLOv8 model and place the weights in the backend.

### 1. Dataset layout

```
train_chitsheet/dataset/
├── data.yaml
├── images/
│   ├── train/   ← put training images here
│   └── val/     ← put validation images here
└── labels/
    ├── train/   ← one .txt per image (YOLO format)
    └── val/
```

### 2. Collect images

- Take 100–300+ photos of chitsheets (small papers, notes, folded paper with text) in conditions similar to the exam: same lighting, desk, camera angle.
- Include some images **without** chitsheets (negative samples).
- Put about 80% in `images/train/`, 20% in `images/val/`.

### 3. Annotate (YOLO format)

Each image needs a `.txt` file with the **same name** in `labels/train/` or `labels/val/`.

**Format:** one line per object:  
`class_id x_center y_center width height`  
All values **normalized 0–1** (divide by image width/height).

For chitsheet (single class, class_id = 0), example line:  
`0 0.5 0.5 0.3 0.2`

**Tools:**

- **LabelImg:** https://github.com/HumanSignal/labelImg — choose “YOLO” when saving.
- **Roboflow:** https://roboflow.com — upload images, draw boxes, export as “YOLOv8”.

### 4. Run training

From the **backend** folder (with your venv activated):

```bash
cd c:\Users\ronit\prototype\backend
.venv\Scripts\activate
python train_chitsheet/train.py
```

Training writes weights to `runs/chitsheet/chitsheet_run/weights/best.pt`. The script copies it to **`backend/chitsheet.pt`**.

### 5. Use in the app

Restart the backend. If `chitsheet.pt` exists next to `main.py`, the app will run chitsheet detection and raise a **red** alert when a chitsheet is detected.

---

## Optional: train book + chitsheet together

To train **both** book and chitsheet in one model:

1. In `data.yaml`, set two classes: `0: book`, `1: chitsheet`.
2. Annotate images with both classes (class_id 0 for book, 1 for chitsheet).
3. After training, you’d need to change the backend to use this single model for book and chitsheet and disable the COCO book class. (Current setup uses COCO for book and a separate `chitsheet.pt` for chitsheet only.)
