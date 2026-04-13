"""
Train YOLOv8 to detect chitsheet (cheat sheet) for the exam hall monitoring system.
Run from backend folder: python train_chitsheet/train.py

Before training:
1. Add images of chitsheets to dataset/images/train and dataset/images/val
2. Create labels in YOLO format (see README) in dataset/labels/train and dataset/labels/val
   Format: one .txt per image, each line: "0 x_center y_center width height" (normalized 0-1)
   Use tools like LabelImg (output YOLO) or Roboflow to annotate.
3. Install: pip install ultralytics
"""

import os
import sys

def main():
    from ultralytics import YOLO

    # Paths relative to backend/
    backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_dir = os.path.join(os.path.dirname(__file__), "dataset")
    data_yaml = os.path.join(dataset_dir, "data.yaml")

    if not os.path.isfile(data_yaml):
        print("Missing dataset/data.yaml. Create it and add images/labels.")
        sys.exit(1)

    train_images = os.path.join(dataset_dir, "images", "train")
    if not os.path.isdir(train_images) or not os.listdir(train_images):
        print("Add training images to dataset/images/train/")
        sys.exit(1)

    # Load nano model and train (single class: chitsheet)
    model = YOLO("yolov8n.pt")
    project_dir = os.path.join(backend_dir, "runs", "chitsheet")
    results = model.train(
        data=data_yaml,
        epochs=50,
        imgsz=640,
        batch=8,
        name="chitsheet_run",
        project=project_dir,
        exist_ok=True,
        patience=10,
        save=True,
        plots=True,
    )

    # Copy best.pt to backend/chitsheet.pt for use by main.py
    best_pt = os.path.join(project_dir, "chitsheet_run", "weights", "best.pt")
    if os.path.isfile(best_pt):
        import shutil
        dest = os.path.join(backend_dir, "chitsheet.pt")
        shutil.copy(best_pt, dest)
        print(f"Copied best model to {dest}. Restart the backend to use chitsheet detection.")
    else:
        print("Training finished. Manually copy runs/chitsheet/chitsheet_run/weights/best.pt to backend/chitsheet.pt")


if __name__ == "__main__":
    main()
