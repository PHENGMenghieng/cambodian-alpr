from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"

YAML = DATA_DIR / "data.yaml"
YAML.write_text(
    f"path: {DATA_DIR.as_posix()}\n"
    "train: images/train\n"
    "val: images/val\n"
    "test: images/test\n"
    "names:\n"
    "  0: plate\n"
)

if __name__ == "__main__":  # required on Windows
    model = YOLO("yolov8n.pt")  # small and fast; try yolov8s.pt if accuracy is low
    model.train(
        data=str(YAML),
        epochs=100,
        imgsz=640,
        batch=16,       # use 8 if you get an out-of-memory error
        patience=20,
        device=0,
        workers=2,
        project=str(ROOT / "runs"),
        name="plate_det",
        exist_ok=True,  # re-running overwrites runs/plate_det instead of making plate_det2
    )
    metrics = model.val(split="test")
    print("mAP@0.5 on test set:", metrics.box.map50)