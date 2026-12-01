import argparse
import sys
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "recognizer"))
from crnn import CRNN, decode_greedy  # noqa: E402
from dataset import to_tensor  # noqa: E402

# The registration number is the middle band of the plate.
# Adjust these two numbers after you look at real plate crops.
LINE_TOP, LINE_BOTTOM = 0.30, 0.78

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}


def read_plate(crnn, plate_bgr, device):
    h = plate_bgr.shape[0]
    line = plate_bgr[int(h * LINE_TOP):int(h * LINE_BOTTOM)]
    if line.size == 0:
        return ""
    gray = cv2.cvtColor(line, cv2.COLOR_BGR2GRAY)
    x = to_tensor(gray).unsqueeze(0).to(device)
    with torch.no_grad():
        return decode_greedy(crnn(x).cpu())[0]


def process(frame, yolo, crnn, device, conf):
    dev = 0 if device == "cuda" else "cpu"
    result = yolo(frame, conf=conf, device=dev, verbose=False)[0]
    texts = []
    H, W = frame.shape[:2]
    for box in result.boxes:
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
        if x2 <= x1 or y2 <= y1:
            continue
        text = read_plate(crnn, frame[y1:y2, x1:x2], device)
        texts.append(text)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, text, (x1, max(y1 - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    return frame, texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="image path, video path, or 0 for webcam")
    ap.add_argument("--det", default=str(ROOT / "runs" / "plate_det" / "weights" / "best.pt"))
    ap.add_argument("--rec", default=str(ROOT / "weights" / "crnn_best.pt"))
    ap.add_argument("--conf", type=float, default=0.4)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    yolo = YOLO(args.det)
    crnn = CRNN().to(device)
    crnn.load_state_dict(torch.load(args.rec, map_location=device))
    crnn.eval()

    src = args.source
    is_video = src.isdigit() or Path(src).suffix.lower() in VIDEO_EXT

    if not is_video:  # single image
        frame = cv2.imread(src)
        if frame is None:
            raise FileNotFoundError(src)
        frame, texts = process(frame, yolo, crnn, device, args.conf)
        print("plates:", texts)
        out = ROOT / "outputs"
        out.mkdir(exist_ok=True)
        cv2.imwrite(str(out / "result.jpg"), frame)
        print("saved", out / "result.jpg")
        cv2.imshow("ALPR (press any key)", frame)
        cv2.waitKey(0)
        return

    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    frames, busy = 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.time()
        frame, texts = process(frame, yolo, crnn, device, args.conf)
        busy += time.time() - t0
        frames += 1
        if texts:
            print(texts)
        cv2.putText(frame, f"{frames / busy:.1f} FPS", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.imshow("ALPR (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    if frames:
        print(f"processed {frames} frames, average {frames / busy:.1f} FPS")


if __name__ == "__main__":
    main()