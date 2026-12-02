"""Label plate text once per original photo, then build the CRNN training crops.

Step 1 (interactive): shows each plate; you type the text of the main number line.
Step 2 (automatic):   crops that line from every image and writes data/recognizer/<split>/labels.csv
Progress is saved in data/plate_text.csv, so you can quit (type Q) and continue later.
"""
import argparse
import csv
import re
from pathlib import Path

import cv2
import numpy as np
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "recognizer"))
from plate_crop import number_region  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CHARS = set("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
SPLITS = ["train", "val", "test"]
IMG_EXT = {".jpg", ".jpeg", ".png"}


def base_name(stem):
    """Roboflow makes augmented copies: name.rf.<hash>. They all show the same plate text."""
    return re.sub(r"\.rf\.[0-9a-fA-F]+$", "", stem)


def read_box(lbl_path, W, H):
    """Returns the plate box (x1, y1, x2, y2) if the label file has exactly one plate, else None."""
    if not lbl_path.exists():
        return None
    rows = [l.split() for l in lbl_path.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if len(r) == 5 and r[0] == "0"]
    if len(rows) != 1:
        return None
    x, y, w, h = (float(v) for v in rows[0][1:])
    x1, y1 = max(int((x - w / 2) * W), 0), max(int((y - h / 2) * H), 0)
    x2, y2 = min(int((x + w / 2) * W), W), min(int((y + h / 2) * H), H)
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def crops(path, box):
    img = cv2.imread(str(path))
    x1, y1, x2, y2 = box
    plate = img[y1:y2, x1:x2]
    return plate, number_region(plate)


def collect(data_dir):
    items = []
    for split in SPLITS:
        img_dir, lbl_dir = data_dir / "images" / split, data_dir / "labels" / split
        if not img_dir.exists():
            continue
        for p in sorted(img_dir.iterdir()):
            if p.suffix.lower() not in IMG_EXT:
                continue
            img = cv2.imread(str(p))
            if img is None:
                continue
            box = read_box(lbl_dir / (p.stem + ".txt"), img.shape[1], img.shape[0])
            if box:
                items.append((split, p, box))
    return items


def load_texts(csv_path):
    if not csv_path.exists():
        return {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        return {r["base"]: r["text"] for r in csv.DictReader(f)}


def save_texts(csv_path, texts):
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["base", "text"])
        w.writerows(sorted(texts.items()))


def label_loop(items, csv_path):
    texts = load_texts(csv_path)
    todo, seen = [], set()
    for split, p, box in items:
        b = base_name(p.stem)
        if b not in texts and b not in seen:
            seen.add(b)
            todo.append((p, box, b))
    print(f"{len(texts)} already labeled, {len(todo)} to label. Type Q to stop, Enter to skip.")
    for i, (p, box, b) in enumerate(todo, 1):
        plate, line = crops(p, box)
        if line.size == 0:
            continue
        width = 500
        top = cv2.resize(plate, (width, max(int(plate.shape[0] * width / plate.shape[1]), 1)))
        bot = cv2.resize(line, (width, max(int(line.shape[0] * width / line.shape[1]), 1)))
        gap = np.full((8, width, 3), 255, np.uint8)
        view = np.vstack([top, gap, bot])  # top: whole plate, bottom: the part the model reads
        while True:
            cv2.imshow("plate (type in the terminal)", view)
            cv2.waitKey(1)
            ans = input(f"[{i}/{len(todo)}] text of the number line (no dash/space): ").strip().upper()
            ans = re.sub(r"[\s\-\.\u00b7]", "", ans)
            if ans == "Q":
                cv2.destroyAllWindows()
                return texts
            if ans == "":
                break
            if set(ans) <= CHARS:
                texts[b] = ans
                save_texts(csv_path, texts)
                break
            print("  Only 0-9 and A-Z are allowed, try again.")
    cv2.destroyAllWindows()
    return texts


def build(items, texts, out_root):
    rows = {s: [] for s in SPLITS}
    for split, p, box in items:
        t = texts.get(base_name(p.stem))
        if not t:
            continue
        _, line = crops(p, box)
        if line.size == 0:
            continue
        out_dir = out_root / split
        out_dir.mkdir(parents=True, exist_ok=True)
        name = p.stem + ".jpg"
        cv2.imwrite(str(out_dir / name), line)
        rows[split].append((name, t))
    for split, r in rows.items():
        if r:
            with open(out_root / split / "labels.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["filename", "text"])
                w.writerows(r)
        print(f"{split}: {len(r)} labeled crops")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "dataset"))
    ap.add_argument("--out", default=str(ROOT / "data" / "recognizer"))
    ap.add_argument("--texts", default=str(ROOT / "data" / "plate_text.csv"))
    ap.add_argument("--no-label", action="store_true", help="skip labeling, only build crops")
    args = ap.parse_args()

    items = collect(Path(args.data))
    print(f"{len(items)} images with exactly one plate box")
    csv_path = Path(args.texts)
    texts = load_texts(csv_path) if args.no_label else label_loop(items, csv_path)
    build(items, texts, Path(args.out))


if __name__ == "__main__":
    main()