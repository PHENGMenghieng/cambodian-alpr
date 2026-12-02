import argparse
import shutil
from pathlib import Path

import yaml  # installed together with ultralytics

ROOT = Path(__file__).resolve().parent.parent
SPLITS = {"train": "train", "valid": "val", "val": "val", "test": "test"}
IMG_EXT = {".jpg", ".jpeg", ".png"}


def main():
    ap = argparse.ArgumentParser(description="Import a Roboflow YOLOv8 export into data/dataset")
    ap.add_argument("src", help="unzipped Roboflow folder (contains data.yaml)")
    ap.add_argument("--prefix", required=True, help="short unique name, e.g. camlp")
    ap.add_argument("--dest", default=str(ROOT / "data" / "dataset"))
    args = ap.parse_args()

    src, dest = Path(args.src), Path(args.dest)
    names = yaml.safe_load((src / "data.yaml").read_text())["names"]
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names)]
    keep = {i for i, n in enumerate(names) if "plate" in str(n).lower()}
    print("classes in dataset:", names, "-> keeping indices", sorted(keep))
    if not keep:
        raise SystemExit("No class with 'plate' in its name. Tell me the class names.")

    for split_in, split_out in SPLITS.items():
        img_dir, lbl_dir = src / split_in / "images", src / split_in / "labels"
        if not img_dir.exists():
            continue
        (dest / "images" / split_out).mkdir(parents=True, exist_ok=True)
        (dest / "labels" / split_out).mkdir(parents=True, exist_ok=True)
        copied = skipped = 0
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() not in IMG_EXT:
                continue
            lbl = lbl_dir / (img.stem + ".txt")
            rows = []
            if lbl.exists():
                for line in lbl.read_text().splitlines():
                    p = line.split()
                    if len(p) == 5 and int(p[0]) in keep:
                        rows.append("0 " + " ".join(p[1:]))
            if not rows:
                skipped += 1
                continue
            name = f"{args.prefix}_{img.stem}"
            shutil.copy2(img, dest / "images" / split_out / (name + img.suffix.lower()))
            (dest / "labels" / split_out / (name + ".txt")).write_text("\n".join(rows) + "\n")
            copied += 1
        print(f"{split_in:>5} -> {split_out}: copied {copied}, skipped (no plate box) {skipped}")


if __name__ == "__main__":
    main()