"""Vẽ nhãn YOLO lên ảnh để soát bằng mắt.

    python src/data/draw_labels.py                  # dataset/raw -> runs/label-preview/raw
    python src/data/draw_labels.py --split test     # dataset/images/test -> runs/label-preview/test
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
COLORS = {0: (255, 40, 40), 1: (255, 160, 0), 2: (40, 220, 40)}
_cls = ROOT / "dataset/raw/classes.txt"
NAMES = dict(enumerate(_cls.read_text(encoding="utf-8").split())) if _cls.exists() else {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="raw", help="raw, train, val hoặc test")
    ap.add_argument("--limit", type=int, default=0, help="0 = tất cả")
    args = ap.parse_args()
    if args.split == "raw":
        img_dir, lbl_dir = ROOT / "dataset/raw/images", ROOT / "dataset/raw/labels"
    else:
        img_dir, lbl_dir = ROOT / "dataset/images" / args.split, ROOT / "dataset/labels" / args.split
    out = ROOT / "runs/label-preview" / args.split
    out.mkdir(parents=True, exist_ok=True)
    imgs = sorted(img_dir.glob("*.jpg"))[: args.limit or None]
    for img in imgs:
        im = Image.open(img).convert("RGB")
        W, H = im.size
        d = ImageDraw.Draw(im)
        lbl = lbl_dir / f"{img.stem}.txt"
        n = 0
        for line in (lbl.read_text(encoding="utf-8").split("\n") if lbl.exists() else []):
            if not line.strip():
                continue
            c, cx, cy, w, h = line.split()
            c, cx, cy, w, h = int(c), float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
            d.rectangle([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], outline=COLORS.get(c, (0, 255, 0)), width=3)
            d.text((cx - w / 2 + 3, cy - h / 2 + 2), NAMES.get(c, str(c)), fill=COLORS.get(c, (0, 255, 0)))
            n += 1
        d.text((6, 6), f"{n} box", fill=(255, 255, 0))
        im.save(out / img.name, quality=85)
    print(f"Đã vẽ {len(imgs)} ảnh vào {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
