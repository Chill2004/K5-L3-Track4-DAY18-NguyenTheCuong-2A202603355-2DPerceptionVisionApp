"""Gộp hai bộ Roboflow đã tải về dataset/downloads/ thành dataset/raw với 3 lớp: coca, fanta, sprite.

Chạy từ gốc repo:
    python src/data/import_roboflow.py

Hai bộ nguồn (CC BY 4.0):
    HCCB MT SKU Only v1   https://universe.roboflow.com/prashants-workspace-nteym/hccb-mt-sku-only/dataset/1
    bottle on shelves v4  https://universe.roboflow.com/object-usecase/bottle-on-shelves/dataset/4

Việc script làm:
  * Bỏ cách chia train/valid/test của Roboflow (chia ngẫu nhiên theo ảnh).
  * HCCB: mỗi ảnh gốc có 2-3 bản xoay 90 độ do augment. Giữ một bản, chọn bản có box chai đứng thẳng nhất.
    Gộp 80 SKU về coca / fanta / sprite. SKU hãng khác (Thums Up, Limca, Kinley...) bị bỏ box, giống
    bottle on shelves nơi chai hãng khác không được gán nhãn. Nguồn = nhóm UUID đầu tên file (một lần chụp).
    Lấy nguyên nhóm, tối đa --max-hccb ảnh, để train nhanh trên GPU 4 GB.
  * bottle on shelves: bỏ ảnh trùng tên gốc. Cả bộ là một nguồn riêng, split_by_source.py đặt vào test.

Kết quả: dataset/raw/images/<nguon>__<ten>.jpg, dataset/raw/labels/*.txt, dataset/raw/classes.txt,
dataset/raw/manifest.csv.
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import shutil
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ["coca", "fanta", "sprite"]
HCCB_DIR = "HCCB MT SKU Only.v1i.yolov8"
BOS_DIR = "bottle on shelves.v4i.yolov8"
RF_SUFFIX = re.compile(r"_(?:jpg|jpeg|png)\.rf\.[0-9a-f]+$", re.I)


def lp(path: Path) -> Path:
    """Cho phép đọc đường dẫn dài hơn 260 ký tự trên Windows (tên file Roboflow rất dài)."""
    if sys.platform == "win32" and not str(path).startswith("\\\\?\\"):
        return Path("\\\\?\\" + str(path.resolve()))
    return path


def read_names(data_yaml: Path) -> list[str]:
    text = data_yaml.read_text(encoding="utf-8")
    m = re.search(r"^names:\s*\[(.*)\]\s*$", text, re.M)
    return [n.strip().strip("'\"") for n in re.findall(r"'[^']*'|\"[^\"]*\"|[^,]+", m.group(1))]


def hccb_class(name: str) -> int | None:
    n = name.lower()
    if "coca" in n or "coke" in n:
        return 0
    if "fanta" in n:
        return 1
    if "sprite" in n:
        return 2
    return None


def read_boxes(lbl: Path) -> list[list[float]]:
    out = []
    for line in lp(lbl).read_text(encoding="utf-8").split("\n"):
        parts = line.split()
        if len(parts) >= 5:
            out.append([float(v) for v in parts[:5]])
    return out


def uprightness(img: Path, boxes: list[list[float]]) -> float:
    """Trung vị tỉ lệ cao/rộng (pixel) của box. Bản không xoay có chai đứng: tỉ lệ lớn nhất."""
    if not boxes:
        return 0.0
    W, H = Image.open(lp(img)).size
    return statistics.median((b[4] * H) / max(b[3] * W, 1e-6) for b in boxes)


def collect(folder: Path) -> dict[str, list[Path]]:
    """Gom các bản export của cùng một ảnh gốc."""
    copies = defaultdict(list)
    for img in sorted(folder.glob("*/images/*.jpg")):
        copies[RF_SUFFIX.sub("", img.stem)].append(img)
    return copies


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--downloads", type=Path, default=ROOT / "dataset/downloads")
    ap.add_argument("--out", type=Path, default=ROOT / "dataset/raw")
    ap.add_argument("--max-hccb", type=int, default=800, help="số ảnh HCCB tối đa (lấy nguyên nhóm)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    for kind in ("images", "labels"):
        d = args.out / kind
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    rows = []
    used: set[str] = set()

    def write(src: str, stem: str, img: Path, boxes: list[list[float]], dataset: str) -> None:
        name, k = f"{src}__{stem}", 2
        while name in used:              # tên cắt còn 40 ký tự có thể trùng: thêm hậu tố
            name, k = f"{src}__{stem}-{k}", k + 1
        used.add(name)
        shutil.copy2(lp(img), args.out / "images" / f"{name}.jpg")
        lines = [f"{int(b[0])} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}" for b in boxes]
        (args.out / "labels" / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        counts = [sum(int(b[0]) == c for b in boxes) for c in range(len(CLASSES))]
        rows.append([f"{name}.jpg", src, dataset, img.name, *counts])

    # HCCB
    hccb = args.downloads / HCCB_DIR
    names = read_names(hccb / "data.yaml")
    mapping = {i: hccb_class(n) for i, n in enumerate(names)}
    groups: dict[str, list[str]] = defaultdict(list)
    copies = collect(hccb)
    for stem in copies:
        groups[stem[:36]].append(stem)
    order = sorted(groups)
    random.Random(args.seed).shuffle(order)
    kept_imgs = dropped_rot = 0
    for gid in order:
        if kept_imgs + len(groups[gid]) > args.max_hccb:
            continue
        for stem in groups[gid]:
            imgs = copies[stem]
            raw = {p: read_boxes(p.parent.parent / "labels" / f"{p.stem}.txt") for p in imgs}
            best = max(imgs, key=lambda p: uprightness(p, raw[p]))
            dropped_rot += len(imgs) - 1
            boxes = [[mapping[int(b[0])], *b[1:]] for b in raw[best] if mapping.get(int(b[0])) is not None]
            write(f"hccb-{gid[:8]}", stem[37:][:40] or stem[:8], best, boxes, "HCCB MT SKU Only v1")
            kept_imgs += 1

    # bottle on shelves
    bos = args.downloads / BOS_DIR
    assert read_names(bos / "data.yaml") == CLASSES, "thứ tự lớp của bottle on shelves khác coca, fanta, sprite"
    bos_copies = collect(bos)
    dup = 0
    for stem, imgs in sorted(bos_copies.items()):
        dup += len(imgs) - 1
        img = imgs[0]
        write("bos", re.sub(r"[^A-Za-z0-9]+", "-", stem)[:40], img,
              read_boxes(img.parent.parent / "labels" / f"{img.stem}.txt"), "bottle on shelves v4")

    (args.out / "classes.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")
    with open(args.out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "source", "dataset", "original_file", *[f"n_{c}" for c in CLASSES]])
        w.writerows(rows)

    hc = [r for r in rows if r[2].startswith("HCCB")]
    bs = [r for r in rows if r[2].startswith("bottle")]
    tot = lambda rs: [sum(r[4 + c] for r in rs) for c in range(len(CLASSES))]
    print(f"HCCB: {len(hc)} ảnh từ {len({r[1] for r in hc})} nhóm, bỏ {dropped_rot} bản xoay, box coca/fanta/sprite = {tot(hc)}")
    print(f"bottle on shelves: {len(bs)} ảnh, bỏ {dup} ảnh trùng, box coca/fanta/sprite = {tot(bs)}")
    size = sum(p.stat().st_size for p in (args.out / "images").glob("*.jpg")) / 1e6
    print(f"Ghi {len(rows)} ảnh ({size:.0f} MB) vào {args.out.relative_to(ROOT)}. Tiếp theo: src/data/split_by_source.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
