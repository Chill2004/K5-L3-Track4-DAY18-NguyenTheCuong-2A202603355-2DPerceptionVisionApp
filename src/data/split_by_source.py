"""Chia dataset/raw thành train/val/test theo nguồn, không để một nguồn nằm ở hai split.

Chạy từ gốc repo, sau khi chạy import_roboflow.py:
    python src/data/split_by_source.py

Nguồn của ảnh là phần tên file trước "__". Mọi nguồn bắt đầu bằng --test-prefix (mặc định "bos",
bộ bottle on shelves: cửa hàng và quốc gia khác HCCB) vào test. Các nguồn còn lại chia train/val
theo --val-ratio, gán nhóm lớn trước vào split đang thiếu nhiều nhất.

Kết quả:
    dataset/images/{train,val,test}/  dataset/labels/{train,val,test}/
    dataset/data.yaml                 cấu hình cho Ultralytics
    dataset/splits.csv                file, nguồn, split (bằng chứng cho report)
"""
from __future__ import annotations

import argparse
import csv
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "val", "test")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=ROOT / "dataset/raw")
    ap.add_argument("--out", type=Path, default=ROOT / "dataset")
    ap.add_argument("--test-prefix", default="bos")
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true",
                    help="ghi đè dataset/images và dataset/labels hiện có (mất nhãn test đã soát tay)")
    args = ap.parse_args()

    if (args.out / "labels/test").exists() and any((args.out / "labels/test").iterdir()) and not args.force:
        print("dataset/labels/test đã có (nhãn test đã soát và sửa). Chạy lại sẽ chép đè bằng nhãn gốc từ "
              "dataset/raw. Thêm --force nếu thật sự muốn chia lại.")
        return 1

    classes = (args.raw / "classes.txt").read_text(encoding="utf-8").split()
    groups: dict[str, list[Path]] = defaultdict(list)
    for img in sorted((args.raw / "images").glob("*.jpg")):
        if (args.raw / "labels" / f"{img.stem}.txt").exists():
            groups[img.stem.split("__")[0]].append(img)
    if not groups:
        print("Không có ảnh trong dataset/raw. Chạy import_roboflow.py trước.")
        return 1

    assign = {s: "test" for s in groups if s.startswith(args.test_prefix)}
    rest = [s for s in groups if s not in assign]
    total = sum(len(groups[s]) for s in rest)
    target = {"train": (1 - args.val_ratio) * total, "val": args.val_ratio * total}
    count = Counter()
    random.Random(args.seed).shuffle(rest)
    rest.sort(key=lambda s: -len(groups[s]))
    for src in rest:
        split = max(target, key=lambda s: target[s] - count[s])
        assign[src] = split
        count[split] += len(groups[src])

    for kind in ("images", "labels"):
        for split in SPLITS:
            d = args.out / kind / split
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)
        for cache in (args.out / kind).glob("*.cache"):
            cache.unlink()

    n_img, boxes, rows = Counter(), {s: Counter() for s in SPLITS}, []
    for src, imgs in groups.items():
        split = assign[src]
        for img in imgs:
            lbl = args.raw / "labels" / f"{img.stem}.txt"
            shutil.copy2(img, args.out / "images" / split / img.name)
            shutil.copy2(lbl, args.out / "labels" / split / lbl.name)
            for line in lbl.read_text(encoding="utf-8").split("\n"):
                if line.strip():
                    boxes[split][int(line.split()[0])] += 1
            n_img[split] += 1
            rows.append((img.name, src, split))

    with open(args.out / "splits.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "source", "split"])
        w.writerows(sorted(rows, key=lambda r: (SPLITS.index(r[2]), r[0])))
    names = ", ".join(f"{i}: {c}" for i, c in enumerate(classes))
    (args.out / "data.yaml").write_text(
        f"train: images/train\nval: images/val\ntest: images/test\nnames: {{{names}}}\n", encoding="utf-8")

    srcs = {s: {src for src, sp in assign.items() if sp == s} for s in SPLITS}
    assert not (srcs["train"] & srcs["val"] or srcs["train"] & srcs["test"] or srcs["val"] & srcs["test"])
    print(f"{'split':6} {'ảnh':>5} {'nguồn':>6} " + " ".join(f"{c:>7}" for c in classes))
    for s in SPLITS:
        print(f"{s:6} {n_img[s]:5d} {len(srcs[s]):6d} " + " ".join(f"{boxes[s][i]:7d}" for i in range(len(classes))))
    print(f"\nKhông nguồn nào nằm ở hai split. Ghi dataset/data.yaml và dataset/splits.csv.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
