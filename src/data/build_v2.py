"""Tạo dataset v2 cho thử nghiệm cải tiến (mục 6), giữ nguyên tập test đã soát.

    python src/data/build_v2.py                          # chỉ HCCB đầy đủ (thử nghiệm B)
    python src/data/build_v2.py --extra-val "Ten bo A" --extra-train "Ten bo B"   # thêm bộ thứ ba (C)

So với v1 (src/data/import_roboflow.py + split_by_source.py):
  * Dùng TOÀN BỘ ảnh gốc HCCB (v1 chỉ lấy 800). Nhóm UUID nằm ở val của v1 vẫn ở val_hccb để so công bằng;
    nhóm mới chia theo tỉ lệ --val-ratio.
  * Bộ thêm trong dataset/downloads/<tên>/ (định dạng YOLOv8 của Roboflow): lớp được gộp theo tên
    (coca/coke -> coca, fanta -> fanta, sprite -> sprite, lớp khác bị bỏ). Bộ ghi ở --extra-val làm
    val_new (val cùng miền "ngoài Ấn Độ", dùng để chọn model/ngưỡng); bộ ở --extra-train vào train.
    Nếu chỉ có một bộ thêm, dùng --extra-split để chia bộ đó theo cụm tên file.
  * Loại mọi ảnh gần trùng với ảnh test (hash 64 bit, Hamming <= 6) để không rò rỉ test vào train/val.

Kết quả: dataset/v2/images/{train,val_hccb,val_new}/, dataset/v2/labels/..., dataset/v2/data.yaml
(test trỏ về dataset/images/test), dataset/v2/splits.csv.
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from import_roboflow import (BOS_DIR, CLASSES, HCCB_DIR, collect, hccb_class, lp, read_boxes,  # noqa: E402
                             read_names, uprightness)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "dataset/v2"


def dhash(path: Path) -> int:
    im = Image.open(lp(path)).convert("L").resize((9, 8))
    px = list(im.tobytes())
    return sum(1 << i for i in range(64) if px[(i // 8) * 9 + i % 8] > px[(i // 8) * 9 + i % 8 + 1])


def extra_class(name: str) -> int | None:
    n = name.lower()
    if "pepsi" in n:
        return None
    if "cola" in n:          # vd. lớp "cola" của bộ cola-fanta-sprite
        return 0
    if "spirte" in n:        # lỗi chính tả có trong một số bộ Roboflow
        return 2
    return hccb_class(n)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extra-val", nargs="*", default=[], help="tên thư mục bộ thêm dùng làm val_new")
    ap.add_argument("--extra-train", nargs="*", default=[], help="tên thư mục bộ thêm đưa vào train")
    ap.add_argument("--extra-split", default=None, help="một bộ thêm duy nhất: chia theo cụm tên file")
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    dl = ROOT / "dataset/downloads"

    if OUT.exists():
        shutil.rmtree(OUT)
    test_hashes = [dhash(p) for p in sorted((ROOT / "dataset/images/test").glob("*.jpg"))]

    def near_test(img: Path) -> bool:
        h = dhash(img)
        return any(bin(h ^ t).count("1") <= 6 for t in test_hashes)

    rows, boxes, dropped_dup = [], defaultdict(Counter), Counter()
    used: set[str] = set()

    def put(split: str, src: str, stem: str, img: Path, bxs: list[list[float]], dataset: str) -> None:
        if near_test(img):
            dropped_dup[dataset] += 1
            return
        name, k = f"{src}__{stem}", 2
        while name in used:              # tên cắt ngắn có thể trùng: thêm hậu tố
            name, k = f"{src}__{stem}-{k}", k + 1
        used.add(name)
        for kind in ("images", "labels"):
            (OUT / kind / split).mkdir(parents=True, exist_ok=True)
        shutil.copy2(lp(img), OUT / "images" / split / f"{name}.jpg")
        (OUT / "labels" / split / f"{name}.txt").write_text(
            "".join(f"{int(b[0])} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}\n" for b in bxs), encoding="utf-8")
        for b in bxs:
            boxes[split][int(b[0])] += 1
        rows.append((f"{name}.jpg", src, split, dataset))

    # HCCB đầy đủ; giữ nguyên nhóm val của v1
    v1_val, v1_train = set(), set()   # nhóm HCCB của v1 giữ nguyên split để so A/B công bằng
    with open(ROOT / "dataset/splits.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["source"].startswith("hccb-"):
                (v1_val if r["split"] == "val" else v1_train).add(r["source"][5:])
    hccb = dl / HCCB_DIR
    mapping = {i: hccb_class(n) for i, n in enumerate(read_names(hccb / "data.yaml"))}
    copies = collect(hccb)
    groups = defaultdict(list)
    for stem in copies:
        groups[stem[:36]].append(stem)
    order = sorted(groups)
    random.Random(args.seed).shuffle(order)
    total = sum(len(v) for v in groups.values())
    n_val = sum(len(groups[g]) for g in order if g[:8] in v1_val)
    assign = {}
    for g in sorted(order, key=lambda g: -len(groups[g])):
        if g[:8] in v1_val:
            assign[g] = "val_hccb"
        elif g[:8] in v1_train:
            assign[g] = "train"
        elif n_val < args.val_ratio * total:
            assign[g] = "val_hccb"
            n_val += len(groups[g])
        else:
            assign[g] = "train"
    for g in order:
        for stem in groups[g]:
            imgs = copies[stem]
            raw = {p: read_boxes(p.parent.parent / "labels" / f"{p.stem}.txt") for p in imgs}
            best = max(imgs, key=lambda p: uprightness(p, raw[p]))
            bxs = [[mapping[int(b[0])], *b[1:]] for b in raw[best] if mapping.get(int(b[0])) is not None]
            put(assign[g], f"hccb-{g[:8]}", stem[37:][:40] or stem[:8], best, bxs, "HCCB")

    # Bộ thêm
    def add_extra(dname: str, split_of) -> None:
        d = dl / dname
        if dname in (HCCB_DIR, BOS_DIR) or not (d / "data.yaml").exists():
            raise SystemExit(f"không dùng được bộ '{dname}' (thiếu data.yaml hoặc là bộ đã dùng)")
        names = read_names(d / "data.yaml")
        mp = {i: extra_class(n) for i, n in enumerate(names)}
        print(f"{dname}: lớp giữ lại = {[(n, CLASSES[mp[i]]) for i, n in enumerate(names) if mp[i] is not None]}")
        if not any(v is not None for v in mp.values()):
            raise SystemExit(f"bộ '{dname}' không có lớp coca/fanta/sprite nào (tên lớp: {names})")
        tag = re.sub(r"[^a-z0-9]+", "", dname.lower())[:10]
        for stem, imgs in sorted(collect(d).items()):
            img = imgs[0]   # bỏ bản augment trùng của Roboflow
            bxs = [[mp[int(b[0])], *b[1:]] for b in read_boxes(img.parent.parent / "labels" / f"{img.stem}.txt")
                   if mp.get(int(b[0])) is not None]
            cluster = re.sub(r"[\d_\-\s]+$", "", stem)[:30] or stem[:8]
            put(split_of(cluster), f"x{tag}-{re.sub(r'[^A-Za-z0-9]+', '', cluster)[:20]}",
                re.sub(r"[^A-Za-z0-9]+", "-", stem)[:40], img, bxs, dname)

    for dname in args.extra_val:
        add_extra(dname, lambda c: "val_new")
    for dname in args.extra_train:
        add_extra(dname, lambda c: "train")
    if args.extra_split:
        rng = random.Random(args.seed)
        memo = {}
        add_extra(args.extra_split, lambda c: memo.setdefault(c, "val_new" if rng.random() < 0.4 else "train"))

    splits = sorted({r[2] for r in rows})
    val = "val_new" if "val_new" in splits else "val_hccb"
    names = ", ".join(f"{i}: {c}" for i, c in enumerate(CLASSES))
    (OUT / "data.yaml").write_text(f"train: images/train\nval: images/{val}\ntest: ../images/test\n"
                                   f"names: {{{names}}}\n", encoding="utf-8")
    with open(OUT / "splits.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "source", "split", "dataset"])
        w.writerows(sorted(rows, key=lambda r: (r[2], r[0])))
    by = defaultdict(set)
    for _, src, sp, _ in rows:
        by[sp].add(src)
    for a in splits:
        for b in splits:
            assert a >= b or not (by[a] & by[b]), f"nguồn nằm ở cả {a} và {b}"
    print(f"\n{'split':9} {'ảnh':>5} {'nguồn':>6} " + " ".join(f"{c:>7}" for c in CLASSES))
    for sp in splits:
        n = sum(r[2] == sp for r in rows)
        print(f"{sp:9} {n:5d} {len(by[sp]):6d} " + " ".join(f"{boxes[sp][i]:7d}" for i in range(len(CLASSES))))
    if dropped_dup:
        print(f"Bỏ ảnh gần trùng với test: {dict(dropped_dup)}")
    print(f"\nval dùng để chọn checkpoint: {val}. Ghi dataset/v2/data.yaml (test = dataset/images/test, giữ nguyên).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
