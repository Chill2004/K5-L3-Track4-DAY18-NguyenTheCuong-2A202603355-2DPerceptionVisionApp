"""So nhãn test gốc (dataset/raw/labels) với nhãn đã sửa (dataset/labels/test), ảnh ghép trước | sau.

    python src/data/compare_labels.py

Chỉ vẽ các ảnh có nhãn thay đổi, vào runs/label-review/. Màu:
    xám mảnh  box giữ nguyên
    đỏ        box bị xoá (vẽ ở ảnh trái)
    xanh lá   box thêm mới (vẽ ở ảnh phải)
    cam       box đổi lớp (vẽ cả hai bên, kèm tên lớp cũ -> mới)
Ghi thêm runs/label-review/changes.csv: số box thêm / xoá / đổi lớp mỗi ảnh.
"""
from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
NAMES = (ROOT / "dataset/raw/classes.txt").read_text(encoding="utf-8").split()
try:
    FONT = ImageFont.truetype("arial.ttf", 13)   # font có dấu tiếng Việt
except OSError:
    FONT = ImageFont.load_default()
SAME_IOU = 0.9   # box gần như trùng toạ độ coi là cùng một box


def read(p: Path) -> list[tuple[int, float, float, float, float]]:
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        v = line.split()
        if len(v) >= 5:
            c, cx, cy, w, h = int(v[0]), *map(float, v[1:5])
            out.append((c, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return out


def iou(a, b) -> float:
    ix = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    iy = max(0, min(a[4], b[4]) - max(a[2], b[2]))
    inter = ix * iy
    ua = (a[3] - a[1]) * (a[4] - a[2]) + (b[3] - b[1]) * (b[4] - b[2]) - inter
    return inter / ua if ua > 0 else 0.0


def diff(old, new):
    """Ghép box cũ-mới theo IoU >= SAME_IOU. Trả về: giữ, đổi lớp (cũ, mới), xoá, thêm."""
    used, kept, relabel, removed = set(), [], [], []
    for o in old:
        best, bi = 0.0, None
        for j, n in enumerate(new):
            if j not in used and (s := iou(o, n)) > best:
                best, bi = s, j
        if bi is not None and best >= SAME_IOU:
            used.add(bi)
            (kept if new[bi][0] == o[0] else relabel).append((o, new[bi]))
        else:
            removed.append(o)
    added = [n for j, n in enumerate(new) if j not in used]
    return kept, relabel, removed, added


def main() -> None:
    out = ROOT / "runs/label-review"
    out.mkdir(parents=True, exist_ok=True)
    for old_img in out.glob("*.jpg"):
        old_img.unlink()
    rows, tot = [], [0, 0, 0]
    for img in sorted((ROOT / "dataset/images/test").glob("*.jpg")):
        old = read(ROOT / "dataset/raw/labels" / f"{img.stem}.txt")
        new = read(ROOT / "dataset/labels/test" / f"{img.stem}.txt")
        if old == new:
            continue
        kept, relabel, removed, added = diff(old, new)
        if not (relabel or removed or added):
            continue
        im = Image.open(img).convert("RGB")
        W, H = im.size
        L, R = im.copy(), im.copy()
        dl, dr = ImageDraw.Draw(L), ImageDraw.Draw(R)
        sc = lambda b: [b[1] * W, b[2] * H, b[3] * W, b[4] * H]
        for o, n in kept:
            dl.rectangle(sc(o), outline=(150, 150, 150), width=1)
            dr.rectangle(sc(n), outline=(150, 150, 150), width=1)
        for b in removed:
            dl.rectangle(sc(b), outline=(255, 0, 0), width=3)
            dl.text((b[1] * W + 2, b[2] * H + 1), f"xoá {NAMES[b[0]]}", fill=(255, 0, 0), font=FONT)
        for b in added:
            dr.rectangle(sc(b), outline=(0, 230, 0), width=3)
            dr.text((b[1] * W + 2, b[2] * H + 1), f"thêm {NAMES[b[0]]}", fill=(0, 230, 0), font=FONT)
        for o, n in relabel:
            for d, b in ((dl, o), (dr, n)):
                d.rectangle(sc(b), outline=(255, 150, 0), width=3)
            dr.text((n[1] * W + 2, n[2] * H + 1), f"{NAMES[o[0]]}->{NAMES[n[0]]}", fill=(255, 150, 0), font=FONT)
        canvas = Image.new("RGB", (W * 2 + 10, H + 28), (30, 30, 30))
        canvas.paste(L, (0, 28))
        canvas.paste(R, (W + 10, 28))
        d = ImageDraw.Draw(canvas)
        d.text((6, 8), f"TRƯỚC ({len(old)} box)  {img.stem}", fill=(255, 255, 255), font=FONT)
        d.text((W + 16, 8), f"SAU ({len(new)} box)  +{len(added)} thêm  -{len(removed)} xoá  "
                            f"~{len(relabel)} đổi lớp", fill=(255, 255, 255), font=FONT)
        canvas.save(out / f"{img.stem}.jpg", quality=90)
        rows.append([img.name, len(old), len(new), len(added), len(removed), len(relabel)])
        tot[0] += len(added); tot[1] += len(removed); tot[2] += len(relabel)

    with open(out / "changes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "box_truoc", "box_sau", "them", "xoa", "doi_lop"])
        w.writerows(rows)
    print(f"{len(rows)} ảnh thay đổi: +{tot[0]} thêm, -{tot[1]} xoá, ~{tot[2]} đổi lớp")
    print(f"Ảnh so sánh: {out.relative_to(ROOT)}  ·  bảng: {(out / 'changes.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
