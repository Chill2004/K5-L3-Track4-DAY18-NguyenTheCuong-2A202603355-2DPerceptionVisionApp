"""So nhiều model trên CÙNG một tập val (mục 6). Không dùng test.

    python src/compare_models.py --models models/final.pt models/exp-B.pt --val dataset/v2 val_hccb
    python src/compare_models.py --models models/final.pt models/exp-B.pt models/exp-C.pt --val dataset/v2 val_new

Mỗi model: chạy dự đoán một lần, tự chọn ngưỡng conf có MAE đếm nhỏ nhất trên chính tập val này
(cùng tiêu chí với select_threshold.py), rồi báo mAP50, P/R, MAE đếm, recall theo lớp ở ngưỡng đó.
Ghi bảng vào docs/compare-<split>.csv.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from common import CLASSES, ROOT, evaluate, load_gt, predict


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--val", nargs=2, metavar=("ROOT", "SPLIT"), required=True)
    args = ap.parse_args()
    root, split = ROOT / args.val[0], args.val[1]
    gts = load_gt(split, root)
    yaml = root / f"_compare_{split}.yaml"
    names = ", ".join(f"{i}: {c}" for i, c in enumerate(CLASSES))
    yaml.write_text(f"path: {root.as_posix()}\ntrain: images/{split}\nval: images/{split}\nnames: {{{names}}}\n",
                    encoding="utf-8")
    rows = []
    for mp in args.models:
        model = YOLO(str(ROOT / mp))
        m = model.val(data=str(yaml), split="val", imgsz=640, batch=8, workers=0, plots=False, verbose=False,
                      project=str(ROOT / "runs/compare"), name=Path(mp).stem, exist_ok=True)
        preds = predict(model, [g["path"] for g in gts.values()])
        best = min((evaluate(preds, gts, round(c, 2)) for c in np.arange(0.10, 0.81, 0.05)),
                   key=lambda r: (round(r["count_mae"], 3), -r["f1"]))
        rows.append([mp, f"{m.box.map50:.3f}", f"{m.box.map:.3f}", f"{best['conf']:.2f}", f"{best['precision']:.3f}",
                     f"{best['recall']:.3f}", f"{best['count_mae']:.3f}", f"{best['alert_recall']:.3f}",
                     *(f"{best['per_class'][c]['recall']:.3f}" for c in CLASSES)])
    yaml.unlink()
    head = ["model", "mAP50", "mAP50-95", "conf", "P", "R", "MAE_dem", "R_canh_bao", *[f"R_{c}" for c in CLASSES]]
    out = ROOT / f"docs/compare-{split}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([head, *rows])
    print(f"\nval = {args.val[0]}/{split}: {len(gts)} ảnh, {sum(len(g['cls']) for g in gts.values())} box")
    print("  ".join(f"{h:>10}" for h in head))
    for r in rows:
        print("  ".join(f"{v:>10}" for v in [Path(r[0]).stem, *r[1:]]))
    print(f"Ghi {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
