"""Chọn ngưỡng confidence trên VAL (không đụng test).

    python src/select_threshold.py

Quét conf 0.10 -> 0.80. App đếm chai để cảnh báo hết hàng, nên tiêu chí chọn là MAE đếm nhỏ nhất
trên val; hoà thì lấy F1 cao hơn. Ghi:
    models/conf.txt          ngưỡng đã chọn (một dòng)
    docs/val-threshold.csv   bảng quét để đưa vào report
"""
from __future__ import annotations

import csv

import numpy as np
from ultralytics import YOLO

from common import CONF_FILE, MODEL, ROOT, evaluate, load_gt, predict


def main() -> None:
    gts = load_gt("val")
    preds = predict(YOLO(str(MODEL)), [g["path"] for g in gts.values()])
    rows = [evaluate(preds, gts, round(c, 2)) for c in np.arange(0.10, 0.81, 0.05)]

    print(f"{'conf':>5} {'P':>6} {'R':>6} {'F1':>6} {'MAE đếm':>8} {'P cảnh báo':>11} {'R cảnh báo':>11}")
    for r in rows:
        print(f"{r['conf']:5.2f} {r['precision']:6.3f} {r['recall']:6.3f} {r['f1']:6.3f} {r['count_mae']:8.3f}"
              f" {r['alert_precision']:11.3f} {r['alert_recall']:11.3f}")
    best = min(rows, key=lambda r: (round(r["count_mae"], 3), -r["f1"]))

    with open(ROOT / "docs/val-threshold.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["conf", "precision", "recall", "f1", "count_mae", "alert_precision", "alert_recall"])
        for r in rows:
            w.writerow([r["conf"], *(f"{r[k]:.4f}" for k in
                                     ("precision", "recall", "f1", "count_mae", "alert_precision", "alert_recall"))])
    CONF_FILE.write_text(f"{best['conf']:.2f}\n", encoding="utf-8")
    print(f"\nChọn conf = {best['conf']:.2f} (MAE đếm val = {best['count_mae']:.3f}, F1 = {best['f1']:.3f}).")
    print("Đã ghi models/conf.txt và docs/val-threshold.csv. Chốt cấu hình rồi mới chạy src/evaluate_test.py.")


if __name__ == "__main__":
    main()
