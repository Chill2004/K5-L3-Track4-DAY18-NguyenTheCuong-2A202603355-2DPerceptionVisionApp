"""Đo mô hình ĐÃ CHỐT trên TEST một lần. Không chọn lại ngưỡng hay checkpoint sau khi chạy.

    python src/evaluate_test.py

Dùng models/final.pt và ngưỡng trong models/conf.txt (chọn trên val). Ghi:
    docs/test-metrics.txt     mAP, P/R ở ngưỡng app, MAE đếm, cảnh báo sắp hết
    docs/test-per-image.csv   số đếm thật / dự đoán từng ảnh
    docs/errors/*.jpg         các ảnh đếm sai nhiều nhất: xanh = trúng, đỏ = báo nhầm, vàng = bỏ sót
"""
from __future__ import annotations

import csv
from datetime import datetime

from PIL import Image, ImageDraw
from ultralytics import YOLO

from common import CLASSES, DATA_YAML, LOW_STOCK, MODEL, ROOT, evaluate, load_gt, match, predict, read_conf

N_ERRORS = 6


def draw_errors(stem: str, gt: dict, pred: dict, conf: float, out_dir) -> None:
    im = Image.open(gt["path"]).convert("RGB")
    W, H = im.size
    d = ImageDraw.Draw(im)
    keep, tp, hit = match(pred, gt, conf)
    sc = lambda b: [b[0] * W, b[1] * H, b[2] * W, b[3] * H]
    for b, c, ok in zip(pred["xyxy"][keep], pred["cls"][keep], tp):
        d.rectangle(sc(b), outline=(0, 220, 0) if ok else (255, 0, 0), width=2)
        if not ok:
            d.text((b[0] * W + 2, b[1] * H + 1), f"FP {CLASSES[c]}", fill=(255, 0, 0))
    for b, c, h in zip(gt["xyxy"], gt["cls"], hit):
        if not h:
            d.rectangle(sc(b), outline=(255, 220, 0), width=2)
            d.text((b[0] * W + 2, b[3] * H - 11), f"FN {CLASSES[c]}", fill=(255, 220, 0))
    im.save(out_dir / f"{stem}.jpg", quality=90)


def main() -> None:
    conf = read_conf()
    model = YOLO(str(MODEL))
    m = model.val(data=str(DATA_YAML), split="test", imgsz=640, batch=8, workers=0, plots=False,
                  project=str(ROOT / "runs/test"), name="final", exist_ok=True)
    gts = load_gt("test")
    preds = predict(model, [g["path"] for g in gts.values()])
    r = evaluate(preds, gts, conf)

    lines = [
        f"# Đo test một lần · {datetime.now():%Y-%m-%d %H:%M}",
        f"model: models/final.pt · ngưỡng conf (chọn trên val): {conf:.2f} · IoU ghép box: 0.5",
        f"số ảnh test: {len(gts)} · số box thật: {sum(len(g['cls']) for g in gts.values())}",
        "",
        f"Kết quả test: mAP50 = {m.box.map50:.3f}",
        f"mAP50-95 = {m.box.map:.3f}",
        f"Ở ngưỡng {conf:.2f}: precision = {r['precision']:.3f}, recall = {r['recall']:.3f}, F1 = {r['f1']:.3f}",
        f"MAE đếm mỗi (ảnh, nhãn hàng) = {r['count_mae']:.3f}",
        f"Cảnh báo sắp hết (<= {LOW_STOCK} chai): precision = {r['alert_precision']:.3f}, "
        f"recall = {r['alert_recall']:.3f} trên {r['alert_support']} ca cần cảnh báo",
        "",
        "Theo lớp ở ngưỡng app:",
    ]
    for i, c in enumerate(CLASSES):
        pc = r["per_class"][c]
        lines.append(f"  {c:7} P = {pc['precision']:.3f}  R = {pc['recall']:.3f}  AP50 = {m.box.ap50[i]:.3f}  AP50-95 = {m.box.maps[i]:.3f}"
                     f"  ({pc['n_true']} box)")
    text = "\n".join(lines) + "\n"
    (ROOT / "docs/test-metrics.txt").write_text(text, encoding="utf-8")
    print(text)

    with open(ROOT / "docs/test-per-image.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", *[f"true_{c}" for c in CLASSES], *[f"pred_{c}" for c in CLASSES], "count_err", "fp", "fn"])
        for im in r["images"]:
            w.writerow([im["stem"], *im["true"], *im["pred"], im["err"], im["fp"], im["fn"]])

    out_dir = ROOT / "docs/errors"
    out_dir.mkdir(parents=True, exist_ok=True)
    worst = sorted(r["images"], key=lambda x: -(x["fp"] + x["fn"]))[:N_ERRORS]
    for im in worst:
        draw_errors(im["stem"], gts[im["stem"]], preds[im["stem"]], conf, out_dir)
    print(f"Ghi docs/test-metrics.txt, docs/test-per-image.csv và {len(worst)} ảnh lỗi trong docs/errors/.")


if __name__ == "__main__":
    main()
