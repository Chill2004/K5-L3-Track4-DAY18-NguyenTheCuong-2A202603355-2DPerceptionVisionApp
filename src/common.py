"""Hàm dùng chung cho chọn ngưỡng (val), đo test và app.

Chỉ số của app (không chỉ mAP):
  * precision / recall theo box ở một ngưỡng conf, ghép box cùng lớp với IoU >= 0.5;
  * MAE đếm: trung bình |số dự đoán - số thật| trên mỗi cặp (ảnh, lớp);
  * cảnh báo sắp hết: một lớp "sắp hết" trong ảnh khi số vật <= LOW_STOCK. So cảnh báo của app
    (theo số đếm dự đoán) với cảnh báo đúng (theo số đếm nhãn) trên mỗi cặp (ảnh, lớp).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = ROOT / "dataset/data.yaml"
MODEL = ROOT / "models/final.pt"
CONF_FILE = ROOT / "models/conf.txt"
CLASSES = ["coca", "fanta", "sprite"]
LOW_STOCK = 3          # <= 3 chai của một nhãn hàng trong ảnh kệ thì cảnh báo cần bổ sung
IOU = 0.5


def read_conf() -> float:
    return float(CONF_FILE.read_text(encoding="utf-8").split()[0])


def xywhn_to_xyxyn(b: np.ndarray) -> np.ndarray:
    return np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2,
                     b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], axis=1)


def load_gt(split: str, root: Path = ROOT / "dataset") -> dict[str, dict]:
    """stem -> {"path", "cls" (N,), "xyxy" (N,4) toạ độ chuẩn hoá}. Ảnh ở <root>/images/<split>."""
    out = {}
    for img in sorted((root / "images" / split).glob("*.jpg")):
        lbl = root / "labels" / split / f"{img.stem}.txt"
        rows = [l.split() for l in lbl.read_text(encoding="utf-8").splitlines() if l.strip()] if lbl.exists() else []
        arr = np.array(rows, dtype=float).reshape(-1, 5)
        out[img.stem] = {"path": img, "cls": arr[:, 0].astype(int), "xyxy": xywhn_to_xyxyn(arr[:, 1:])}
    return out


def predict(model, paths: list[Path], conf: float = 0.001, imgsz: int = 640, batch: int = 8) -> dict[str, dict]:
    """Chạy model một lần ở conf thấp, lọc ngưỡng sau. stem -> {"cls", "conf", "xyxy"}."""
    out = {}
    for i in range(0, len(paths), batch):
        chunk = paths[i:i + batch]
        for p, r in zip(chunk, model.predict([str(x) for x in chunk], conf=conf, imgsz=imgsz,
                                             verbose=False, max_det=300)):
            b = r.boxes
            out[p.stem] = {"cls": b.cls.cpu().numpy().astype(int), "conf": b.conf.cpu().numpy(),
                           "xyxy": b.xyxyn.cpu().numpy()}
    return out


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0]); y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2]); y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def match(pred: dict, gt: dict, conf: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ghép tham lam theo conf giảm dần, cùng lớp, IoU >= 0.5.
    Trả về: keep (mask dự đoán >= conf), tp (mask trên dự đoán giữ lại), gt_hit (mask trên nhãn)."""
    keep = pred["conf"] >= conf
    pc, pb, ps = pred["cls"][keep], pred["xyxy"][keep], pred["conf"][keep]
    order = np.argsort(-ps)
    tp = np.zeros(len(pc), bool)
    hit = np.zeros(len(gt["cls"]), bool)
    ious = iou_matrix(pb, gt["xyxy"])
    for i in order:
        cand = np.where((gt["cls"] == pc[i]) & ~hit)[0]
        if len(cand):
            j = cand[np.argmax(ious[i, cand])]
            if ious[i, j] >= IOU:
                tp[i], hit[j] = True, True
    return keep, tp, hit


def evaluate(preds: dict, gts: dict, conf: float, low: int = LOW_STOCK) -> dict:
    nc = len(CLASSES)
    tp = np.zeros(nc); fp = np.zeros(nc); fn = np.zeros(nc)
    abs_err, a_tp, a_fp, a_fn, per_image = [], 0, 0, 0, []
    for stem, gt in gts.items():
        pred = preds[stem]
        keep, t, hit = match(pred, gt, conf)
        pc = pred["cls"][keep]
        for c in range(nc):
            tp[c] += (t & (pc == c)).sum(); fp[c] += (~t & (pc == c)).sum()
            fn[c] += (~hit & (gt["cls"] == c)).sum()
        n_true = np.bincount(gt["cls"], minlength=nc)
        n_pred = np.bincount(pc, minlength=nc)
        abs_err.extend(np.abs(n_pred - n_true))
        alert_true, alert_pred = n_true <= low, n_pred <= low
        a_tp += (alert_true & alert_pred).sum(); a_fp += (~alert_true & alert_pred).sum()
        a_fn += (alert_true & ~alert_pred).sum()
        per_image.append({"stem": stem, "true": n_true.tolist(), "pred": n_pred.tolist(),
                          "err": int(np.abs(n_pred - n_true).sum()), "fp": int((~t).sum()), "fn": int((~hit).sum())})
    div = lambda a, b: float(a / b) if b else 0.0
    P, R = div(tp.sum(), tp.sum() + fp.sum()), div(tp.sum(), tp.sum() + fn.sum())
    return {
        "conf": conf, "precision": P, "recall": R, "f1": div(2 * P * R, P + R),
        "per_class": {c: {"precision": div(tp[i], tp[i] + fp[i]), "recall": div(tp[i], tp[i] + fn[i]),
                          "n_true": int(tp[i] + fn[i])} for i, c in enumerate(CLASSES)},
        "count_mae": float(np.mean(abs_err)),
        "alert_precision": div(a_tp, a_tp + a_fp), "alert_recall": div(a_tp, a_tp + a_fn),
        "alert_support": int(a_tp + a_fn), "images": per_image,
    }
