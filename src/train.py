"""Fine-tune YOLO26n trên dataset/data.yaml, rồi chép weights và log ra khỏi runs/.

    python src/train.py                       # GPU 0, 50 epoch, ảnh 640
    python src/train.py --device cpu --epochs 10 --imgsz 320   # máy không có GPU

Lý do cấu hình mặc định:
  * yolo26n (nano): GPU 4 GB (GTX 1650 Ti) train được batch 8 ở 640; app cần chạy nhanh.
  * imgsz 640: ảnh kệ có nhiều chai nhỏ ở xa, giảm kích thước sẽ mất vật nhỏ.
  * fliplr 0.5 (lật ngang) giữ; flipud 0 (không lật dọc) vì chai trên kệ luôn đứng.
  * Ultralytics tự giữ best.pt theo mAP trên val; test không dùng ở bước này.

Đầu ra: models/final.pt, docs/train-log.csv, docs/train-args.yaml, docs/train-curves.png.

Thử nghiệm cải tiến (mục 6), lưu riêng, không ghi đè model đã chốt:
    python src/train.py --data dataset/v2/data.yaml --aug-oblique --tag B
    -> models/exp-B.pt, docs/exp-B/train-log.csv, docs/exp-B/train-args.yaml, docs/exp-B/train-curves.png
--aug-oblique: degrees 3, shear 3, perspective 0.0005, scale 0.7 để mô phỏng ảnh chụp xiên, chai xa/nhỏ.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--name", default="coca-fanta-sprite")
    ap.add_argument("--data", default="dataset/data.yaml")
    ap.add_argument("--aug-oblique", action="store_true", help="augmentation phối cảnh / xoay / co giãn mạnh hơn")
    ap.add_argument("--tag", default=None, help="tên thử nghiệm; lưu models/exp-<tag>.pt thay vì models/final.pt")
    ap.add_argument("--resume", action="store_true", help="chạy tiếp lượt train bị dừng (cùng --tag/--name)")
    args = ap.parse_args()

    aug = dict(degrees=3.0, shear=3.0, perspective=0.0005, scale=0.7) if args.aug_oblique else {}
    run_dir = ROOT / "runs/train" / (f"exp-{args.tag}" if args.tag else args.name)
    if args.resume:
        # Chạy tiếp lượt train bị dừng: cấu hình đọc lại từ runs/train/<tên>/weights/last.pt
        model = YOLO(str(run_dir / "weights/last.pt"))
        model.train(resume=True)
    else:
        model = YOLO(args.model)
        model.train(data=str(ROOT / args.data), epochs=args.epochs, imgsz=args.imgsz,
                    batch=args.batch, device=args.device, workers=args.workers, seed=0, deterministic=True,
                    flipud=0.0, fliplr=0.5, patience=15, project=str(ROOT / "runs/train"),
                    name=run_dir.name, exist_ok=False, plots=True, **aug)
    save_dir = Path(model.trainer.save_dir)
    print(f"Thư mục train: {save_dir}")

    weights = ROOT / ("models/final.pt" if not args.tag else f"models/exp-{args.tag}.pt")
    docs = ROOT / ("docs" if not args.tag else f"docs/exp-{args.tag}")
    weights.parent.mkdir(exist_ok=True)
    docs.mkdir(parents=True, exist_ok=True)
    shutil.copy2(save_dir / "weights/best.pt", weights)
    shutil.copy2(save_dir / "results.csv", docs / "train-log.csv")
    shutil.copy2(save_dir / "args.yaml", docs / "train-args.yaml")
    if (save_dir / "results.png").exists():
        shutil.copy2(save_dir / "results.png", docs / "train-curves.png")
    print(f"Đã chép {weights.relative_to(ROOT)} và log vào {docs.relative_to(ROOT)}/")
    print("Tiếp theo: python src/select_threshold.py")


if __name__ == "__main__":
    main()
