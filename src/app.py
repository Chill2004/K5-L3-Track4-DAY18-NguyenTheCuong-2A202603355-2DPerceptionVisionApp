"""Kiểm kê kệ nước ngọt: đếm Coca-Cola / Fanta / Sprite và cảnh báo nhãn hàng sắp hết.

Web (Gradio):
    python src/app.py                      # mở http://127.0.0.1:7860

Dòng lệnh (không cần Gradio), lưu ảnh kết quả có bảng tóm tắt:
    python src/app.py --cli anh1.jpg anh2.jpg --out docs/demo

Model: models/final.pt. Ngưỡng conf: models/conf.txt (chọn trên val). Ngưỡng "sắp hết": LOW_STOCK
trong src/common.py (<= 3 chai). Mỗi lần kiểm kê trên web được ghi vào runs/inventory-log.csv.
"""
from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES, LOW_STOCK, MODEL, ROOT, read_conf  # noqa: E402

LABELS = {"coca": "Coca-Cola", "fanta": "Fanta", "sprite": "Sprite"}
COLORS = {"coca": (230, 30, 40), "fanta": (255, 140, 0), "sprite": (30, 190, 60)}
LOG = ROOT / "runs/inventory-log.csv"


def font(size: int) -> ImageFont.FreeTypeFont:
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


_model: YOLO | None = None
MODEL_PATH = MODEL
SMALL_BOX = 0.06   # chai cao < 6% chiều cao ảnh: chụp quá xa, model dễ bỏ sót

TIPS = """**Mẹo chụp để đếm chính xác** (model yếu nhất với ảnh chụp xiên và chai nhỏ ở xa):
1. Đứng **thẳng trước kệ**, không chụp dọc theo lối đi.
2. Mỗi ảnh chụp **1–3 tầng kệ**, chai đủ lớn (cao khoảng 1/10 ảnh trở lên).
3. Đủ sáng, không loá đèn tủ lạnh; mở cửa tủ nếu kính mờ.
4. Kệ dài thì chụp nhiều ảnh, mỗi ảnh một đoạn."""


def model() -> YOLO:
    global _model
    if _model is None:
        _model = YOLO(str(MODEL_PATH))
    return _model


def status(n: int, low: int) -> str:
    if n == 0:
        return "HẾT HÀNG"
    if n <= low:
        return "SẮP HẾT"
    return "Đủ hàng"


def inspect(image: Image.Image, conf: float, low: int) -> tuple[Image.Image, dict[str, int], list[str]]:
    """Chạy model, đếm theo nhãn hàng, vẽ box. Trả về ảnh, số đếm, danh sách cảnh báo."""
    image = image.convert("RGB")
    r = model().predict(image, conf=conf, imgsz=640, verbose=False, max_det=300)[0]
    counts = dict.fromkeys(CLASSES, 0)
    out = image.copy()
    d = ImageDraw.Draw(out)
    w = max(2, round(max(out.size) / 400))
    f = font(max(12, round(max(out.size) / 55)))
    for (x0, y0, x1, y1), c, p in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
        name = CLASSES[int(c)]
        counts[name] += 1
        d.rectangle([x0, y0, x1, y1], outline=COLORS[name], width=w)
        d.text((x0 + w, y0 + w), f"{p:.2f}", fill=COLORS[name], font=f)
    alerts = [f"{LABELS[c]}: {status(n, low).lower()} ({n} chai)" for c, n in counts.items() if n <= low]
    return out, counts, alerts


def photo_hint(image: Image.Image, conf: float) -> str | None:
    """Gợi ý chụp lại khi chai trong ảnh quá nhỏ (dựa trên chiều cao box dự đoán)."""
    r = model().predict(image.convert("RGB"), conf=conf, imgsz=640, verbose=False, max_det=300)[0]
    if len(r.boxes) == 0:
        return "Không thấy chai Coca-Cola/Fanta/Sprite nào. Nếu kệ có hàng, hãy chụp gần và thẳng hơn."
    h = sorted(r.boxes.xywhn[:, 3].tolist())
    if h[len(h) // 2] < SMALL_BOX:
        return "Chai trong ảnh rất nhỏ (chụp xa hoặc chụp xiên): số đếm có thể thiếu. Hãy chụp gần và thẳng mặt kệ hơn."
    return None


def with_panel(img: Image.Image, counts: dict[str, int], alerts: list[str], low: int, conf: float) -> Image.Image:
    """Ghép bảng tóm tắt bên phải ảnh (dùng cho CLI / demo)."""
    W, H = img.size
    pw = max(300, W // 2)
    canvas = Image.new("RGB", (W + pw, max(H, 330)), (250, 250, 250))
    canvas.paste(img, (0, 0))
    d = ImageDraw.Draw(canvas)
    fb, fs = font(22), font(16)
    x, y = W + 18, 16
    d.text((x, y), "Kiểm kê kệ nước ngọt", fill=(20, 20, 20), font=fb); y += 40
    for c, n in counts.items():
        st = status(n, low)
        d.rectangle([x, y + 4, x + 16, y + 20], fill=COLORS[c])
        d.text((x + 26, y), f"{LABELS[c]}: {n} chai", fill=(20, 20, 20), font=fs)
        d.text((x + 190, y), st, fill=(200, 0, 0) if st != "Đủ hàng" else (0, 140, 0), font=fs)
        y += 30
    y += 10
    if alerts:
        d.text((x, y), "CẢNH BÁO bổ sung hàng:", fill=(200, 0, 0), font=fs); y += 26
        for a in alerts:
            d.text((x + 10, y), "- " + a, fill=(200, 0, 0), font=fs); y += 24
    else:
        d.text((x, y), "Không có nhãn hàng nào sắp hết.", fill=(0, 140, 0), font=fs); y += 26
    d.text((x, canvas.height - 50), f"conf = {conf:.2f} (chọn trên val)", fill=(110, 110, 110), font=fs)
    d.text((x, canvas.height - 28), f"sắp hết khi <= {low} chai", fill=(110, 110, 110), font=fs)
    return canvas


def log(source: str, counts: dict[str, int], alerts: list[str]) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    new = not LOG.exists()
    with open(LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "image", *CLASSES, "alerts"])
        w.writerow([f"{datetime.now():%Y-%m-%d %H:%M:%S}", source, *counts.values(), " | ".join(alerts)])


def run_cli(paths: list[str], out_dir: Path, conf: float, low: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in map(Path, paths):
        img, counts, alerts = inspect(Image.open(p), conf, low)
        dest = out_dir / f"{p.stem}-ket-qua.jpg"
        with_panel(img, counts, alerts, low, conf).save(dest, quality=90)
        print(f"{p.name}: " + ", ".join(f"{LABELS[c]} {n}" for c, n in counts.items())
              + (f"  ->  CẢNH BÁO: {'; '.join(alerts)}" if alerts else "  ->  đủ hàng") + f"  [{dest}]")
        hint = photo_hint(Image.open(p), conf)
        if hint:
            print(f"    ảnh: {hint}")


def run_web(conf: float, low: int, share: bool) -> None:
    import gradio as gr

    def on_run(image, conf_v, low_v):
        if image is None:
            return None, [], "Hãy tải lên một ảnh kệ hàng."
        img, counts, alerts = inspect(image, conf_v, int(low_v))
        log(getattr(image, "filename", "") or "upload", counts, alerts)
        table = [[LABELS[c], n, status(n, int(low_v))] for c, n in counts.items()]
        if alerts:
            msg = "### ⚠️ Cần bổ sung hàng\n" + "\n".join(f"- **{a}**" for a in alerts)
        else:
            msg = f"### ✅ Đủ hàng\nCả ba nhãn hàng đều còn hơn {int(low_v)} chai trên kệ."
        msg += f"\n\nTổng: {sum(counts.values())} chai được nhận diện."
        return img, table, msg

    examples = sorted((ROOT / "docs/demo/input").glob("*.jpg")) if (ROOT / "docs/demo/input").exists() else []
    with gr.Blocks(title="Kiểm kê kệ nước ngọt") as demo:
        gr.Markdown("# Kiểm kê kệ nước ngọt\nChụp ảnh kệ hoặc tủ lạnh, app đếm chai **Coca-Cola, Fanta, Sprite** "
                    "và cảnh báo nhãn hàng nào sắp hết. Chai hãng khác (Pepsi, 7Up, Mirinda…) không được đếm.")
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="pil", label="Ảnh kệ hàng")
                conf_s = gr.Slider(0.1, 0.9, value=conf, step=0.05, label="Ngưỡng confidence (mặc định chọn trên val)")
                low_s = gr.Slider(0, 10, value=low, step=1, label="Cảnh báo khi còn ≤ N chai")
                btn = gr.Button("Kiểm kê", variant="primary")
                gr.Markdown(TIPS)
            with gr.Column():
                out_img = gr.Image(label="Kết quả nhận diện")
                msg = gr.Markdown()
                table = gr.Dataframe(headers=["Nhãn hàng", "Số chai", "Trạng thái"], label="Số đếm")
        if examples:
            gr.Examples([[str(p)] for p in examples], inputs=[inp])
        btn.click(on_run, [inp, conf_s, low_s], [out_img, table, msg], api_name="kiem_ke")
    demo.launch(share=share)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cli", nargs="+", metavar="ẢNH", help="chạy không giao diện trên các ảnh này")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/app")
    ap.add_argument("--low", type=int, default=LOW_STOCK)
    ap.add_argument("--share", action="store_true", help="tạo link Gradio công khai tạm thời")
    ap.add_argument("--model", type=Path, default=MODEL, help="trọng số (mặc định models/final.pt)")
    ap.add_argument("--conf", type=float, default=None, help="ngưỡng (mặc định đọc models/conf.txt)")
    args = ap.parse_args()
    global MODEL_PATH
    MODEL_PATH = args.model
    conf = args.conf if args.conf is not None else read_conf()
    if args.cli:
        run_cli(args.cli, args.out, conf, args.low)
    else:
        run_web(conf, args.low, args.share)


if __name__ == "__main__":
    main()
