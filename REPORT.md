# Kiểm kê kệ nước ngọt: đếm Coca-Cola, Fanta, Sprite và cảnh báo sắp hết hàng

## 1. Ý tưởng

**Người dùng:** nhân viên giám sát thị trường (merchandiser) của nhà phân phối nước ngọt, hoặc chủ tiệm tạp hoá và siêu thị mini.

**Tình huống:** người dùng chụp một ảnh kệ hoặc tủ lạnh nước ngọt. App đếm số chai Coca-Cola, Fanta và Sprite đang bày, rồi cảnh báo nhãn hàng nào còn **≤ 3 chai** (sắp hết) hoặc **0 chai** (hết hàng) để bổ sung. Chai của hãng khác (Pepsi, 7Up, Mirinda, Thums Up…) không được đếm.

**Con số cho biết app dùng được**, đo trên ảnh cửa hàng mà model chưa thấy:

- **Recall cảnh báo sắp hết ≥ 0.9:** bỏ sót một kệ sắp hết thì mất doanh thu, còn báo nhầm chỉ tốn một lần kiểm tra.
- **MAE đếm ≤ 1 chai** trên mỗi cặp (ảnh, nhãn hàng).

Kết quả (mục 4): recall cảnh báo trên test là 0.950, **đạt**. MAE đếm là 2.613, **chưa đạt**.

## 2. Dữ liệu (data card)

**Nguồn.** Không tự chụp. Dữ liệu được tuyển chọn từ hai bộ công khai trên Roboflow Universe, cả hai đều có license **CC BY 4.0**:

| Bộ | Nội dung gốc | Dùng cho |
|---|---|---|
| [HCCB MT SKU Only v1](https://universe.roboflow.com/prashants-workspace-nteym/hccb-mt-sku-only/dataset/1) | 4.831 ảnh export (2.086 ảnh gốc, mỗi ảnh có 2–3 bản xoay 90° do augment), 80 lớp SKU của Coca-Cola tại cửa hàng ở Ấn Độ | train + val |
| [bottle on shelves v4](https://universe.roboflow.com/object-usecase/bottle-on-shelves/dataset/4) | 150 ảnh kệ ở nhiều quốc gia (Thổ Nhĩ Kỳ, Nga, Pakistan…), 3 lớp coca / fanta / sprite, ảnh đã kéo giãn về 640×640 | test |

**Phần tự làm** ([src/data/import_roboflow.py](src/data/import_roboflow.py), [src/data/split_by_source.py](src/data/split_by_source.py)):

1. **Định nghĩa lại bài toán và gộp nhãn.** 80 SKU của HCCB được gộp về 3 lớp: tên có "Coca"/"Coke" → coca, "Fanta" → fanta, "Sprite" → sprite (pack nhiều chai tính là 1 vật). Box của các SKU hãng khác bị bỏ, để thống nhất với bottle on shelves, nơi chai hãng khác cũng không được gán nhãn.
2. **Bỏ bản augment trùng.** Mỗi ảnh gốc HCCB chỉ giữ một bản: bản có trung vị tỉ lệ cao/rộng của box lớn nhất, tức là chai đứng thẳng. Bỏ 1.035 bản xoay. Bỏ thêm 2 ảnh trùng trong bottle on shelves.
3. **Lấy mẫu theo nguồn.** Nguồn của HCCB là nhóm UUID đầu tên file, mỗi nhóm là một lần chụp tại cửa hàng (275 nhóm). Lấy nguyên nhóm đến tối đa 800 ảnh (107 nhóm) để train vừa sức GPU 4 GB.
4. **Soát và sửa nhãn test** (các đoạn bên dưới).

**Chia dữ liệu và vì sao không rò rỉ.** Bỏ hoàn toàn cách chia ngẫu nhiên theo ảnh của Roboflow. HCCB được chia train/val **theo nhóm UUID**: nhóm lớn được gán trước vào split đang thiếu nhiều nhất, tỉ lệ khoảng 85/15. **Toàn bộ bottle on shelves làm test**, nên test là cửa hàng, quốc gia và người chụp khác hẳn train. Script kiểm tra không nguồn nào nằm ở hai split. Bảng `file → nguồn → split` ở [dataset/splits.csv](dataset/splits.csv).

| split | ảnh | nguồn | box coca | box fanta | box sprite |
|---|---:|---:|---:|---:|---:|
| train | 680 | 79 nhóm HCCB | 2.894 | 1.352 | 3.044 |
| val | 120 | 28 nhóm HCCB | 584 | 384 | 548 |
| test | 148 | bottle on shelves | 1.241 | 597 | 784 |

**Riêng tư.** Dữ liệu là ảnh kệ hàng công khai, không chụp người. Một ảnh test có poster quảng cáo in hình người mẫu, nhưng không có khuôn mặt người lạ chụp trực tiếp.

Ngày 02/12/2026, trợ lý AI rà soát nhãn của 148 ảnh test bằng cách vẽ box YOLO lên ảnh và phóng to các trường hợp nghi sai. Lượt rà soát và sửa ban đầu mất khoảng 2 phút 30 giây. Bản hiện tại cập nhật 31 tệp nhãn, gồm 32 box thêm, 22 box đổi lớp và 108 box xóa. Ví dụ, 12 chai Sprite trong ảnh `bos__77.jpg` ban đầu bị gán thành Coca-Cola. Một số chai 7Up và Mirinda cũng bị gán nhầm vào các lớp mục tiêu.

Sau khi sửa, tập test có 2.605 box (1.225 Coca-Cola, 597 Fanta và 783 Sprite), giảm từ 2.681 box. Cả 148 ảnh đều có tệp nhãn tương ứng, trong đó 5 tệp rỗng sau khi bỏ các nhãn ngoài phạm vi. Đã kiểm tra mã lớp, định dạng, biên tọa độ và dòng nhãn trùng hệt. Các chai nhỏ, mờ hoặc bị che khuất có thể vẫn còn sai sót.

Ở lượt kiểm tra tiếp theo, trợ lý AI đã đối chiếu đủ 31 ảnh trước–sau do `src/data/compare_labels.py` tạo và so khớp số box hiện tại với `runs/label-review/changes.csv`. Trong 5 ảnh có tệp nhãn rỗng, các box đã xóa đều thuộc sản phẩm ngoài ba lớp. Lượt kiểm tra ghi nhận một box Sprite bị xóa nhầm ở `bos__Uzair-Ahmad-CocaCola-048.jpg`, một chai Sprite nằm ngang cần vẽ lại box ở `bos__Uzair-Ahmad-CocaCola-025.jpg` và các chai Diet Coke còn thiếu box ở `bos__91.jpg`. Các số liệu trên phản ánh bản nhãn trước khi xử lý các phát hiện này.

Sau đó trợ lý AI sửa ba ảnh trên bằng cách nhìn ảnh phóng to có lưới toạ độ, không dùng dự đoán của mô hình: `048` khôi phục box Sprite bị xoá nhầm và bỏ thêm một box gán Sprite cho chai 7Up; `025` thêm box quanh phần nhìn thấy của chai Sprite nằm ngang; `91` thêm 16 box Coca-Cola cho chai Diet Coke nhãn bạc. Bản nhãn test cuối có 2.622 box (1.241 Coca-Cola, 597 Fanta, 784 Sprite); so với nhãn gốc là 49 box thêm, 108 box xoá và 22 box đổi lớp trên 31 tệp. Ảnh so sánh trước–sau tạo lại được bằng `python src/data/compare_labels.py`.

Nhãn train và val giữ nguyên như bộ gốc, chưa soát lại, nên vẫn còn chai bị sót box (xem mục 7).

## 3. Model và train

**Bài toán:** object detection 3 lớp (coca, fanta, sprite). Số đếm của mỗi lớp là số box sau ngưỡng confidence.

**Model:** fine-tune **YOLO26n** (Ultralytics 8.4.225) từ weights pretrained COCO. Script: [src/train.py](src/train.py).

| Cấu hình | Giá trị | Lý do |
|---|---|---|
| Model | yolo26n (nano) | Vừa GPU 4 GB với batch 8 ở 640. Suy luận khoảng 5 ms/ảnh, đủ cho app chạy tức thời. |
| imgsz | 640 | Ảnh kệ có nhiều chai nhỏ ở xa. Giảm kích thước ảnh sẽ mất các vật nhỏ. |
| epochs / patience | 50 / 15 | Đường val mAP ổn định từ khoảng epoch 35. |
| batch | 8 | Giới hạn bộ nhớ GPU 4 GB. |
| Augmentation | mặc định Ultralytics (mosaic, HSV, scale 0.5, lật ngang 0.5), **không lật dọc** (`flipud=0`) | Chai trên kệ luôn đứng. Lật ngang vẫn hợp lý. |
| seed | 0, deterministic | Để chạy lại cho cùng kết quả. |

**Nơi train:** laptop có GPU NVIDIA GTX 1650 Ti 4 GB, PyTorch 2.5.1+cu121. Train 50 epoch mất **21,4 phút**. Checkpoint được chọn là `best.pt` theo fitness trên **val** (epoch 39: val mAP50 = 0.991, mAP50-95 = 0.917).

**Chọn ngưỡng trên val** ([src/select_threshold.py](src/select_threshold.py)): quét conf từ 0.10 đến 0.80 và chọn ngưỡng có **MAE đếm nhỏ nhất**, vì app dùng số đếm để quyết định. Ngưỡng được chọn là **conf = 0.55** (val: P = 0.976, R = 0.972, MAE đếm = 0.197, recall cảnh báo = 0.991), lưu ở [models/conf.txt](models/conf.txt).

Log và trọng số:

- [docs/train-log.csv](docs/train-log.csv): log từng epoch
- [docs/train-curves.png](docs/train-curves.png): đường cong loss và mAP
- [docs/train-args.yaml](docs/train-args.yaml): toàn bộ cấu hình train
- [docs/val-threshold.csv](docs/val-threshold.csv): bảng quét ngưỡng
- [models/final.pt](models/final.pt): trọng số đã chọn, 5,4 MB

## 4. Đo trung thực

Đo **một lần** sau khi đã chốt model (`models/final.pt`) và ngưỡng (conf = 0.55, chọn trên val). Test gồm 148 ảnh, 2.622 box. Một box dự đoán được tính là trúng khi cùng lớp với nhãn và IoU ≥ 0.5. Script: [src/evaluate_test.py](src/evaluate_test.py). Log: [docs/test-metrics.txt](docs/test-metrics.txt). Số đếm từng ảnh: [docs/test-per-image.csv](docs/test-per-image.csv).

Kết quả test: mAP50 = 0.736

| Chỉ số | Val | Test |
|---|---:|---:|
| mAP50 | 0.991 | **0.736** |
| mAP50-95 | 0.917 | **0.553** |
| Precision / Recall ở conf 0.55 | 0.976 / 0.972 | **0.842 / 0.620** |
| MAE đếm mỗi (ảnh, nhãn hàng) | 0.197 | **2.613** |
| Cảnh báo sắp hết (≤ 3 chai): precision / recall | 0.986 / 0.991 | **0.717 / 0.950** (219 ca cần cảnh báo) |

| Lớp (test) | Precision | Recall | AP50 | Số box |
|---|---:|---:|---:|---:|
| coca | 0.838 | 0.859 | 0.858 | 1.241 |
| fanta | 0.878 | 0.544 | 0.702 | 597 |
| sprite | 0.812 | **0.298** | 0.648 | 784 |

**Đọc kết quả.** Điểm test thấp hơn val rất nhiều. Đây là khoảng cách giữa hai miền dữ liệu (domain shift): val là cửa hàng HCCB khác nhóm nhưng cùng thị trường Ấn Độ và cùng kiểu chụp, còn test là quốc gia khác. Coca chuyển miền tốt (R = 0.86). Sprite hỏng nặng (R = 0.30). Model chủ yếu **bỏ sót** chai (recall thấp) hơn là báo nhầm, nên đếm thiếu. Cảnh báo sắp hết vẫn bắt được 95% số ca cần cảnh báo, nhưng 28% số cảnh báo là báo nhầm vì đếm thiếu.

**Phân tích lỗi** trên 6 ảnh có tổng FP + FN lớn nhất ([docs/errors/](docs/errors/)). Trong ảnh: xanh = trúng, đỏ = báo nhầm (FP), vàng = bỏ sót (FN).

**Lỗi 1: Sprite đóng lốc màng co, nhãn kiểu khác** (`bos__36`, thật 37 Sprite, đếm được 4, bỏ sót 36 box).
![Sprite đóng lốc bị bỏ sót](docs/errors/bos__36.jpg)
Chai Sprite ở đây có dải nhãn xanh dương và được bọc màng co theo lốc. Sprite trong HCCB (Ấn Độ) có thiết kế nhãn khác và đứng rời từng chai, nên model không nhận ra. Đây là nguyên nhân lớn nhất khiến recall của Sprite thấp. Cách sửa là thêm ảnh Sprite với các thiết kế nhãn và cách đóng gói khác vào train.

**Lỗi 2: ảnh chụp xiên dọc lối đi** (`bos__IMG-20200914-182728`, thật 22 / 22 / 14, đếm được 19 / 8 / 2, bỏ sót 29 box).
![Chụp xiên bị bỏ sót chai xa](docs/errors/bos__IMG-20200914-182728.jpg)
Chai ở xa nhỏ, chồng lên nhau và bị méo phối cảnh. Ảnh HCCB chủ yếu chụp thẳng mặt kệ, nên model chỉ bắt được các chai gần. App cũng **cảnh báo nhầm** Sprite sắp hết (đếm 2, thật 14). Cách sửa là hướng dẫn người dùng chụp thẳng mặt kệ, và thêm ảnh chụp xiên vào train.

**Lỗi 3: tủ lạnh có lon và chai nhãn hàng không có trong nhãn** (`bos__18`, 21 FP, 5 FN).
![Tủ lạnh: nhiều FP là chai/lon thật chưa có nhãn](docs/errors/bos__18.jpg)
Phần lớn box đỏ là **chai Coca-Cola và lon Fanta/Sprite thật** nhưng nhãn test không có, vì bộ bottle on shelves chủ yếu gán chai và còn sót. Ngoài ra có vài chai màu vàng bị nhận nhầm là Fanta. Các chai Coca Zero/Diet nắp đen ở góc trên bên phải bị bỏ sót, vì train có ít mẫu loại này.

**Giới hạn của phép đo:**

- Test chỉ đến từ **một bộ dữ liệu**. Bên trong bộ đó có nhiều ảnh cùng cửa hàng, nhưng không có thông tin nguồn để biết test đa dạng đến đâu.
- Nhãn test vẫn có thể sót box, như ở lỗi 3. Vì vậy **precision đang bị đánh giá thấp**, và một phần FP thực chất là đúng.
- Nhãn test do trợ lý AI soát (mục 2), không phải người gán tay từ đầu.
- Ảnh test đã bị Roboflow kéo giãn về 640×640, khác ảnh chụp thật.
- Sau khi xem kết quả test, không sửa thêm nhãn test và không chọn lại ngưỡng hay checkpoint. Script đo test được chạy lại một lần chỉ để sửa nhãn in của cột AP theo lớp; mọi số khác giữ nguyên.

## 5. App

App: [src/app.py](src/app.py). Có giao diện web Gradio và chế độ dòng lệnh, dùng chung một phần lõi xử lý.

1. Người dùng tải ảnh kệ hoặc tủ lạnh lên, rồi bấm **Kiểm kê**.
2. Model `models/final.pt` chạy với conf từ `models/conf.txt` và trả về các box.
3. **Đếm** số box theo từng nhãn hàng (Coca-Cola, Fanta, Sprite).
4. **Quyết định:** mỗi nhãn hàng có trạng thái *Đủ hàng* (> N chai), *SẮP HẾT* (1..N chai) hoặc *HẾT HÀNG* (0 chai), với N = 3 mặc định. App hiện khung cảnh báo "Cần bổ sung hàng" và liệt kê các nhãn hàng cần bổ sung.
5. Hiện ảnh có vẽ box theo màu nhãn hàng kèm độ tin cậy, cùng bảng số đếm.
6. Mỗi lần kiểm kê được ghi vào `runs/inventory-log.csv` (thời gian, số đếm, cảnh báo) để theo dõi tồn kệ theo thời gian.

Có thanh trượt để chỉnh ngưỡng confidence (mặc định 0.55, chọn trên val) và ngưỡng N. Chế độ CLI `--cli` xử lý nhiều ảnh và lưu ảnh kết quả kèm bảng tóm tắt.

Demo trong `docs/demo/`: ảnh đầu vào ở `docs/demo/input/`, kết quả là các file `*-ket-qua.jpg`.

| Demo | Kết quả app | So với nhãn |
|---|---|---|
| `docs/demo/1-dung-canh-bao-ket-qua.jpg` | Coca 3 (sắp hết), Fanta 4, Sprite 0 (hết hàng) | Đúng hoàn toàn. Chai Pepsi cạnh đó không bị đếm. |
| `docs/demo/2-dung-du-hang-ket-qua.jpg` | 4 / 5 / 5, đủ hàng | Thật là 4 / 6 / 5, quyết định đúng. |
| `docs/demo/3-kho-chup-xien-ket-qua.jpg` | Sprite 2, cảnh báo sắp hết | **Sai:** thật có 14 chai (ảnh chụp xiên). |
| `docs/demo/4-sai-sprite-dong-loc-ket-qua.jpg` | Sprite 4 | **Sai:** thật có 37 chai (Sprite đóng lốc). |

![Demo: app đếm đúng và cảnh báo Coca sắp hết, Sprite hết hàng](docs/demo/1-dung-canh-bao-ket-qua.jpg)

## 6. Thử nghiệm thêm (tuỳ chọn)

**Mục tiêu:** giảm lỗi bỏ sót trên ảnh chụp xiên và chai nhỏ (lỗi 2 ở mục 4) bằng nhiều dữ liệu hơn và augmentation mô phỏng phối cảnh. Thí nghiệm này **không dùng test**.

| | A (model đã chốt) | B (thử nghiệm) |
|---|---|---|
| Dữ liệu train | 680 ảnh HCCB (800 ảnh lấy mẫu) | 1.767 ảnh, tức **toàn bộ** HCCB ([src/data/build_v2.py](src/data/build_v2.py)) |
| Augmentation | mặc định | thêm `degrees=3, shear=3, perspective=0.0005, scale=0.7` (`--aug-oblique`) |
| Còn lại | yolo26n, 640, 50 epoch, batch 8, seed 0 | giống A |

**So sánh công bằng trên cùng một tập val:** `val_hccb`, 314 ảnh, 3.998 box, gồm toàn bộ val của v1 và thêm các nhóm HCCB mà cả A lẫn B đều chưa thấy. Các nhóm thuộc train của A vẫn nằm trong train của B, đã kiểm tra không ảnh nào bị lọt sang val. Mỗi model tự chọn ngưỡng có MAE đếm nhỏ nhất trên chính tập val này ([src/compare_models.py](src/compare_models.py), kết quả ở [docs/compare-val_hccb.csv](docs/compare-val_hccb.csv), log train B ở [docs/exp-B/train-log.csv](docs/exp-B/train-log.csv)).

| Model | mAP50 | mAP50-95 | conf | P | R | MAE đếm | Recall cảnh báo | Recall Sprite |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 0.988 | **0.930** | 0.60 | 0.974 | 0.968 | 0.214 | 0.995 | 0.962 |
| B | **0.989** | 0.887 | 0.65 | **0.982** | **0.972** | **0.162** | **0.998** | **0.968** |

**Kết luận:**

- Trên val cùng miền (Ấn Độ), B đếm tốt hơn một chút (MAE giảm từ 0.214 xuống 0.162) nhưng box kém khít hơn (mAP50-95 giảm từ 0.930 xuống 0.887), có thể do augmentation phối cảnh làm box méo. Hai model gần như ngang nhau.
- `val_hccb` không đo được điều cần cải thiện: lỗi chính trên test nằm ở thiết kế nhãn và bao bì ngoài Ấn Độ, nơi recall Sprite trên test chỉ 0.30, trong khi trên val_hccb cả hai model đều khoảng 0.96.
- Vì vậy **giữ A làm model đã chốt**. B **không được đo trên test**, vì chọn B chỉ dựa vào val_hccb là thiếu căn cứ, còn nhìn test để chọn thì vi phạm cách đo.

**Thử tìm val cùng miền ngoài Ấn Độ (dừng lại, không dùng).** Để có `val_new` đại diện cho thị trường khác Ấn Độ, tôi đã tải qua Roboflow API hai bộ có đúng 3 lớp Coca-Cola, Fanta, Sprite:

- [soda-bottles-fsod-mcbn v1](https://universe.roboflow.com/roboflow20temp/soda-bottles-fsod-mcbn): 686 ảnh, MIT.
- [cola-fanta-sprite v4](https://universe.roboflow.com/cola-ddsw4/cola-fanta-sprite): 750 ảnh export nhưng chỉ có 301 ảnh gốc, CC BY 4.0.

Khi vẽ nhãn lên ảnh để kiểm tra, cả hai bộ đều là **camera gắn trên nóc tủ, nhìn từ trên xuống**: chai nằm chồng lên nhau, ống kính mắt cá. Bộ thứ hai còn sót nhiều box. Kiểu ảnh này khác hẳn trường hợp dùng của app (chụp thẳng mặt kệ). Chọn model trên val như vậy sẽ ưu tiên model giỏi đếm chai nằm chồng, không phải model giỏi đếm chai trên kệ. Vì vậy tôi **không dùng hai bộ này làm val hay train**, và không train thử nghiệm C. Hai bộ khác có ảnh tủ mát (CoolD, cold-drink-detection) chỉ có 33–100 ảnh và có thể trùng nguồn Pakistan với test, nên cũng không dùng.

Công cụ cho bước này vẫn giữ trong repo: `build_v2.py --extra-val … --extra-train …` gộp lớp theo tên (kể cả "cola") và tự loại ảnh gần trùng với test bằng hash 64 bit. Bước tiếp theo đúng là **tự chụp ảnh mặt kệ** ở vài cửa hàng để làm val và test cùng miền (mục 7), rồi so A, B và một model C có thêm dữ liệu trên val đó.

Lưu ý: sau khi train B, `build_v2.py` được sửa lỗi trùng tên file (5 ảnh HCCB bị ghi đè khi build lần đầu), nên chạy lại script sẽ ra nhiều hơn tập B đã dùng khoảng 5 ảnh.

App cũng được bổ sung hướng dẫn chụp (đứng thẳng trước kệ, 1–3 tầng mỗi ảnh) và cảnh báo khi chai trong ảnh quá nhỏ (trung vị chiều cao box < 6% chiều cao ảnh). Mình đã thử tự phát hiện ảnh chụp xiên bằng tỉ lệ chênh lệch chiều cao box nhưng không phân biệt được trên val (ảnh demo chụp xiên có tỉ lệ 1.59, thấp hơn trung vị val là 1.71, vì chai ở xa đã bị bỏ sót), nên bỏ cách này.

## 7. Hạn chế và bước tiếp

**App sẽ hỏng ở đâu ngoài đời:**

- **Thiết kế nhãn và bao bì khác Ấn Độ:** Sprite dải xanh, chai đóng lốc màng co, Coca Zero/Diet nắp đen. Đây là lỗi lớn nhất trên test (Sprite recall 0.30).
- **Ảnh chụp xiên hoặc chụp xa:** chai nhỏ, chồng nhau dẫn đến đếm thiếu và cảnh báo nhầm.
- **Lon và pack:** dữ liệu ít, test gần như không gán nhãn lon.
- **Chỉ đếm những gì nhìn thấy trong một ảnh.** Chai ở hàng sau bị che sẽ không được đếm, nên "sắp hết" nghĩa là sắp hết ở mặt trước kệ. Một kệ dài chụp nhiều ảnh sẽ không được cộng gộp.
- **Nhãn train và val chưa soát lại.** HCCB còn sót box, nên model học rằng một số chai thật là nền.

**Nếu có thêm một tuần:**

1. Tự chụp khoảng 200 ảnh kệ ở cửa hàng tại Việt Nam (có xin phép), gồm chai, lon, lốc và nhiều góc chụp, và dùng làm **test mới**.
2. Soát lại nhãn val, thêm ảnh Sprite và Coca Zero với nhãn kiểu khác vào train, rồi so trên cùng val (mục 6).
3. Thử yolo26s và imgsz 960 cho chai nhỏ, đổi lại tốc độ.
4. Ghép nhiều ảnh của một kệ (hoặc dùng video kèm tracking) để đếm cả kệ mà không đếm trùng.
5. Đưa app lên Hugging Face Spaces để dùng được trên điện thoại.

## 8. Cách chạy lại

Chạy từ gốc repo với Python 3.10 trở lên. Trên Windows, tạo môi trường theo [README](README.md#môi-trường-python-trên-windows) và dùng `& $LabPython` thay cho `python`.

**Cài đặt.** Cài PyTorch bản phù hợp GPU/CPU từ <https://pytorch.org> trước (lab dùng torch 2.5.1+cu121), rồi:

```sh
python -m pip install -r requirements.txt
```

**Dữ liệu.** `dataset/images/`, `dataset/labels/` (đã gồm nhãn test đã sửa), `dataset/data.yaml` và `dataset/splits.csv` có sẵn trong repo, nên **không cần tải lại** để train, đo hay chạy app. Chỉ khi muốn tạo lại từ đầu mới cần các bước sau: tải hai bộ Roboflow (link ở mục 2) dạng YOLOv8, giải nén vào `dataset/downloads/HCCB MT SKU Only.v1i.yolov8/` và `dataset/downloads/bottle on shelves.v4i.yolov8/`, rồi chạy:

```sh
python src/data/import_roboflow.py
python src/data/split_by_source.py --force   # cảnh báo: ghi đè nhãn test đã sửa bằng nhãn gốc
```

**Train** (khoảng 21 phút trên GTX 1650 Ti; máy chỉ có CPU thì dùng `--device cpu --epochs 10 --imgsz 320`):

```sh
python src/train.py                # -> models/final.pt, docs/train-log.csv
python src/select_threshold.py     # chọn ngưỡng trên val -> models/conf.txt
```

**Đo test** (chạy sau khi chốt model và ngưỡng):

```sh
python src/evaluate_test.py        # -> docs/test-metrics.txt, docs/test-per-image.csv, docs/errors/
```

**Chạy app:**

```sh
python src/app.py                                       # web: http://127.0.0.1:7860
python src/app.py --cli docs/demo/input/*.jpg --out runs/app   # dòng lệnh
```

Trọng số đã chọn: `models/final.pt`. Ngưỡng: `models/conf.txt` (0.55). Ngưỡng cảnh báo sắp hết là `LOW_STOCK = 3` trong [src/common.py](src/common.py).
