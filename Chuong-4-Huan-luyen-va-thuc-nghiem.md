# CHƯƠNG 4: HUẤN LUYỆN VÀ THỰC NGHIỆM

Chương này trình bày quá trình huấn luyện ba mô hình đã giới thiệu ở Chương 2 trên dữ liệu đã chuẩn bị ở Chương 3, cùng toàn bộ kết quả thực nghiệm. Phần đầu mô tả môi trường, quy trình huấn luyện hai giai đoạn, bảng cấu hình chi tiết và cách đánh giá. Phần giữa trình bày diễn biến huấn luyện, việc chọn ngưỡng và kết quả trên tập test của từng giai đoạn, từng nguồn dữ liệu, từng sự kiện. Phần cuối so sánh với baseline NDWI, phân tích nguyên nhân khác biệt giữa các mô hình, nêu các hạn chế của thực nghiệm và đưa ra lựa chọn mô hình cho ứng dụng.

---

## 4.1. Môi trường thực nghiệm

Toàn bộ thực nghiệm chạy trên **Google Colab**. Mô hình ResNet34-UNet nhẹ nên được huấn luyện trên GPU T4. Hai mô hình Transformer cần nhiều bộ nhớ và tính toán hơn nên được huấn luyện trên GPU L4.

*Bảng 4.1. Cấu hình phần cứng.*

| Thành phần | Notebook 02 (ResNet34-UNet) | Notebook 04, 05 (SegFormer-B2, Swin-L) |
|---|---|---|
| GPU | NVIDIA Tesla T4 | NVIDIA L4 |
| Bộ nhớ GPU | 14,6 GiB | 22,0 GiB |
| Số nhân CPU | 2 | 12 |
| RAM | Colab tiêu chuẩn | 53 GB |
| Kiểu số mixed precision | float16 (kèm GradScaler) | bfloat16 |
| Ổ SSD cục bộ | ~230 GiB trống | ~235 GiB trống |

*Bảng 4.2. Phần mềm và thư viện chính.*

| Thư viện | Vai trò |
|---|---|
| PyTorch | Nền tảng học sâu: tensor, autograd, AMP, DataLoader |
| segmentation-models-pytorch | Kiến trúc U-Net với encoder ResNet34 |
| transformers (Hugging Face) | Encoder SegFormer MiT-B2 (`nvidia/mit-b2`) |
| timm | Backbone Swin-L (`swin_large_patch4_window12_384.ms_in22k`) |
| rasterio, numpy, pandas | Đọc tile GeoTIFF, xử lý mảng, quản lý manifest |
| matplotlib, tqdm | Trực quan hóa, thanh tiến trình |

Mọi checkpoint, file kết quả và ngưỡng được lưu trên Google Drive, trong thư mục `GeoAI-Flood/models/water_segmentation/<mô hình>/`, để có thể tiếp tục huấn luyện khi phiên Colab bị ngắt. Trong thực tế điều này đã xảy ra: giai đoạn 1 của SegFormer được tiếp tục từ epoch 1, của Swin-L từ epoch 2.

## 4.2. Quy trình huấn luyện hai giai đoạn

Cả ba mô hình được huấn luyện theo cùng một quy trình hai giai đoạn:

```mermaid
flowchart LR
    IMN["Trọng số pretrain<br/>ImageNet"] --> ADP["Chuyển lớp đầu<br/>3 kênh → 4 kênh<br/>(B, G, R, NIR)"]
    ADP --> S1["Giai đoạn 1<br/>Huấn luyện trên FloodPlanet<br/>2415 tile train"]
    S1 --> B1["Checkpoint tốt nhất<br/>trên val FloodPlanet"]
    B1 --> T1["Chọn ngưỡng trên val<br/>→ test FloodPlanet"]
    B1 --> S2["Giai đoạn 2<br/>Tinh chỉnh đa nguồn<br/>FloodPlanet + RiverScope + UrbanFlood<br/>4866 mẫu/epoch, cân bằng 1/3 mỗi nguồn"]
    S2 --> B2["Checkpoint tốt nhất<br/>trên val 3 nguồn"]
    B2 --> T2["Chọn ngưỡng trên val<br/>→ test từng nguồn"]
    T2 --> CMP["So sánh 3 mô hình<br/>+ baseline NDWI"]
```

*Hình 4.1. Quy trình huấn luyện hai giai đoạn.*

**Giai đoạn 1 — FloodPlanet.** Mô hình khởi đầu từ trọng số ImageNet và chỉ học trên FloodPlanet, bộ dữ liệu sát với bài toán ngập lụt nhất. Giai đoạn này giúp mô hình nắm được đặc trưng cốt lõi của nước lũ trên ảnh PlanetScope trước khi gặp các dữ liệu đa dạng hơn.

**Giai đoạn 2 — đa nguồn.** Mô hình khởi đầu từ checkpoint tốt nhất của giai đoạn 1, rồi được tinh chỉnh trên cả ba nguồn với learning rate thấp hơn (khoảng một nửa đến một phần ba). Mỗi epoch gồm 4866 mẫu, lấy cân bằng để mỗi nguồn chiếm khoảng 1/3. Giai đoạn này mở rộng khả năng của mô hình sang sông nhỏ (RiverScope) và ngập đô thị (UrbanFlood).

Tách hai giai đoạn có thêm một lợi ích cho việc phân tích: kết quả giai đoạn 1 trên FloodPlanet cho biết năng lực "thuần" của từng kiến trúc trên một nguồn dữ liệu, còn giai đoạn 2 cho biết khả năng học đồng thời nhiều miền dữ liệu.

## 4.3. Cấu hình huấn luyện

*Bảng 4.3. Siêu tham số huấn luyện của ba mô hình.*

| Siêu tham số | ResNet34-UNet | SegFormer-B2 | UPerNet Swin-L |
|---|---|---|---|
| Số tham số | 24,44M | 27,35M | 233,85M |
| Pretrain | ImageNet-1k | ImageNet-1k (`mit-b2`) | ImageNet-22k |
| Kích thước tile | 512 × 512 | 512 × 512 | 512 × 512 |
| Batch thực / tích lũy / hiệu dụng | 8 / 1 / 8 | 8 / 1 / 8 | 4 / 2 / 8 |
| Hàm mất mát | 0,5·BCE + 0,5·Dice (có mặt nạ) | như bên trái | như bên trái + 0,2·aux |
| Tối ưu | AdamW | AdamW | AdamW |
| Weight decay | 1e-4 | 0,01 | 0,01 |
| LR giai đoạn 1 | 3e-4 | 6e-5 (encoder 6e-6) | 1e-4 (backbone 1e-5) |
| LR giai đoạn 2 | 1e-4 | 3e-5 (encoder 3e-6) | 5e-5 (backbone 5e-6) |
| Lịch LR | ReduceLROnPlateau (×0,5, patience 3) | Warmup 1 epoch + cosine | Warmup 1 epoch + cosine |
| Đóng băng encoder epoch đầu | Không | Có | Có |
| Drop path / dropout | — | 0,2 / 0,1 | 0,3 / — |
| Gradient clipping | Không | max_norm = 1,0 | max_norm = 1,0 |
| Gradient checkpointing | Không | Không | Có |
| Mixed precision | float16 | bfloat16 | bfloat16 |
| Epoch tối đa (gđ 1 / gđ 2) | 40 / 25 | 20 / 15 | 30 / 15 |
| Early stopping patience | 8 | 6 | 6 |
| Độ đo chọn checkpoint | val event IoU | val global IoU | val source-mean IoU |
| Tăng cường dữ liệu | lật ngang/dọc, xoay 90°, độ sáng (Chương 3) | như bên trái | như bên trái |
| Seed | 42 | 42 | 42 |

Một số lựa chọn cần giải thích thêm:

- **Learning rate khác nhau giữa các mô hình** là có chủ ý. CNN với BatchNorm chịu được learning rate tương đối lớn (3e-4). Transformer nhạy hơn nhiều, nên dùng learning rate nhỏ hơn một bậc, kèm warmup và learning rate encoder thấp hơn decoder 10 lần (Chương 2, mục 2.10.6). Đây là các giá trị thường dùng khi tinh chỉnh từng loại kiến trúc.
- **Weight decay** của hai mô hình Transformer (0,01) lớn hơn của ResNet (1e-4), theo thông lệ huấn luyện Transformer với AdamW.
- **Swin-L dùng batch thực bằng 4** vì giới hạn bộ nhớ, ngay cả trên L4 22 GB và đã bật gradient checkpointing. Gradient accumulation 2 bước đưa batch hiệu dụng về 8, bằng hai mô hình còn lại.
- **Độ đo chọn checkpoint không thống nhất** giữa ba notebook. Các notebook được phát triển lần lượt, và tiêu chí được điều chỉnh qua từng lần: event IoU trên val bị nhận thấy là dao động mạnh khi val có ít sự kiện, nên notebook sau chuyển sang global IoU hoặc source-mean IoU. Ảnh hưởng của điểm này được thảo luận ở mục 4.10.

## 4.4. Phương pháp đánh giá

### 4.4.1. Đánh giá trên vùng lõi của tile

Tile của tập validation và test được cắt chồng lấn với stride 256 (Chương 3, mục 3.7). Nếu tính độ đo trên toàn bộ tile, mỗi pixel ở giữa ảnh sẽ bị đếm tới bốn lần. Lớp `PreparedTiles` vì vậy dùng chế độ **đánh giá vùng lõi (`eval_core`)**: với mỗi tile, chỉ tính độ đo trên **vùng lõi 256×256 ở giữa**, tức bỏ lề 128 pixel mỗi phía. Riêng các tile nằm ở mép scene thì giữ cả phần lề phía mép đó.

Nhờ cách này, **mỗi pixel của scene được tính đúng một lần**, mà mô hình vẫn có đủ ngữ cảnh 512×512 xung quanh pixel đó khi dự đoán. Đây cũng là cách suy luận sẽ dùng trong ứng dụng: cắt tile chồng lấn và chỉ giữ phần lõi của mỗi dự đoán, để tránh dự đoán kém ở mép tile do thiếu ngữ cảnh.

```mermaid
flowchart LR
    T["Tile 512×512<br/>(dự đoán toàn tile)"] --> C{"Tile nằm ở<br/>mép scene?"}
    C -->|"không"| CORE["Chỉ tính vùng lõi<br/>256×256 ở giữa"]
    C -->|"có"| EDGE["Vùng lõi + phần lề<br/>phía mép scene"]
    CORE --> M["Đếm TP, FP, FN<br/>trên pixel hợp lệ"]
    EDGE --> M
    M --> R["Mỗi pixel scene<br/>được tính đúng 1 lần"]
```

*Hình 4.2. Đánh giá trên vùng lõi để tránh đếm trùng pixel ở vùng chồng lấn.*

### 4.4.2. Quy trình đánh giá

1. **Chọn checkpoint** theo độ đo trên tập validation, sau mỗi epoch.
2. **Chọn ngưỡng** $\tau$ trên tập validation: quét từ 0,30 đến 0,90, bước 0,05, chọn ngưỡng có global IoU cao nhất. Ngưỡng được lưu vào `threshold.json`.
3. **Đánh giá trên tập test** với hai ngưỡng: ngưỡng đã chọn trên val, và ngưỡng mặc định 0,5 để tham chiếu.
4. **Báo cáo theo từng nguồn** (FloodPlanet, RiverScope, UrbanFlood): global IoU, F1, precision, recall và event-mean IoU. Kết quả theo từng sự kiện được lưu vào `source_heldout_per_event.csv`.
5. **Tổng hợp**: IoU và F1 trung bình đều giữa ba nguồn, dùng làm tiêu chí so sánh chính giữa các mô hình.

Tập test **không được dùng ở bất kỳ bước lựa chọn nào**: không chọn checkpoint, không chọn ngưỡng, không chọn siêu tham số. Do đó kết quả trên test là ước lượng khách quan về khả năng của mô hình trên các sự kiện chưa từng thấy.

## 4.5. Diễn biến quá trình huấn luyện

### 4.5.1. Giai đoạn 1 — FloodPlanet

*Bảng 4.4. Tóm tắt giai đoạn 1.*

| Mô hình | Số epoch đã chạy | Epoch tốt nhất | Độ đo val tốt nhất | Lý do dừng |
|---|---|---|---|---|
| ResNet34-UNet | 18 / 40 | 10 | event IoU = 0,6958 | Early stopping |
| SegFormer-B2 | 15 / 20 | 9 | global IoU = 0,6999 | Early stopping |
| UPerNet Swin-L | 19 / 30 | 13 | global IoU = 0,7071 | Early stopping |

Cả ba mô hình đều dừng sớm, khá xa số epoch tối đa. Trên tập val FloodPlanet, ba mô hình đạt mức IoU tương đương nhau, khoảng 0,70–0,71.

**ResNet34-UNet.** Train loss giảm đều từ 0,382 xuống 0,183. Val event IoU dao động trong khoảng 0,60–0,70. Có hai lần cải thiện rõ rệt: epoch 5 (0,677) và epoch 10 (0,696). Epoch 10 xảy ra ngay sau khi learning rate được ReduceLROnPlateau giảm từ 3e-4 xuống 1,5e-4. Sau đó mô hình không cải thiện thêm trong 8 epoch và dừng ở epoch 18.

**SegFormer-B2.** Val global IoU tăng từ 0,656 lên 0,700 ở epoch 9, rồi đi ngang quanh 0,68–0,69. Val loss không giảm tương ứng, dao động trong khoảng 0,41–0,45.

**Swin-L.** Đây là mô hình có train loss giảm nhanh nhất (0,242 → 0,111), nhưng val loss lại dao động và có xu hướng **tăng** (từ 0,43 ở epoch 5 lên khoảng 0,57–0,60 ở các epoch cuối). Val IoU vẫn giữ quanh 0,69–0,71. Train loss giảm mạnh trong khi val loss tăng là dấu hiệu sớm của quá khớp. Thêm một quan sát: boundary F1 trên val, chỉ notebook 05 theo dõi, tăng đều từ 0,536 lên 0,586, nghĩa là chất lượng đường biên tiếp tục cải thiện ngay cả khi IoU đã bão hòa.

### 4.5.2. Giai đoạn 2 — đa nguồn

*Bảng 4.5. Tóm tắt giai đoạn 2.*

| Mô hình | Số epoch đã chạy | Epoch tốt nhất | Độ đo val tốt nhất | Lý do dừng |
|---|---|---|---|---|
| ResNet34-UNet | 24 / 25 | 16 | event IoU = 0,8020 | Early stopping |
| SegFormer-B2 | 15 / 15 | 12 | global IoU = 0,7388 | Hết lịch huấn luyện |
| UPerNet Swin-L | 8 / 15 | **2** | source IoU = 0,7585 | Early stopping |

Ba mô hình có ba kiểu diễn biến rất khác nhau ở giai đoạn này.

**ResNet34-UNet — học ổn định và kéo dài.** Train loss giảm từ 0,222 xuống 0,120. Val event IoU dao động khá mạnh, từ 0,72 đến 0,80, nhưng xu hướng chung là đi lên, và mô hình đạt tốt nhất ở epoch 16. Learning rate được giảm ba lần (từ epoch 11, 20 và 24). Hai lần giảm đầu đều kéo theo một giai đoạn cải thiện: epoch 15–16 đạt tốt nhất, epoch 21 đạt 0,799.

```mermaid
xychart-beta
    title "ResNet34-UNet — giai đoạn 2: val event IoU theo epoch"
    x-axis "epoch" [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
    y-axis "val event IoU" 0.70 --> 0.81
    line [0.7630, 0.7144, 0.7462, 0.7685, 0.7815, 0.7358, 0.7865, 0.7552, 0.7206, 0.7693, 0.7741, 0.7639, 0.7634, 0.7717, 0.7893, 0.8020, 0.7914, 0.7871, 0.7602, 0.7660, 0.7994, 0.7832, 0.7792, 0.7951]
```

*Hình 4.3. Val event IoU của ResNet34-UNet ở giai đoạn 2. Learning rate giảm một nửa ở các epoch 11, 20 và 24.*

**SegFormer-B2 — học chậm, có thể chưa hội tụ.** Val global IoU tăng đều và khá mượt, từ 0,692 lên 0,739 ở epoch 12. Đường này mượt hơn của ResNet vì global IoU ít nhạy với từng sự kiện riêng lẻ hơn event IoU. Điểm đáng chú ý là mô hình **vẫn đang cải thiện** khi lịch cosine đưa learning rate về gần 0: ở epoch 12, learning rate decoder chỉ còn 3,5e-6, encoder 3,5e-7. Quá trình dừng vì hết lịch huấn luyện 15 epoch chứ không phải vì early stopping. Điều này gợi ý SegFormer có thể đạt kết quả tốt hơn nếu được huấn luyện lâu hơn.

```mermaid
xychart-beta
    title "SegFormer-B2 — giai đoạn 2: val global IoU theo epoch"
    x-axis "epoch" [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    y-axis "val global IoU" 0.68 --> 0.75
    line [0.6916, 0.7076, 0.7141, 0.7135, 0.7242, 0.7263, 0.7247, 0.7288, 0.7272, 0.7328, 0.7322, 0.7388, 0.7344, 0.7351, 0.7314]
```

*Hình 4.4. Val global IoU của SegFormer-B2 ở giai đoạn 2.*

**Swin-L — quá khớp rõ rệt.** Mô hình đạt tốt nhất ngay ở **epoch 2** (source IoU 0,7585), sau đó không cải thiện trong 6 epoch và dừng ở epoch 8. Hình 4.5 cho thấy rõ hiện tượng: train loss tiếp tục giảm mạnh từ 0,202 xuống 0,090, trong khi val loss tăng từ 0,434 lên 0,488. Mô hình đang ghi nhớ dữ liệu huấn luyện thay vì học quy luật tổng quát. Với 234 triệu tham số và chỉ 4866 tile huấn luyện, đây là kết quả có thể dự đoán trước (Chương 2, mục 2.6.3).

```mermaid
xychart-beta
    title "UPerNet Swin-L — giai đoạn 2: train loss và val loss"
    x-axis "epoch" [1, 2, 3, 4, 5, 6, 7, 8]
    y-axis "loss" 0 --> 0.55
    line [0.2017, 0.1250, 0.1161, 0.1059, 0.1025, 0.0989, 0.0930, 0.0899]
    line [0.4338, 0.4359, 0.4376, 0.4657, 0.4569, 0.4946, 0.4687, 0.4882]
```

*Hình 4.5. Train loss (đường dưới) giảm liên tục trong khi val loss (đường trên) tăng: dấu hiệu quá khớp của Swin-L. Train loss của Swin-L có cộng thêm 0,2 × loss của đầu phụ, nên không so sánh trực tiếp giá trị tuyệt đối với hai mô hình còn lại.*

> **[Hình 4.6 — chèn ảnh]** Biểu đồ quá trình huấn luyện đầy đủ (train loss, val loss, val IoU, learning rate) của từng mô hình, xuất từ hàm `plot_training_history` trong mỗi notebook.

## 4.6. Chọn ngưỡng quyết định

*Bảng 4.6. Global IoU trên tập validation (gộp 3 nguồn) theo ngưỡng, giai đoạn 2.*

| Ngưỡng | ResNet34-UNet | SegFormer-B2 | UPerNet Swin-L |
|---|---|---|---|
| 0,30 | 0,7285 | 0,7346 | **0,7285** |
| 0,35 | 0,7293 | 0,7366 | 0,7280 |
| 0,40 | **0,7295** | 0,7378 | 0,7272 |
| 0,45 | 0,7292 | 0,7386 | 0,7260 |
| 0,50 | 0,7286 | **0,7388** | 0,7246 |
| 0,55 | 0,7276 | 0,7385 | 0,7229 |
| 0,60 | 0,7261 | 0,7375 | 0,7208 |
| 0,70 | 0,7204 | 0,7330 | 0,7155 |
| 0,80 | 0,7069 | 0,7232 | 0,7069 |
| 0,90 | 0,6748 | 0,6997 | 0,6899 |
| **Ngưỡng chọn** | **0,40** | **0,50** | **0,30** |

```mermaid
xychart-beta
    title "Val global IoU theo ngưỡng (giai đoạn 2)"
    x-axis "ngưỡng τ" ["0.30", "0.35", "0.40", "0.45", "0.50", "0.55", "0.60", "0.65", "0.70", "0.75", "0.80", "0.85", "0.90"]
    y-axis "global IoU" 0.67 --> 0.745
    line [0.7285, 0.7293, 0.7295, 0.7292, 0.7286, 0.7276, 0.7261, 0.7239, 0.7204, 0.7146, 0.7069, 0.6950, 0.6748]
    line [0.7346, 0.7366, 0.7378, 0.7386, 0.7388, 0.7385, 0.7375, 0.7358, 0.7330, 0.7291, 0.7232, 0.7142, 0.6997]
    line [0.7285, 0.7280, 0.7272, 0.7260, 0.7246, 0.7229, 0.7208, 0.7184, 0.7155, 0.7118, 0.7069, 0.7002, 0.6899]
```

*Hình 4.7. Val global IoU theo ngưỡng. Thứ tự đường từ trên xuống ở ngưỡng 0,5: SegFormer-B2, ResNet34-UNet, Swin-L.*

Một số nhận xét:

- **IoU khá phẳng quanh ngưỡng tối ưu.** Trong khoảng 0,30–0,60, IoU của ResNet chỉ thay đổi khoảng 0,003. Nghĩa là mô hình khá tự tin: phần lớn pixel có xác suất gần 0 hoặc gần 1, và việc chọn ngưỡng không ảnh hưởng nhiều tới kết quả.
- **Ngưỡng thấp đổi precision lấy recall.** Với ResNet, hạ ngưỡng từ 0,9 xuống 0,3 làm recall tăng từ 0,725 lên 0,858 và precision giảm từ 0,907 xuống 0,828.
- **Trên val, SegFormer có IoU gộp cao nhất** (0,7388, so với 0,7295 của ResNet). Tuy nhiên, như mục 4.7.2 sẽ cho thấy, thứ tự này **đảo ngược trên tập test**. Mục 4.10 phân tích nguyên nhân.
- **Ngưỡng chọn trên val của Swin-L (0,30) lại cho kết quả test kém hơn ngưỡng 0,5** (mục 4.7.2). Đây là dấu hiệu xác suất đầu ra của Swin-L chưa ổn định giữa val và test, phù hợp với hiện tượng quá khớp ở mục 4.5.2.

## 4.7. Kết quả trên tập test

### 4.7.1. Giai đoạn 1 — FloodPlanet

*Bảng 4.7. Kết quả test FloodPlanet sau giai đoạn 1 (ngưỡng chọn trên val).*

| Mô hình | Ngưỡng | Global IoU | F1 | Precision | Recall | Event-mean IoU |
|---|---|---|---|---|---|---|
| ResNet34-UNet | 0,30 | **0,6608** | **0,7957** | 0,7391 | **0,8618** | **0,6651** |
| SegFormer-B2 | 0,55 | 0,6420 | 0,7819 | **0,8166** | 0,7502 | 0,6449 |
| UPerNet Swin-L | 0,30 | 0,6408 | 0,7811 | 0,7473 | 0,8181 | 0,6563 |

*Bảng 4.8. IoU theo từng sự kiện của tập test FloodPlanet sau giai đoạn 1.*

| Sự kiện | ResNet34-UNet | SegFormer-B2 | UPerNet Swin-L |
|---|---|---|---|
| Bangladesh | 0,6310 | 0,6232 | **0,6443** |
| Colombia | 0,7342 | 0,7177 | **0,7811** |
| Somalia | **0,6301** | 0,5937 | 0,5436 |

Ở giai đoạn 1, ResNet34-UNet dẫn đầu về global IoU, cao hơn hai mô hình Transformer khoảng 2 điểm. Kết quả theo sự kiện cho thấy một bức tranh thú vị hơn. **Swin-L thực ra tốt nhất ở hai trên ba sự kiện** (Bangladesh, Colombia), và vượt hẳn ở Colombia (0,781 so với 0,734). Nhưng nó **kém hẳn ở Somalia** (0,544 so với 0,630). Global IoU của Swin-L (0,641) thấp hơn event-mean IoU của chính nó (0,656), trong khi với ResNet hai con số gần bằng nhau. Điều này cho thấy Somalia nhiều khả năng là sự kiện có nhiều pixel nước, nên kết quả kém ở đó kéo global IoU của Swin-L xuống. Mô hình lớn có thể rất tốt trên những cảnh giống dữ liệu huấn luyện, nhưng kém ổn định hơn trên cảnh khác biệt. ResNet thì đều tay hơn: không thắng tuyệt đối ở sự kiện nào ngoài Somalia, nhưng cũng không có sự kiện nào kém hẳn.

### 4.7.2. Giai đoạn 2 — đa nguồn

*Bảng 4.9. Kết quả test theo từng nguồn sau giai đoạn 2 (ngưỡng chọn trên val).*

| Nguồn | Mô hình | Ngưỡng | Global IoU | F1 | Precision | Recall | Event IoU | Số sự kiện |
|---|---|---|---|---|---|---|---|---|
| FloodPlanet | ResNet34-UNet | 0,40 | **0,6618** | **0,7965** | **0,8234** | 0,7713 | **0,6648** | 3 |
| | SegFormer-B2 | 0,50 | 0,6474 | 0,7859 | 0,7852 | 0,7867 | 0,6499 | 3 |
| | UPerNet Swin-L | 0,30 | 0,6163 | 0,7626 | 0,7117 | **0,8214** | 0,6373 | 3 |
| RiverScope | ResNet34-UNet | 0,40 | **0,8999** | **0,9473** | 0,9456 | 0,9491 | **0,8065** | 48 |
| | SegFormer-B2 | 0,50 | 0,8962 | 0,9453 | **0,9481** | 0,9424 | 0,7693 | 48 |
| | UPerNet Swin-L | 0,30 | 0,8966 | 0,9455 | 0,9354 | **0,9558** | 0,8039 | 48 |
| UrbanFlood | ResNet34-UNet | 0,40 | **0,7178** | **0,8357** | **0,7876** | 0,8902 | 0,4904 | 2 |
| | SegFormer-B2 | 0,50 | 0,7064 | 0,8279 | 0,7882 | 0,8718 | 0,4583 | 2 |
| | UPerNet Swin-L | 0,30 | 0,6946 | 0,8198 | 0,7516 | **0,9016** | **0,4958** | 2 |

*Ghi chú: ở UrbanFlood, precision của SegFormer (0,7882) cao hơn ResNet (0,7876) một chút; giá trị in đậm là IoU/F1 chính.*

*Bảng 4.10. Kết quả test với ngưỡng cố định 0,5 (để tham chiếu).*

| Nguồn | ResNet34-UNet | SegFormer-B2 | UPerNet Swin-L |
|---|---|---|---|
| FloodPlanet | **0,6567** | 0,6474 | 0,6280 |
| RiverScope | **0,8991** | 0,8962 | 0,8978 |
| UrbanFlood | **0,7223** | 0,7064 | 0,7109 |

*Bảng 4.11. Tổng hợp: trung bình đều giữa ba nguồn.*

| Mô hình | Ngưỡng | IoU TB 3 nguồn | F1 TB 3 nguồn | Event IoU TB 3 nguồn |
|---|---|---|---|---|
| **ResNet34-UNet** | chọn trên val (0,40) | **0,7599** | **0,8599** | **0,6539** |
| ResNet34-UNet | 0,50 | 0,7594 | 0,8595 | 0,6485 |
| SegFormer-B2 | chọn trên val (0,50) | 0,7500 | 0,8530 | 0,6258 |
| UPerNet Swin-L | 0,50 | 0,7456 | 0,8496 | 0,6477 |
| UPerNet Swin-L | chọn trên val (0,30) | 0,7359 | 0,8426 | 0,6457 |

```mermaid
xychart-beta
    title "Global IoU trên test theo nguồn (ngưỡng chọn trên val)"
    x-axis ["FP · ResNet", "FP · SegF", "FP · Swin", "RS · ResNet", "RS · SegF", "RS · Swin", "UF · ResNet", "UF · SegF", "UF · Swin"]
    y-axis "global IoU" 0.55 --> 0.95
    bar [0.6618, 0.6474, 0.6163, 0.8999, 0.8962, 0.8966, 0.7178, 0.7064, 0.6946]
```

*Hình 4.8. Global IoU trên tập test theo nguồn (FP: FloodPlanet, RS: RiverScope, UF: UrbanFlood).*

Các điểm chính từ kết quả giai đoạn 2:

**ResNet34-UNet tốt nhất trên cả ba nguồn**, ở cả ngưỡng chọn trên val lẫn ngưỡng 0,5. IoU trung bình ba nguồn là 0,7599, cao hơn SegFormer 1,0 điểm và Swin-L 1,4–2,4 điểm.

**Khoảng cách lớn nhất nằm ở FloodPlanet**, nguồn đại diện trực tiếp cho lũ lụt: ResNet hơn SegFormer 1,4 điểm và hơn Swin-L 4,6 điểm IoU. ResNet cũng có **precision cao nhất** trên FloodPlanet (0,823). Mô hình báo nhầm ít nhất, điều quan trọng cho phân tích tác động: mỗi pixel nước dự đoán thừa có thể khiến một công trình bị tính nhầm là "bị ngập".

**Trên RiverScope, ba mô hình gần như ngang nhau về global IoU** (0,896–0,900). Tuy nhiên event IoU cho thấy khác biệt rõ: ResNet đạt 0,807, Swin-L 0,804, còn SegFormer chỉ 0,769. Với 48 đoạn sông trong tập test, đây là so sánh **có độ tin cậy cao nhất** trong toàn bộ thực nghiệm. Khoảng cách 3,7 điểm cho thấy SegFormer kém đều hơn trên các đoạn sông nhỏ. Điều này phù hợp với việc SegFormer dự đoán ở độ phân giải 1/4 rồi nội suy lên, nên dễ làm mất các dòng nước hẹp chỉ vài pixel (Chương 2, mục 2.5.3).

**UrbanFlood là nguồn khó nhất.** Global IoU khoảng 0,69–0,72, nhưng event IoU chỉ khoảng 0,46–0,50. Khoảng cách lớn giữa hai con số cho thấy một trong hai sự kiện test có IoU rất thấp, kéo trung bình xuống. Trên chỉ số event IoU này, Swin-L nhỉnh hơn ResNet một chút (0,496 so với 0,490). Với chỉ hai sự kiện, khác biệt đó không đủ để kết luận.

> **[Bảng 4.12 — bổ sung]** IoU theo từng sự kiện của UrbanFlood và FloodPlanet sau giai đoạn 2, lấy từ file `source_heldout_per_event.csv` của mỗi mô hình, để chỉ rõ sự kiện UrbanFlood khó là sự kiện nào.

**Giai đoạn 2 không cải thiện kết quả trên FloodPlanet.** Global IoU FloodPlanet của ResNet gần như không đổi (0,6608 → 0,6618), của SegFormer tăng nhẹ (0,6420 → 0,6474), còn của Swin-L giảm (0,6408 → 0,6163 với ngưỡng chọn, 0,6280 với ngưỡng 0,5). Lợi ích của giai đoạn 2 nằm ở chỗ một mô hình duy nhất làm tốt được cả ba loại cảnh (lũ, sông, đô thị) mà không làm giảm chất lượng trên FloodPlanet, trừ trường hợp Swin-L.

**Mô hình có xu hướng recall cao hơn precision** trên FloodPlanet (với Swin-L) và UrbanFlood (cả ba mô hình). Nghĩa là mô hình có xu hướng dự đoán thừa nước hơn là bỏ sót. Ở UrbanFlood, recall khoảng 0,87–0,90 trong khi precision chỉ khoảng 0,75–0,79. Nguyên nhân có thể là bóng nhà và mặt đường tối bị nhầm thành nước. Đây là điểm cần lưu ý khi dùng kết quả cho phân tích tác động đô thị.

## 4.8. So sánh với baseline NDWI

Để đánh giá giá trị thực sự của học sâu, kết quả được so sánh với phương pháp chỉ số phổ NDWI (Chương 2, mục 2.13), với hai cách chọn ngưỡng: ngưỡng cố định 0 và ngưỡng Otsu tính riêng cho từng tile. Baseline được tính trên **đúng các tile test**, với **cùng mặt nạ hợp lệ, cùng vùng lõi** và **cùng hàm `counts_to_metrics`** như ba mô hình học sâu, nên phép so sánh là công bằng. Mã nguồn của bước này là một cell được thêm vào cuối Notebook 02.

*Bảng 4.13. So sánh với baseline NDWI trên tập test (global IoU).*

| Phương pháp | FloodPlanet | RiverScope | UrbanFlood | TB 3 nguồn |
|---|---|---|---|---|
| NDWI > 0 | *[điền]* | *[điền]* | *[điền]* | *[điền]* |
| NDWI + Otsu | *[điền]* | *[điền]* | *[điền]* | *[điền]* |
| ResNet34-UNet | 0,6618 | 0,8999 | 0,7178 | 0,7599 |
| SegFormer-B2 | 0,6474 | 0,8962 | 0,7064 | 0,7500 |
| UPerNet Swin-L | 0,6163 | 0,8966 | 0,6946 | 0,7359 |

> *Ghi chú khi hoàn thiện:* sau khi chạy cell baseline, điền các ô *[điền]* và viết phần nhận xét. Nên tập trung vào ba điểm: (1) khoảng cách IoU giữa NDWI và mô hình tốt nhất trên từng nguồn; (2) nguồn nào NDWI kém nhất (dự kiến là UrbanFlood, do bóng nhà và mặt đường tối, cùng FloodPlanet do nước đục) và nguồn nào NDWI tương đối khá (dự kiến là RiverScope, do nước sông thường trong); (3) precision và recall của NDWI, để thấy NDWI sai chủ yếu theo kiểu báo nhầm hay bỏ sót. Đây là các giả thuyết cần kiểm chứng bằng số liệu thật, không phải kết luận.

## 4.9. Chi phí tính toán

*Bảng 4.14. So sánh chi phí của ba mô hình.*

| Tiêu chí | ResNet34-UNet | SegFormer-B2 | UPerNet Swin-L |
|---|---|---|---|
| Số tham số | 24,44M | 27,35M | 233,85M (~9,6 lần) |
| GPU dùng để huấn luyện | T4 (14,6 GB) | L4 (22 GB) | L4 (22 GB) |
| Batch thực tối đa | 8 | 8 | 4 (đã bật gradient checkpointing) |
| VRAM forward, batch 8 (đo trên T4) | 2,05 GiB | *[đo]* | *[đo]* |
| Thời gian suy luận / tile 512² trên T4 | *[đo]* | *[đo]* | *[đo]* |
| Thời gian ước tính cho 1 cảnh 10 000 × 10 000 px | *[tính]* | *[tính]* | *[tính]* |

> *Ghi chú khi hoàn thiện:* đo thời gian suy luận bằng đoạn mã đo tốc độ trong cùng cell baseline. Với SegFormer và Swin-L, cần chạy trên runtime **T4** (không phải L4 như lúc huấn luyện), vì T4 là GPU dùng khi triển khai. Lưu ý T4 không hỗ trợ tốt bfloat16, nên hai mô hình này phải suy luận ở float16 hoặc float32; cần kiểm tra lại IoU sau khi đổi kiểu số.

Ngay cả khi chưa có số đo thời gian, chênh lệch gần 10 lần về số tham số và việc Swin-L chỉ chạy được batch 4 trên GPU 22 GB đã cho thấy Swin-L đắt hơn rất nhiều khi triển khai. Ứng dụng của đồ án chạy suy luận trên GPU T4 miễn phí hoặc chi phí thấp (Kaggle, Colab), nên chi phí là một tiêu chí lựa chọn quan trọng.

## 4.10. Kết quả trực quan

> **[Hình 4.9 — chèn ảnh]** Lưới so sánh trên cùng một bộ tile test, mỗi hàng một tile: ảnh RGB · nhãn thật · NDWI > 0 · ResNet34-UNet · SegFormer-B2 · Swin-L. Tô màu kết quả: xanh lá = TP (dự đoán đúng nước), đỏ = FP (báo nhầm), vàng = FN (bỏ sót). Nên chọn ít nhất 1 tile cho mỗi nguồn. Xuất từ các cell `show_predictions` (hiện đang bị ẩn output, cần chạy lại).
>
> **[Hình 4.10 — chèn ảnh]** Một số trường hợp thất bại tiêu biểu: (a) tile thuộc sự kiện UrbanFlood khó, (b) tile có bóng mây hoặc bóng nhà bị nhầm thành nước, (c) kênh hẹp bị SegFormer bỏ sót. Mỗi ảnh kèm chú thích ngắn về nguyên nhân.
>
> **[Hình 4.11 — chèn ảnh]** Dự đoán của mô hình được chọn trên toàn bộ một scene FloodPlanet test, ghép từ các tile theo vùng lõi (cột `row`, `col` trong manifest).

Khi viết phần nhận xét cho các hình trên, nên tập trung vào: chất lượng đường bờ nước (ResNet so với hai mô hình Transformer), các dòng nước hẹp, vùng đô thị, và vị trí của các lỗi báo nhầm. Đây là các điểm đã gợi ý từ số liệu ở mục 4.7.

## 4.11. Thảo luận

### 4.11.1. Vì sao mô hình nhỏ nhất lại tốt nhất

Kết quả có phần trái với kỳ vọng ban đầu là mô hình lớn hơn, hiện đại hơn sẽ tốt hơn. Có thể giải thích bằng ba yếu tố.

**Quy mô dữ liệu.** Dữ liệu huấn luyện chỉ khoảng 4900 tile, thuộc vài chục sự kiện. Theo các nghiên cứu gốc, Transformer phát huy lợi thế khi có nhiều dữ liệu, vì chúng có ít thiên hướng quy nạp (inductive bias) hơn CNN và phải tự học nhiều thứ mà CNN có sẵn trong kiến trúc, như tính cục bộ và tính bất biến khi dịch chuyển. Với lượng dữ liệu nhỏ, mô hình 234 triệu tham số như Swin-L dễ quá khớp, đúng như diễn biến huấn luyện ở mục 4.5.2.

**Tính chất của bài toán.** Phân đoạn nước dựa nhiều vào **đặc trưng phổ cục bộ**: nước tối ở NIR. Thông tin này nằm ngay tại từng pixel và lân cận gần, không cần ngữ cảnh rất xa. Thế mạnh của self-attention là nắm quan hệ xa trong ảnh, nhưng lợi thế đó ít giá trị hơn với bài toán này so với bài toán nhận dạng cảnh phức tạp.

**Độ phân giải của đầu ra.** U-Net dự đoán ở độ phân giải đầy đủ nhờ skip connection. SegFormer và UPerNet dự đoán ở 1/4 rồi nội suy lên. Với ảnh 3 m, kênh rạch và nước giữa các dãy nhà chỉ rộng vài pixel. Khác biệt event IoU trên RiverScope (ResNet 0,807, SegFormer 0,769) phù hợp với giải thích này. Tuy nhiên, khẳng định chắc chắn cần thêm số đo boundary F1 trên tập test cho cả ba mô hình.

### 4.11.2. Khác biệt giữa kết quả val và test

Trên tập validation, SegFormer có IoU gộp cao nhất (0,7388). Trên tập test, nó xếp sau ResNet ở cả ba nguồn. Có hai nguyên nhân chính:

- **Chọn checkpoint theo đúng độ đo được báo cáo.** SegFormer chọn checkpoint theo val global IoU. Đây chính là độ đo trong bảng chọn ngưỡng, nên con số trên val của nó được "tối ưu hóa" trực tiếp và có phần lạc quan. ResNet chọn theo val event IoU, nên con số val global IoU của nó không bị tối ưu hóa trực tiếp.
- **Thành phần khác nhau giữa các tập.** Val gộp có 450 trên 708 tile thuộc FloodPlanet, và chỉ có 3 + 23 + 2 sự kiện. Các sự kiện trong val và test khác nhau hoàn toàn (do chia theo sự kiện), nên thứ hạng trên val không nhất thiết giữ nguyên trên test.

Bài học rút ra là **không nên chọn mô hình dựa trên kết quả val**, mà phải dựa trên tập test độc lập, như đồ án đã làm.

### 4.11.3. Hạn chế của thực nghiệm

Để đánh giá đúng mức các kết luận, cần nêu rõ những hạn chế sau:

1. **Tập test có ít sự kiện.** FloodPlanet chỉ có 3 sự kiện test, UrbanFlood chỉ 2. Kết quả trên hai nguồn này phụ thuộc nhiều vào đặc điểm của từng sự kiện cụ thể. Khác biệt khoảng 1 điểm IoU giữa các mô hình chưa thể khẳng định là có ý nghĩa thống kê. RiverScope với 48 đoạn sông là nguồn đáng tin cậy nhất.
2. **Mỗi mô hình chỉ huấn luyện một lần**, với một seed (42). Chưa có ước lượng về độ dao động khi huấn luyện lại với seed khác.
3. **Điều kiện huấn luyện chưa hoàn toàn đồng nhất**: khác GPU (T4 và L4), khác kiểu số (float16 và bfloat16), khác lịch learning rate, và khác độ đo chọn checkpoint (mục 4.3). Một phần khác biệt này là có chủ ý, vì mỗi kiến trúc cần cấu hình phù hợp. Đáng chú ý là ResNet vẫn thắng dù không dùng các kỹ thuật bổ sung như warmup, drop path hay gradient clipping.
4. **SegFormer có thể chưa được huấn luyện hết khả năng**, vì giai đoạn 2 dừng do hết lịch learning rate khi val IoU vẫn đang tăng (mục 4.5.2).
5. **Boundary F1 chỉ được theo dõi trên val của Swin-L**, chưa được tính trên tập test cho cả ba mô hình.

Các hướng khắc phục gồm: bootstrap theo tile hoặc theo sự kiện để có khoảng tin cậy cho IoU; huấn luyện lặp lại với 2–3 seed; thống nhất độ đo chọn checkpoint; huấn luyện SegFormer với lịch dài hơn (khoảng 30 epoch); và tính boundary F1 trên tập test.

## 4.12. Lựa chọn mô hình

*Bảng 4.15. Tổng hợp các tiêu chí lựa chọn.*

| Tiêu chí | ResNet34-UNet | SegFormer-B2 | UPerNet Swin-L |
|---|---|---|---|
| IoU TB 3 nguồn (test) | **0,7599** (hạng 1) | 0,7500 (hạng 2) | 0,7359–0,7456 (hạng 3) |
| Thắng trên số nguồn | **3 / 3** | 0 / 3 | 0 / 3 |
| Event IoU RiverScope (48 sự kiện) | **0,807** | 0,769 | 0,804 |
| Precision FloodPlanet | **0,823** | 0,785 | 0,712 |
| Ổn định khi huấn luyện | Tốt | Tốt, có thể chưa hội tụ | Quá khớp sớm |
| Số tham số | **24,4M** | 27,4M | 233,9M |
| Phù hợp triển khai trên T4 | **Tốt nhất** (đã huấn luyện trên T4) | Cần đổi bf16 → fp16 | Nặng, chậm |

Dựa trên các tiêu chí trên, đồ án **chọn ResNet34-UNet (Notebook 02) làm mô hình cho ứng dụng phân tích tác động ngập**, với ngưỡng quyết định **τ = 0,40**. Lý do:

1. Mô hình có độ chính xác cao nhất hoặc ngang cao nhất trên cả ba nguồn, ở cả hai ngưỡng.
2. Precision cao, nên ít báo nhầm. Điều này quan trọng để không phóng đại số công trình bị ảnh hưởng.
3. Mô hình nhẹ nhất, chạy trực tiếp trên GPU T4 dùng cho triển khai mà không phải đổi kiểu số.

Cần nói rõ rằng khoảng cách giữa ba mô hình là **nhỏ**, khoảng 1–2 điểm IoU. Kết luận chính xác nhất là: *ba mô hình đạt độ chính xác tương đương; ResNet34-UNet nhỉnh hơn đều trên các nguồn và hiệu quả hơn hẳn về tài nguyên, nên được chọn.* Hệ thống ở Chương 5 vẫn được thiết kế để phục vụ cả ba mô hình, nên người dùng có thể chọn mô hình khác cho từng lần phân tích nếu cần.

## 4.13. Kết luận chương 4

Chương 4 đã trình bày quá trình huấn luyện ba mô hình theo quy trình hai giai đoạn, trước tiên trên FloodPlanet rồi tinh chỉnh trên ba nguồn PlanetScope, cùng phương pháp đánh giá khách quan: chia tập theo sự kiện, chọn ngưỡng chỉ trên val, đánh giá trên vùng lõi của tile. Kết quả cho thấy **ResNet34-UNet đạt IoU trung bình 0,760 trên ba nguồn**, cao nhất trong ba mô hình, dù nhỏ hơn Swin-L gần 10 lần. Swin-L có dấu hiệu quá khớp rõ do dữ liệu hạn chế. SegFormer-B2 ổn định nhưng có thể chưa hội tụ và kém hơn trên các dòng nước hẹp. UrbanFlood là trường hợp khó nhất với cả ba mô hình. Thực nghiệm cũng có những hạn chế cần lưu ý, chủ yếu là số sự kiện test ít và mỗi mô hình chỉ huấn luyện một lần.

Mô hình ResNet34-UNet được chọn để tích hợp vào ứng dụng phân tích tác động ngập, được trình bày ở Chương 5.

---

> *Ghi chú khi hoàn thiện chương:*
> - Điền Bảng 4.13 (baseline NDWI) và Bảng 4.14 (thời gian suy luận) sau khi chạy cell bổ sung.
> - Bổ sung Bảng 4.12 (kết quả theo sự kiện của giai đoạn 2) từ các file `source_heldout_per_event.csv`.
> - Chèn Hình 4.6, 4.9, 4.10, 4.11 từ notebook; các hình 4.3, 4.4, 4.5, 4.7, 4.8 đã vẽ bằng Mermaid từ log huấn luyện thật.
> - Các biểu đồ `xychart-beta` không có chú giải màu. Nếu xuất sang Word, nên vẽ lại bằng matplotlib để có legend.
