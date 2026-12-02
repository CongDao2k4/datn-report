# CHƯƠNG 4: HUẤN LUYỆN VÀ THỰC NGHIỆM

Chương này trình bày quá trình huấn luyện và kết quả kiểm tra hai mô hình phân đoạn nước trên ảnh PlanetScope. Chương mô tả cách chọn ngưỡng, tổng hợp độ đo trên ba nguồn, đối chiếu dự đoán với nhãn và giải thích lý do chọn mô hình. Hai phương pháp NDWI được mô tả ở mục 4.8.

## 4.1. Môi trường thực nghiệm

Các lượt huấn luyện chạy trên Google Colab. ResNet34-UNet dùng GPU T4, còn ClayV1.5 UNet Hybrid dùng GPU L4 theo log đã lưu.

*Bảng 4.1. Cấu hình phần cứng.*

| Thành phần | Notebook 02 (ResNet34-UNet) | Notebook Clay v3 (ClayV1.5 UNet Hybrid) |
|---|---|---|
| GPU | NVIDIA Tesla T4 | NVIDIA L4 |
| Bộ nhớ GPU | 14,6 GiB | 22,0 GiB |
| Số nhân CPU | 8 | 12 |
| RAM | Colab High-RAM (/dev/shm 24,6 GiB) | 53 GB |
| Kiểu số mixed precision | float16 (kèm GradScaler) | bfloat16 |
| Ổ SSD cục bộ | ~220 GiB trống | ~235 GiB trống |

*Bảng 4.2. Phần mềm và thư viện chính.*

| Thư viện | Vai trò |
|---|---|
| PyTorch | Nền tảng học sâu: tensor, autograd, AMP, DataLoader |
| segmentation-models-pytorch | Kiến trúc U-Net với encoder ResNet34 |
| rasterio, numpy, pandas | Đọc tile GeoTIFF, xử lý mảng, quản lý manifest |
| matplotlib, tqdm | Trực quan hóa, thanh tiến trình |
| huggingface_hub, safetensors | Tải trọng số pretrain Clay v1.5 (ViT-Large) |
| einops | Thao tác reshape/patchify cho nhánh ngữ cảnh Clay |

Mọi checkpoint, file kết quả và ngưỡng được lưu trên Google Drive, trong thư mục GeoAI-Flood/models/water_segmentation/\<mô hình\>/ (riêng lượt chạy chính thức Notebook 02 V2 lưu tách tại GeoAI-Flood-Rebuild/models/water_segmentation/unet_resnet34/run_planetscope_rebuild_l4_v4/), để có thể tiếp tục huấn luyện khi phiên Colab bị ngắt.

## 4.2. Quy trình huấn luyện hai giai đoạn

Cả hai mô hình được huấn luyện theo cùng một quy trình hai giai đoạn:

![Hình 4.1. Quy trình huấn luyện hai giai đoạn.](images/image16.png)

Giai đoạn 1 huấn luyện trên FloodPlanet từ trọng số ImageNet. Giai đoạn 2 lấy checkpoint tốt nhất của giai đoạn 1 và tinh chỉnh trên FloodPlanet, RiverScope và UrbanFlood. Mỗi epoch ở giai đoạn 2 có 4.866 mẫu, lấy cân bằng giữa ba nguồn.

Giai đoạn 1 huấn luyện ban đầu trên FloodPlanet. Giai đoạn 2 đánh giá khả năng dùng chung một mô hình cho cảnh lũ, sông và ngập đô thị.

## 4.3. Cấu hình huấn luyện

*Bảng 4.3. Siêu tham số huấn luyện của hai mô hình.*

| Siêu tham số | ResNet34-UNet | ClayV1.5 UNet Hybrid |
|---|---|---|
| Số tham số | 24,44M | 342,2M (~30,7M có thể huấn luyện) |
| Pretrain | ImageNet-1k | ImageNet-1k (nhánh CNN) + Clay v1.5 (~70M ảnh vệ tinh, nhánh ngữ cảnh đóng băng) |
| Kích thước tile | 512 × 512 | 512 × 512 (nhánh Clay xử lý qua 4 ô 256×256) |
| Batch thực / tích lũy / hiệu dụng | 16 / 1 / 16 | 8 / 1 / 8 |
| Hàm mất mát | BCE + Dice có mặt nạ | Như ResNet34-UNet |
| Tối ưu | AdamW | AdamW |
| Weight decay | 0,01 (gđ 1) / 10⁻⁴ (gđ 2) | 0,01 |
| LR giai đoạn 1 | 10⁻⁴ | Decoder/khối ghép 5×10⁻⁴; CNN encoder ×0,2 |
| LR giai đoạn 2 |  | Decoder/khối ghép 1,5×10⁻⁴; CNN encoder ×0,2 |
| Lịch LR | ReduceLROnPlateau (×0,5, patience 3) | Warmup (2 epoch gđ 1 / 1 epoch gđ 2) + cosine |
| Đóng băng encoder epoch đầu | Không | Có (chỉ giai đoạn 1) |
| Drop path / dropout | — | Context dropout 0,3 / Dropout2d 0,1 (nhánh Clay) |
| Gradient clipping | Không | max_norm = 1,0 |
| Gradient checkpointing | Không | Không (nhánh Clay chạy torch.no_grad()) |
| Mixed precision | float16 | bfloat16 |
| Epoch tối đa (gđ 1 / gđ 2) | 40 / 25 | 8 / 6 |
| Early stopping patience | 12 | Tắt (chạy hết lịch cosine) |
| Độ đo chọn checkpoint | val event IoU (gđ 1) / val source-event IoU (gđ 2) | val_score (trung bình IoU theo nguồn và theo sự kiện, trên trọng số EMA) |
| Tăng cường dữ liệu | lật ngang/dọc, xoay 90°, nhiễu độ phân giải, độ sáng (Chương 3) | lật ngang/dọc, xoay 90°, độ sáng (Chương 3) |
| Seed | 42 | 42 |

Cả hai mô hình dùng hàm mất mát ở đầu chính như mục 2.9.3.

$L_{main} = 0,5\, L_{BCE}^{mask} + 0,5\, L_{Dice}^{mask}$

$L_{train} = L_{main} + 0,2\, L_{aux}$

Một số lựa chọn cần giải thích thêm:

-   Các mô hình dùng learning rate khác nhau. ClayV1.5 UNet Hybrid dùng warmup và đặt learning rate của nhánh CNN bằng 0,2 lần giá trị ở decoder/khối ghép. Xem mục 2.10.6.

-   Weight decay là 0,01 ở giai đoạn 1 và $10^{-4}$ ở giai đoạn 2 với ResNet34-UNet, và 0,01 cho cả hai giai đoạn với ClayV1.5 UNet Hybrid.

-   **ClayV1.5 UNet Hybrid chạy vừa batch thực 8 trên GPU L4, không cần gradient accumulation, trong khi ResNet34-UNet nhẹ hơn nên dùng batch 16 trên T4.**

-   ResNet34-UNet chọn checkpoint theo val event IoU ở giai đoạn 1 và val source-event IoU (trung bình đều 3 nguồn của event IoU) ở giai đoạn 2. ClayV1.5 UNet Hybrid chọn checkpoint theo val_score (trung bình đều giữa IoU theo nguồn và theo sự kiện) trên trọng số EMA. Mục 4.11 thảo luận ảnh hưởng của các tiêu chí này.

## 4.4. Phương pháp đánh giá

### 4.4.1. Đánh giá trên vùng lõi của tile

Tile của tập validation và test được cắt chồng lấn với stride 256 (Chương 3, mục 3.7). Nếu tính độ đo trên toàn bộ tile, mỗi pixel ở giữa ảnh sẽ bị đếm tới bốn lần. Lớp PreparedTiles vì vậy dùng chế độ **đánh giá vùng lõi (eval_core)**: với mỗi tile, chỉ tính độ đo trên **vùng lõi 256×256 ở giữa**, tức bỏ lề 128 pixel mỗi phía. Riêng các tile nằm ở mép scene thì giữ cả phần lề phía mép đó.

Với lưới đánh giá này, mỗi pixel hợp lệ của cảnh được tính một lần. Ứng dụng ở Chương 5 dùng cách ghép riêng. Backend trộn xác suất ở vùng chồng lấn bằng trọng số cửa sổ Hann.

![Hình 4.2. Đánh giá trên vùng lõi để tránh đếm trùng pixel ở vùng chồng lấn.](images/image17.png)

### 4.4.2. Quy trình đánh giá

1.  **Chọn checkpoint** theo độ đo trên tập validation, sau mỗi epoch.

2.  Chọn ngưỡng $\tau$ trên tập xác thực. Thử các giá trị từ 0,30 đến 0,90 với bước 0,05. Với ClayV1.5 UNet Hybrid, global IoU gộp pixel của tập xác thực dùng để chọn ngưỡng; với ResNet34-UNet V2, ngưỡng được chọn theo đúng độ đo mục tiêu từng giai đoạn (val event IoU ở giai đoạn 1, val source-event IoU ở giai đoạn 2) kèm quy tắc ổn định ±0,005 ưu tiên giữ 0,50 khi sai khác nhỏ, và kết quả được lưu vào threshold.json.

3.  **Đánh giá trên tập test** với hai ngưỡng: ngưỡng đã chọn trên val, và ngưỡng mặc định 0,5 để tham chiếu.

4.  Báo cáo global IoU, F1, precision, recall và IoU trung bình theo nhóm cho từng nguồn. Nhóm là sự kiện, địa điểm hoặc đoạn sông theo cách chia dữ liệu ở Chương 3.

5.  Tổng hợp IoU và F1 bằng cách cho ba nguồn trọng số như nhau.

Với tập ngưỡng thử 𝒯, ngưỡng được chọn (theo tiêu chuẩn global IoU dùng ở ClayV1.5 UNet Hybrid) là giá trị tối đa hóa global IoU trên tập xác thực.

$\tau^{\ast} = {arg\ max}_{\tau \in T}{IoU}_{val}(\tau)$

Mỗi pixel được phân loại bằng xác suất nước và ngưỡng $\tau$.

$$\hat{y}_i = \begin{cases} 1, & p_i \ge \tau \\ 0, & p_i < \tau \end{cases}$$

Trên tập kiểm tra, IoU và F1 trung bình đều được tính từ ba điểm gộp pixel theo từng nguồn.

${IoU}_{TB} = \frac{1}{3}\sum_{j=1}^{3}{IoU}_{j},\quad{F1}_{TB} = \frac{1}{3}\sum_{j=1}^{3}{F1}_{j}$

Tập validation được dùng để chọn checkpoint, ngưỡng và siêu tham số. Tập test được giữ riêng để so sánh các cấu hình đã khóa.

## 4.5. Diễn biến quá trình huấn luyện

### 4.5.1. Giai đoạn 1 --- FloodPlanet

*Bảng 4.4. Tóm tắt giai đoạn 1.*

| Mô hình | Số epoch đã chạy | Epoch tốt nhất | Độ đo val tốt nhất | Lý do dừng |
|---|---|---|---|---|
| ResNet34-UNet | 15 / 40 | 3 | event IoU = 0,6756 | Early stopping |

ResNet34-UNet dừng sớm ở giai đoạn 1. ClayV1.5 UNet Hybrid cũng chạy giai đoạn 1 trên FloodPlanet, nhưng theo quy ước của đồ án (Mục 1), kết quả chi tiết giai đoạn 1 của Clay không được báo cáo riêng --- chỉ dùng làm điểm khởi tạo cho giai đoạn 2 đa nguồn.

### 4.5.2. Giai đoạn 2 --- đa nguồn

*Bảng 4.5. Tóm tắt giai đoạn 2.*

| Mô hình | Số epoch đã chạy | Epoch tốt nhất | Độ đo val tốt nhất | Lý do dừng |
|---|---|---|---|---|
| ResNet34-UNet | 17 / 25 | 5 | source-event IoU = 0,7107 | Early stopping |
| ClayV1.5 UNet Hybrid | 6 / 6 | 4 | val_score = 0,7483 | Hết lịch huấn luyện |

ResNet34-UNet đạt val source-event IoU cao nhất ở epoch 5 (0,7107; tương ứng val event IoU = 0,7849 và val global IoU = 0,7374), sau đó dừng sớm ở epoch 17 sau 12 epoch không cải thiện. ClayV1.5 UNet Hybrid chạy hết lịch 6 epoch (không early stopping), đạt val_score tốt nhất ở epoch 4 (0,7483; val global IoU = 0,7316, val event-mean IoU = 0,7649), trên trọng số EMA.

![](images/image46.png)

*Hình 4.3. Val source-event IoU của ResNet34-UNet ở giai đoạn 2. Đạt đỉnh ở epoch 5 (0,7107); learning rate giảm một nửa ở các epoch 9, 13 và 17.*

![](images/image1.png)

> *Hình 4.6. Biểu đồ huấn luyện đa nguồn của ResNet34-UNet. Diễn biến huấn luyện của ClayV1.5 UNet Hybrid ở giai đoạn 2 được tóm tắt bằng số liệu tại Bảng 4.5 thay vì biểu đồ riêng.*

## 4.6. Chọn ngưỡng quyết định

*Bảng 4.6. Global IoU trên tập validation (gộp 3 nguồn) theo ngưỡng, giai đoạn 2 --- ResNet34-UNet.*

| Ngưỡng | ResNet34-UNet |
|---|---|
| 0,30 | 0,7335 |
| 0,35 | 0,7358 |
| 0,40 | 0,7371 |
| 0,45 | 0,7376 |
| 0,50 | 0,7374 |
| 0,55 | 0,7366 |
| 0,60 | 0,7351 |
| 0,65 | 0,7327 |
| 0,70 | 0,7293 |
| 0,75 | 0,7253 |
| 0,80 | 0,7196 |
| 0,85 | 0,7108 |
| 0,90 | 0,6950 |
| Ngưỡng chọn | 0,50 |

*ClayV1.5 UNet Hybrid không khảo sát đầy đủ dải ngưỡng trên tập validation trong notebook v3; ngưỡng 0,50 được giữ làm mặc định, khớp quy ước chung của đồ án (Mục 2.12).*

Một số nhận xét (ResNet34-UNet):

-   Trong khoảng ngưỡng 0,30--0,60, global IoU của ResNet34-UNet dao động rất phẳng (khoảng 0,0041, từ 0,7335 đến 0,7376). Theo tiêu chí val source-event IoU của Notebook 02 V2, điểm tại ngưỡng 0,50 đạt 0,7107, nằm trong vùng ổn định ±0,005 quanh đỉnh 0,7133 (ở 0,60--0,65) nên ngưỡng cơ sở 0,50 được giữ lại.

-   **Ngưỡng thấp đổi precision lấy recall.** Với ResNet34-UNet, hạ ngưỡng từ 0,90 xuống 0,30 làm recall tăng từ 0,748 lên 0,886 và precision giảm từ 0,908 xuống 0,810.

-   **Trên val, ResNet34-UNet đạt global IoU gộp cao nhất trong dải ngưỡng khảo sát ở đây là 0,7374 (ngưỡng chọn 0,50). Trên tập kiểm tra, ClayV1.5 UNet Hybrid dẫn đầu rõ rệt với IoU trung bình ba nguồn 0,757, cao hơn ResNet34-UNet (0,7402) 1,68 điểm phần trăm (Mục 4.7.2).**

## 4.7. Kết quả trên tập test

### 4.7.1. Giai đoạn 1 --- FloodPlanet

*Bảng 4.7. Kết quả test FloodPlanet sau giai đoạn 1 (ngưỡng chọn trên val).*

| Mô hình | Ngưỡng | Global IoU | F1 | Precision | Recall | Event-mean IoU |
|---|---|---|---|---|---|---|
| ResNet34-UNet | 0,40 | 0,6668 | 0,8001 | 0,8464 | 0,7586 | 0,6661 |

*Bảng 4.8. IoU theo từng sự kiện của tập test FloodPlanet sau giai đoạn 1.*

| Sự kiện | ResNet34-UNet |
|---|---|
| Bangladesh | 0,6306 |
| Colombia | 0,6886 |
| Somalia | 0,6791 |

Ở giai đoạn 1, ResNet34-UNet đạt global IoU 0,6668 (tại ngưỡng 0,40), cùng F1 (0,8001), precision (0,8464) và event-mean IoU (0,6661); ResNet34-UNet đạt IoU cao nhất ở nhóm Somalia. Theo quy ước của đồ án, kết quả chi tiết giai đoạn 1 của ClayV1.5 UNet Hybrid không được báo cáo riêng (Mục 4.5.1); so sánh đầy đủ giữa hai mô hình được trình bày từ giai đoạn 2 đa nguồn (Mục 4.7.2). Global IoU gộp số đếm ở cấp pixel, còn IoU trung bình theo nhóm cho mỗi nhóm trọng số bằng nhau.

### 4.7.2. Giai đoạn 2 --- đa nguồn

*Bảng 4.9. Kết quả test theo từng nguồn sau giai đoạn 2 (ngưỡng chọn trên val).*

| Nguồn | Mô hình | Ngưỡng | Global IoU | F1 | Precision | Recall | Event IoU | Số sự kiện |
|---|---|---|---|---|---|---|---|---|
| FloodPlanet | ResNet34-UNet | 0,50 | 0,6752 | 0,8061 | 0,7761 | 0,8384 | 0,6759 | 3 |
|  | ClayV1.5 UNet Hybrid | 0,50 | 0,657 | 0,793 | 0,770 | 0,817 | 0,659 | 3 |
| RiverScope | ResNet34-UNet | 0,50 | 0,8830 | 0,9379 | 0,9211 | 0,9553 | 0,7732 | 48 |
|  | ClayV1.5 UNet Hybrid | 0,50 | 0,899 | 0,947 | 0,954 | 0,941 | 0,775 | 48 |
| UrbanFlood | ResNet34-UNet | 0,50 | 0,6625 | 0,7970 | 0,7205 | 0,8916 | 0,4556 | 2 |
|  | ClayV1.5 UNet Hybrid | 0,50 | 0,716 | 0,834 | 0,790 | 0,884 | 0,482 | 2 |

*Bảng 4.10. Kết quả test với ngưỡng cố định 0,5 (để tham chiếu).*

| Nguồn | ResNet34-UNet | ClayV1.5 UNet Hybrid |
|---|---|---|
| FloodPlanet | 0,6752 | 0,657 |
| RiverScope | 0,8830 | 0,899 |
| UrbanFlood | 0,6625 | 0,716 |

*Bảng 4.11. Tổng hợp: trung bình đều giữa ba nguồn.*

| Mô hình | Ngưỡng | IoU TB 3 nguồn | F1 TB 3 nguồn | Event IoU TB 3 nguồn |
|---|---|---|---|---|
| ClayV1.5 UNet Hybrid | chọn trên val (0,50) | 0,757 | 0,858 | 0,639 |
| ResNet34-UNet | chọn trên val (0,50) | 0,7402 | 0,8470 | 0,6349 |

So sánh global IoU theo nguồn giữa hai mô hình được trình bày trực tiếp ở Bảng 4.9 và Bảng 4.10.

Ở ngưỡng chọn trên tập xác thực, ClayV1.5 UNet Hybrid dẫn đầu trên hai trong ba nguồn: RiverScope (0,899) và UrbanFlood (0,716), đạt IoU trung bình đều cao nhất (0,757). ResNet34-UNet dẫn đầu trên FloodPlanet (0,6752) và đạt IoU trung bình đều 0,7402, thấp hơn ClayV1.5 UNet Hybrid 1,68 điểm phần trăm.

> FloodPlanet có global IoU thấp nhất với cả hai mô hình. UrbanFlood có IoU trung bình theo nhóm thấp nhất, từ 0,4556 đến 0,4958. Tập kiểm tra UrbanFlood chỉ có hai nhóm, nên chênh lệch nhỏ giữa các mô hình cần được diễn giải thận trọng.

Trên RiverScope, global IoU của ClayV1.5 UNet Hybrid (0,899) cao hơn ResNet34-UNet (0,8830). IoU trung bình theo đoạn sông phân biệt rõ hơn, với 0,775 cho ClayV1.5 UNet Hybrid so với 0,7732 cho ResNet34-UNet.

Trong các kết quả UrbanFlood, recall cao hơn precision ở cả hai mô hình. Chênh lệch này cho thấy số pixel nước báo nhầm cao hơn số pixel nước bỏ sót khi gộp toàn nguồn.

Các notebook có mã xuất chỉ số từng nhóm giai đoạn 2 vào source_heldout_per_event.csv. Bảng 4.9 dùng các số liệu theo nguồn được lưu trong đầu ra notebook; riêng ResNet34-UNet V2 ghi nhận thêm Boundary F1 trên tập test lần lượt là 0,5358 (FloodPlanet), 0,6668 (RiverScope) và 0,5204 (UrbanFlood).

## 4.8. So sánh với baseline NDWI

Baseline NDWI dùng giá trị Green và NIR sau khi quy đổi về thang chung. Mã NB02_cell_baseline_NDWI.py lấy các pixel hợp lệ trong vùng lõi của cùng tập kiểm tra. Có hai cách tách nước là so với ngưỡng 0 hoặc dùng ngưỡng Otsu tính riêng cho từng tile.

$NDWI = \frac{\rho_{Green} - \rho_{NIR}}{\rho_{Green} + \rho_{NIR} + 10^{-6}}$

*Bảng 4.12. So sánh với baseline NDWI trên tập test (global IoU).*

| Phương pháp | FloodPlanet | RiverScope | UrbanFlood | TB 3 nguồn |
|---|---|---|---|---|
|  | Chưa đo | Chưa đo | Chưa đo | Chưa đo |
| NDWI + Otsu | Chưa đo | Chưa đo | Chưa đo | Chưa đo |
| ResNet34-UNet | 0,6752 | 0,8830 | 0,6625 | 0,7402 |
| ClayV1.5 UNet Hybrid | 0,657 | 0,899 | 0,716 | 0,757 |

> Cần chạy baseline trên bộ tile kiểm tra để điền điểm NDWI. Bảng 4.12 hiện trình bày kết quả đã lưu của hai mô hình học sâu và hai hàng đối chứng chờ đo.

## 4.9. Chi phí tính toán

*Bảng 4.13. So sánh chi phí của hai mô hình.*

| Tiêu chí | ResNet34-UNet | ClayV1.5 UNet Hybrid |
|---|---|---|
| Số tham số | 24,44M | 342,2M (~14 lần) |
| GPU dùng để huấn luyện | T4 (14,56 GiB) | L4 (22,03 GiB) |
| Batch thực khi huấn luyện | 16 | 8 |
| VRAM forward (đo riêng trên T4) | Chưa đo | Chưa đo |
| Thời gian suy luận / tile 512 × 512 pixel trên T4 | Chưa đo | Chưa đo |
| Suy luận ước tính cho cảnh 10 000 × 10 000 pixel | Chưa ước tính | Chưa ước tính |

> Các notebook hiện hành chưa chạy phép đo chuẩn thời gian suy luận và bộ nhớ cấp phát đỉnh trên cùng cấu hình phần cứng; do đó các dòng đo suy luận trong Bảng 4.13 được ghi là Chưa đo để đảm bảo đối chiếu công bằng giữa hai mô hình.

Phép đo đề xuất dùng cùng phần cứng, kiểu số, kích thước tile và batch. Sau các lượt làm nóng, đồng bộ CUDA trước và sau khi đo. Gọi Δt là tổng số giây của K batch, mỗi batch có B tile.

$t_{tile} = \frac{1\, 000\,\Delta t}{B\, K}$

Với lưới kiểm tra bước trượt 256 pixel, số tile của một cảnh vuông 10.000 pixel mỗi chiều và thời gian forward ước tính được tính như sau.

$N_{tile} = \left( 1 + \left\lceil\dfrac{10\,000 - 512}{256}\right\rceil \right)^{2} = 1\,521$

$T_{scene} \approx \frac{N_{tile}\, t_{tile}}{1\, 000}$

Ước tính chỉ bao gồm forward. Luồng ứng dụng còn cắt ảnh, truyền dữ liệu, ghép tile và xử lý địa lý, nên cần phép đo riêng.

## 4.10. Kết quả trực quan

> Hình 4.9--4.11 minh họa các dạng lỗi điển hình trích từ lượt chạy Notebook 02 trước có lưu đầu ra trực quan (ResNet34-UNet ở ngưỡng $\tau$ chọn trên val $(0{,}50)$), do cell trực quan hóa ở lượt chạy chính thức (L4 V2, ngưỡng 0,50) bị Colab ẩn đầu ra khi lưu tệp. Mỗi hàng là một tile với ảnh RGB, nhãn thật, xác suất nước và bản đồ lỗi. Khung nét đứt màu vàng là phần dùng để tính độ đo.

Trên bản đồ lỗi, đỏ biểu thị pixel báo nhầm nước, xanh biểu thị pixel nước bị bỏ sót và xám là pixel bỏ qua. Hai ví dụ mỗi nguồn minh họa sai khác giữa các tile của cùng một mô hình.

![Hình 4.9. Hai tile kiểm tra FloodPlanet từ Notebook 02.](images/image20.png)

![Hình 4.10. Hai tile kiểm tra RiverScope từ Notebook 02.](images/image28.png)

![Hình 4.11. Hai tile kiểm tra UrbanFlood từ Notebook 02.](images/image22.png)

Ví dụ UrbanFlood cho thấy hai tile của cùng địa điểm có thể cho kết quả rất khác nhau. Để so sánh trực quan hai mô hình và NDWI, cần tạo dự đoán trên đúng các tile có cùng mã và cùng nhãn.

## 4.11. Thảo luận

### 4.11.1. Diễn giải kết quả của ResNet34-UNet

ResNet34-UNet có số tham số thấp nhất (24,44 triệu) và dẫn đầu trên nguồn FloodPlanet ở cả giai đoạn 1 (0,6668) lẫn giai đoạn 2 (0,6752; event IoU 0,6759). Kết nối tắt trong U-Net và dự đoán ở độ phân giải đầy đủ giúp giữ chi tiết rìa nước tốt trên cảnh lũ rộng. Tuy nhiên, ở giai đoạn 2 của phiên bản V2 (chạy trên T4 với batch 16 và nhiễu độ phân giải), mô hình đạt đỉnh sớm ở epoch 5 rồi xuất hiện dao động validation loss, khiến hiệu năng trên UrbanFlood (0,6625) và RiverScope (0,8830) thấp hơn ClayV1.5 UNet Hybrid và kéo IoU trung bình 3 nguồn xuống vị trí thứ hai (0,7402).

### 4.11.2. Khác biệt giữa kết quả val và test

Trên tập xác thực, ResNet34-UNet đạt global IoU gộp pixel 0,7374 (tại ngưỡng chọn 0,50). ClayV1.5 UNet Hybrid đạt val global IoU 0,7316 và val event-mean IoU 0,7649 ở epoch tốt nhất (epoch 4/6, val_score 0,7483 trên trọng số EMA) --- notebook v3 không khảo sát đầy đủ dải ngưỡng validation nên không có một con số val "gộp 3 nguồn" trực tiếp để đối chiếu cột với ResNet. Trên tập kiểm tra, ClayV1.5 UNet Hybrid dẫn đầu rõ rệt với IoU trung bình ba nguồn 0,757, so với 0,7402 của ResNet34-UNet --- chênh lệch 1,68 điểm phần trăm:

-   **Chọn checkpoint theo đúng độ đo được báo cáo vẫn là nguyên tắc quan trọng. ClayV1.5 UNet Hybrid chọn checkpoint theo val_score (trung bình đều IoU theo nguồn và theo sự kiện) trên trọng số EMA, giúp điểm validation ổn định hơn và ít phụ thuộc vào một epoch ngẫu nhiên may mắn. Một lượt huấn luyện thử nghiệm khác (không dùng EMA) từng cho thấy hiện tượng này rõ: val event IoU trên UrbanFlood tăng vọt lên 0,653 ở một epoch rồi giảm còn 0,428 ngay epoch sau, trong khi hiệu năng thật trên test chỉ đạt 0,456 --- minh chứng cho thấy điểm validation không có EMA có thể gây hiểu nhầm. ResNet34-UNet chọn theo val source-event IoU (không dùng EMA), nên vẫn có thể gặp rủi ro tương tự, dù lượt chạy chính thức không quan sát thấy dao động cực đoan như vậy.**

-   Trong 708 tile xác thực, 450 tile thuộc FloodPlanet. Khi gộp pixel, mỗi nguồn có thể đóng góp số đếm khác nhau. Tập kiểm tra lại có các nhóm địa lý khác tập xác thực.

Kết quả validation dùng để chọn checkpoint và ngưỡng quyết định. Kết quả test dùng để so sánh hai cấu hình đã khóa. Việc chọn ClayV1.5 UNet Hybrid từ phép so sánh này vẫn cần một tập đánh giá bổ sung độc lập nếu muốn ước lượng hiệu năng không chệch sau bước chọn mô hình.

### 4.11.3. Hạn chế của thực nghiệm

Để đánh giá đúng mức các kết luận, cần nêu rõ những hạn chế sau:

1.  Tập kiểm tra có 3 nhóm FloodPlanet, 48 đoạn sông RiverScope và 2 nhóm UrbanFlood. Các chênh lệch nhỏ cần được đọc cùng số nhóm và độ biến thiên giữa các nhóm.

2.  **Mỗi mô hình chỉ huấn luyện một lần**, với một seed (42). Chưa có ước lượng về độ dao động khi huấn luyện lại với seed khác.

3.  **Điều kiện huấn luyện chưa hoàn toàn đồng nhất**: khác GPU (T4 và L4), khác kiểu số (float16 và bfloat16), khác lịch learning rate, và khác độ đo chọn checkpoint (mục 4.3). Một phần khác biệt này là có chủ ý, vì mỗi kiến trúc cần cấu hình phù hợp. Đáng chú ý là lượt chạy Notebook 02 V2 được thiết kế cho cấu hình L4 (batch 16) nhưng thực tế chạy trên T4 với LR khởi điểm 10⁻⁴ và không có warmup, dẫn đến checkpoint tốt nhất xuất hiện sớm (epoch 3 ở giai đoạn 1, epoch 5 ở giai đoạn 2).

4.  ClayV1.5 UNet Hybrid chạy hết lịch 6 epoch ở giai đoạn 2 mà không early stopping (val_score tốt nhất ở epoch 4). Chưa có lượt chạy dài hơn để đánh giá khả năng cải thiện thêm.

5.  Notebook ResNet34-UNet V2 đã ghi nhận Boundary F1 trên tập kiểm tra (0,5358 trên FloodPlanet; 0,6668 trên RiverScope; 0,5204 trên UrbanFlood), còn Notebook Clay v3 chưa đo Boundary F1. Do chưa có đủ số đo Boundary F1 tập kiểm tra cho cả hai mô hình, chương này chưa lập bảng so sánh chung.

Có thể đánh giá độ ổn định bằng cách lặp lại nhiều seed và xây dựng khoảng tin cậy theo nhóm. Cách lấy mẫu theo nhóm giữ các tile chồng lấn của cùng cảnh ở chung một đơn vị.

## 4.12. Lựa chọn mô hình

*Bảng 4.14. Tổng hợp các tiêu chí lựa chọn.*

| Tiêu chí | ResNet34-UNet | ClayV1.5 UNet Hybrid |
|---|---|---|
| IoU TB 3 nguồn (test) | 0,7402 (hạng 2) | 0,757 (hạng 1) |
| Số nguồn có global IoU cao nhất | 1 / 3 (FloodPlanet) | 2 / 3 (RiverScope, UrbanFlood) |
| Event IoU RiverScope (48 sự kiện) | 0,773 | 0,775 |
| Precision FloodPlanet | 0,776 | 0,770 |
| Ổn định khi huấn luyện | Đạt đỉnh sớm (ep 3 / ep 5), val loss dao động | Dùng EMA, chạy hết lịch 6 epoch không early-stop, val_score ổn định |
| Số tham số | 24,4M | 342,2M (~30,7M có thể huấn luyện) |
| Bằng chứng về GPU | Đã huấn luyện trên T4 | Đã huấn luyện trên L4 |

ClayV1.5 UNet Hybrid là lựa chọn chính từ kết quả thực nghiệm cho ứng dụng phân tích tác động ngập, trong khi ResNet34-UNet là phương án thay thế nhẹ giàu tiềm năng khi cần suy luận nhanh, ít tài nguyên. Ngưỡng đã chọn trên tập xác thực là τ = 0,50. Lý do lựa chọn gồm các điểm sau.

1.  Ở ngưỡng chọn trên tập validation (0,50), ClayV1.5 UNet Hybrid đạt IoU trung bình đều ba nguồn cao nhất (0,757) và F1 trung bình cao nhất (0,858), đồng thời dẫn đầu trên cả RiverScope (0,899) và UrbanFlood (0,716) --- chênh lệch 1,68 điểm phần trăm so với ResNet34-UNet (0,7402).

2.  ClayV1.5 UNet Hybrid đạt precision cao trên RiverScope và UrbanFlood (0,954 và 0,790), giúp hạn chế báo nhầm vùng ngập khi chồng lớp lên công trình và đường giao thông; trên FloodPlanet, precision (0,770) gần với ResNet34-UNet (0,776).

3.  ClayV1.5 UNet Hybrid có khoảng 342,2 triệu tham số (lớn hơn ResNet34-UNet khoảng 14 lần), chủ yếu do encoder Clay 311 triệu tham số đóng băng vẫn phải chạy forward lúc suy luận --- chi phí tính toán cao hơn đáng kể. Vì vậy ResNet34-UNet (24,44 triệu tham số, ngưỡng 0,50) được giữ làm lựa chọn bổ sung trên ứng dụng khi cần tốc độ, ví dụ suy luận trên thiết bị hạn chế tài nguyên.

Cấu hình mẫu của ứng dụng hiện đặt ClayV1.5 UNet Hybrid (ngưỡng 0,50) làm mặc định cho các preset PlanetScope, nhất quán trực tiếp với kết quả thực nghiệm ở chương này. Khi dùng kết quả demo, cần ghi rõ tên mô hình và ngưỡng của chính lượt phân tích.

## 4.13. Kết luận chương 4

Cả hai mô hình được huấn luyện qua hai giai đoạn và đánh giá trên ba nguồn PlanetScope. ClayV1.5 UNet Hybrid đạt IoU trung bình đều cao nhất (0,757 tại ngưỡng 0,50) và dẫn đầu trên RiverScope lẫn UrbanFlood, nhờ ngữ cảnh bổ sung từ mô hình nền tảng địa không gian Clay v1.5 và kỹ thuật EMA giúp chọn checkpoint ổn định hơn; ResNet34-UNet đứng thứ hai (0,7402 tại ngưỡng 0,50) với ưu thế dẫn đầu trên FloodPlanet, số tham số nhẹ nhất và chi phí suy luận thấp nhất. FloodPlanet có global IoU thấp nhất, còn UrbanFlood có IoU trung bình theo nhóm thấp nhất.

Cần thêm số đo NDWI và thời gian suy luận để hoàn tất đối chiếu ở mục 4.8--4.9.
