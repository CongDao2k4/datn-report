# CHƯƠNG 4: HUẤN LUYỆN VÀ THỰC NGHIỆM

## 4.1. Quy trình huấn luyện hai giai đoạn

Cả hai mô hình được huấn luyện theo cùng một quy trình hai giai đoạn (Hình 4.1). Nhánh CNN của cả hai khởi tạo từ trọng số ImageNet, lớp đầu được chuyển từ 3 kênh sang 4 kênh (B, G, R, NIR). Riêng ClayV1.5 UNet Hybrid nạp thêm encoder Clay v1.5 và giữ đóng băng nhánh này trong suốt hai giai đoạn.

![Hình 4.1. Quy trình huấn luyện hai giai đoạn cho ResNet34-UNet và ClayV1.5 UNet Hybrid.](../images/chuong-4/hinh-4-1.png)

*Hình 4.1. Quy trình huấn luyện hai giai đoạn cho ResNet34-UNet và ClayV1.5 UNet Hybrid.*

Giai đoạn 1 huấn luyện trên FloodPlanet, nhằm đánh giá mô hình trên đúng dạng dữ liệu lũ chính của đồ án. Giai đoạn 2 khởi tạo từ checkpoint tốt nhất của giai đoạn 1 và tinh chỉnh trên cả ba nguồn, để đánh giá khả năng dùng chung một mô hình cho cảnh lũ, sông và ngập khu dân cư.

## 4.2. Cấu hình huấn luyện

*Bảng 4.1. Cấu hình huấn luyện của hai mô hình.*

| Siêu tham số                      | ResNet34-UNet                                                   | ClayV1.5 UNet Hybrid                                                                   |
|-------------------|--------------------|---------------------------------|
| Số tham số                        | 24,44M                                                          | 342,18M (~30,73M có thể huấn luyện; 311,44M của Clay đóng băng)                        |
| Chi phí tính toán (FLOPs/tile)    | ~63 GFLOP (1×)                                                  | ~2,96 TFLOP (~47×; riêng nhánh Clay ~2 892 GFLOP)                                      |
| Pretrain                          | ImageNet-1k                                                     | ImageNet-1k (nhánh CNN) + Clay v1.5 (\~70 triệu ảnh vệ tinh, nhánh ngữ cảnh đóng băng) |
| GPU / kiểu số                     | T4 / float16                                                    | L4 / bfloat16                                                                          |
| Kích thước tile                   | 512 × 512                                                       | 512 × 512 (nhánh Clay xử lý qua 4 ô 256 × 256)                                         |
| Batch thực / tích lũy / hiệu dụng | 16 / 1 / 16                                                     | 8 / 1 / 8                                                                              |
| Hàm mất mát                       | BCE + Dice có mặt nạ                                            | Như ResNet34-UNet                                                                      |
| Tối ưu                            | AdamW                                                           | AdamW                                                                                  |
| Weight decay                      | 10⁻³                                                            | 0,01                                                                                   |
| LR giai đoạn 1                    | 10⁻⁴                                                            | Decoder/khối ghép 5×10⁻⁴; CNN encoder ×0,2 (10⁻⁴)                                      |
| LR giai đoạn 2                    | 5×10⁻⁵                                                          | Decoder/khối ghép 1,5×10⁻⁴; CNN encoder ×0,2 (3×10⁻⁵)                                  |
| Lịch LR                           | ReduceLROnPlateau (×0,5, patience 2)                            | Warmup (2 epoch gđ 1 / 1 epoch gđ 2) + cosine, LR cuối bằng 1% LR đỉnh                 |
| Đóng băng encoder CNN epoch đầu   | Không                                                           | Có (chỉ giai đoạn 1)                                                                   |
| Dropout                           | —                                                               | Context dropout 0,3 / Dropout2d 0,1 (nhánh Clay)                                       |
| EMA trọng số                      | Không                                                           | Có, decay 0,998 kèm warmup                                                             |
| Gradient clipping                 | Không                                                           | max_norm = 1,0                                                                         |
| Gradient checkpointing            | Không                                                           | Không (nhánh Clay chạy trong torch.no_grad())                                          |
| Epoch tối đa (gđ 1 / gđ 2)        | 15 / 15                                                         | 8 / 6                                                                                  |
| Early stopping patience           | 5                                                               | Tắt (chạy hết lịch cosine)                                                             |
| Độ đo chọn checkpoint             | val event IoU (gđ 1) / val source-event IoU (gđ 2)              | val_score = trung bình của source-mean IoU và event-mean IoU, trên trọng số EMA        |
| Tăng cường dữ liệu                | lật ngang/dọc, xoay 90°, nhiễu độ phân giải, độ sáng (Chương 3) | lật ngang/dọc, xoay 90°, độ sáng (Chương 3)                                            |
| Seed                              | 42                                                              | 42                                                                                     |

Cả hai mô hình dùng chung hàm mất mát BCE + Dice có mặt nạ, trọng số bằng nhau.

$$
L = 0{,}5\, L_{BCE}^{mask} + 0{,}5\, L_{Dice}^{mask}
$$

Một số lựa chọn cần giải thích thêm:

> **•** **Learning rate.** ClayV1.5 UNet Hybrid dùng warmup rồi giảm theo cosine, và đặt learning rate của nhánh CNN bằng 0,2 lần giá trị ở decoder/khối ghép. Nhánh CNN đã có trọng số ImageNet tốt nên chỉ cần chỉnh nhẹ; decoder và khối ghép Clay khởi tạo mới nên cần bước học lớn hơn.
>
> **•** **Weight decay** là 0,01 ở giai đoạn 1 và 10⁻⁴ ở giai đoạn 2 với ResNet34-UNet, và 0,01 cho cả hai giai đoạn với ClayV1.5 UNet Hybrid.
>
> **•** **Batch.** ClayV1.5 UNet Hybrid chạy vừa batch thực 8 trên GPU L4, không cần gradient accumulation. ResNet34-UNet nhẹ hơn nên dùng batch 16 trên T4.
>
> **•** **Chọn checkpoint.** ResNet34-UNet chọn theo val event IoU ở giai đoạn 1 và val source-event IoU (trung bình đều 3 nguồn của event IoU) ở giai đoạn 2. ClayV1.5 UNet Hybrid chọn theo val_score, tính trên trọng số EMA.
>
> **•** **EMA và tắt early stopping.** ClayV1.5 UNet Hybrid được đánh giá bằng bản trung bình trượt của trọng số (EMA). Điểm val của bản EMA dao động ít hơn, nên lịch cosine được chạy hết và checkpoint tốt nhất được giữ lại theo val_score.

$$
\text{val\_score} = \tfrac{1}{2}\left(\text{IoU}_{\text{source-mean}} + \text{IoU}_{\text{event-mean}}\right)
$$

## 4.3. Phương pháp đánh giá

### 4.3.1. Đánh giá trên vùng lõi của tile

Tile của tập validation và test được cắt chồng lấn với stride 256 (Chương 3, mục 3.7). Nếu tính độ đo trên toàn bộ tile, mỗi pixel ở giữa ảnh sẽ bị đếm tới bốn lần. Lớp PreparedTiles vì vậy dùng chế độ đánh giá vùng lõi (eval_core): với mỗi tile, chỉ tính độ đo trên vùng lõi 256 × 256 ở giữa, tức bỏ lề 128 pixel mỗi phía. Riêng các tile nằm ở mép scene thì giữ cả phần lề phía mép đó.

![Hình 4.2. Đánh giá trên vùng lõi để tránh đếm trùng pixel ở vùng chồng lấn.](../images/chuong-4/hinh-4-2.png)

*Hình 4.2. Đánh giá trên vùng lõi để tránh đếm trùng pixel ở vùng chồng lấn.*

### 4.3.2. Quy trình đánh giá

-   Chọn checkpoint theo độ đo trên tập validation, sau mỗi epoch.

-   Chọn ngưỡng τ trên tập xác thực:

> \- ResNet34-UNet thử τ từ 0,30 đến 0,90, bước 0,05, chọn theo đúng độ đo mục tiêu từng giai đoạn (val event IoU ở giai đoạn 1, val source-event IoU ở giai đoạn 2), kèm quy tắc ổn định ±0,005 ưu tiên giữ 0,50 khi sai khác nhỏ.
>
> \- ClayV1.5 UNet Hybrid thử τ từ 0,20 đến 0,80, bước 0,05, chọn theo IoU trung bình đều giữa các nguồn trên tập xác thực (ở giai đoạn 1 chỉ có FloodPlanet nên đại lượng này trùng với global IoU FloodPlanet).

\- Đánh giá trên tập test với ngưỡng đã chọn trên val, và với ngưỡng mặc định 0,5 để tham chiếu.

\- Báo cáo global IoU, F1, precision, recall và IoU trung bình theo nhóm cho từng nguồn. Nhóm là sự kiện, địa điểm hoặc đoạn sông theo cách chia dữ liệu.

\- Tổng hợp IoU và F1 bằng cách cho ba nguồn trọng số như nhau.

Với tập ngưỡng thử và tập nguồn, ngưỡng của **ClayV1.5 UNet Hybrid** là giá trị tối đa hóa **IoU trung bình nguồn** trên tập xác thực:

$$
\tau^{\ast} = \arg\max_{\tau \in \mathcal{T}} \; \frac{1}{|\mathcal{S}|} \sum_{s \in \mathcal{S}} \text{IoU}_{s}^{val}(\tau)
$$

Mỗi pixel được phân loại bằng xác suất nước pᵢ và ngưỡng τ:

$$
\hat{y}_i = \begin{cases} 1, & p_i \geq \tau \\ 0, & p_i < \tau \end{cases}
$$

Trên tập kiểm tra, IoU và F1 trung bình đều được tính từ ba điểm gộp pixel theo từng nguồn:

$$
\text{IoU}_{TB} = \frac{1}{3}\sum_{j=1}^{3} \text{IoU}_j, \qquad F1_{TB} = \frac{1}{3}\sum_{j=1}^{3} F1_j
$$

Tập validation được dùng để chọn checkpoint, ngưỡng và siêu tham số. Tập test được giữ riêng để so sánh các cấu hình đã khóa.

## 4.4. Diễn biến quá trình huấn luyện

### 4.4.1. Giai đoạn 1 — FloodPlanet

*Bảng 4.2. Tóm tắt giai đoạn 1.*

| Mô hình              | Số epoch đã chạy | Epoch tốt nhất | Độ đo val tốt nhất                                     | Lý do dừng      |
|----------------------|------------------|----------------|--------------------------------------------------------|-----------------|
| ResNet34-UNet        | 9 / 15           | 4              | event IoU = 0,6620 (global IoU 0,6737)                 | Early stopping  |
| ClayV1.5 UNet Hybrid | 8 / 8            | 1              | val_score = 0,6929 (event IoU 0,6856; global IoU 0,7002) | Hết lịch cosine |

**ClayV1.5 UNet Hybrid** đạt val_score cao nhất ngay ở epoch 1, khi encoder CNN còn đóng băng và chỉ decoder cùng khối ghép được học. Từ epoch 2, train loss giảm đều (0,426 xuống 0,199) nhưng val loss tăng (0,374 lên 0,451): mô hình học nhanh các sự kiện trong tập train FloodPlanet, vốn chỉ có 13 nhóm.

### 4.4.2. Giai đoạn 2 — huấn luyện đa nguồn dữ liệu

*Bảng 4.3. Tóm tắt giai đoạn 2.*

| Mô hình              | Số epoch đã chạy | Epoch tốt nhất | Độ đo val tốt nhất                                     | Lý do dừng      |
|----------------|------------|----------|--------------------|---------------|
| ResNet34-UNet        | 15 / 15          | 15             | source-event IoU = 0,7105                              | Hết 15 epoch    |
| ClayV1.5 UNet Hybrid | 6 / 6            | 4              | val_score = 0,7634 (source-mean IoU 0,7636; event IoU 0,7632) | Hết lịch cosine |

**ResNet34-UNet** đạt val source-event IoU cao nhất ở epoch 5 (0,7107; tương ứng val event IoU 0,7849 và val global IoU 0,7374), sau đó dừng sớm ở epoch 17 sau 12 epoch không cải thiện (Hình 4.3, Hình 4.4).

![Hình 4.3. Val source-event IoU của ResNet34-UNet ở giai đoạn 2. Đạt đỉnh ở epoch 5 (0,7107); learning rate giảm một nửa ở các epoch 9, 13 và 17.](../images/chuong-4/hinh-4-3.png)

*Hình 4.3. Val source-event IoU của ResNet34-UNet ở giai đoạn 2. Đạt đỉnh ở epoch 5 (0,7107); learning rate giảm một nửa ở các epoch 9, 13 và 17.*

![Hình 4.4. Loss và độ đo validation của ResNet34-UNet ở giai đoạn 2. Val loss dao động mạnh từ epoch 6.](../images/chuong-4/hinh-4-4.png)

*Hình 4.4. Loss và độ đo validation của ResNet34-UNet ở giai đoạn 2. Val loss dao động mạnh từ epoch 6.*

**ClayV1.5 UNet Hybrid** chạy hết lịch 6 epoch.

Ở epoch 4, mô hình đạt:

-   val event-mean IoU 0,7632

-   val source-mean IoU 0,7636

-   val global IoU 0,7313

-   val_score = 0,7634.

Các đường val tăng đều đến epoch 4 rồi đi ngang, val loss giữ quanh 0,34 (Hình 4.5, Hình 4.6).

![Hình 4.5. Diễn biến huấn luyện ClayV1.5 UNet Hybrid ở giai đoạn 1 (FloodPlanet), trích từ Notebook 06 v3. Val loss tăng từ epoch 2 trong khi train loss vẫn giảm.](../images/chuong-4/hinh-4-5.png)

*Hình 4.5. Diễn biến huấn luyện ClayV1.5 UNet Hybrid ở giai đoạn 1 (FloodPlanet), trích từ Notebook 06 v3. Val loss tăng từ epoch 2 trong khi train loss vẫn giảm.*

![Hình 4.6. Diễn biến huấn luyện ClayV1.5 UNet Hybrid ở giai đoạn 2 (đa nguồn), trích từ Notebook 06 v3. Đường val_score (đen) đạt đỉnh ở epoch 4.](../images/chuong-4/hinh-4-6.png)

*Hình 4.6. Diễn biến huấn luyện ClayV1.5 UNet Hybrid ở giai đoạn 2 (đa nguồn), trích từ Notebook 06 v3. Đường val_score (đen) đạt đỉnh ở epoch 4.*

So với ResNet34-UNet, đường validation của ClayV1.5 UNet Hybrid ở giai đoạn 2 mượt hơn hẳn. Một phần nhờ EMA làm trơn trọng số, một phần vì nhánh Clay đóng băng nên số tham số thực sự được cập nhật chỉ khoảng 30,7 triệu.

## 4.5. Chọn ngưỡng quyết định

Hai mô hình dùng tiêu chí quét ngưỡng khác nhau (Mục 4.3.2), nên kết quả được trình bày thành hai bảng riêng. Cả hai đều chọn 0,50 ở giai đoạn 2.

*Bảng 4.4. Global IoU trên tập validation (gộp 3 nguồn) theo ngưỡng, ResNet34-UNet, giai đoạn 2.*

| Ngưỡng          | Val global IoU |
|-----------------|----------------|
| 0,30            | 0,7335         |
| 0,35            | 0,7358         |
| 0,40            | 0,7371         |
| 0,45            | **0,7376**     |
| **0,50 (chọn)** | 0,7374         |
| 0,55            | 0,7366         |
| 0,60            | 0,7351         |
| 0,65            | 0,7327         |
| 0,70            | 0,7293         |
| 0,75            | 0,7253         |
| 0,80            | 0,7196         |
| 0,85            | 0,7108         |
| 0,90            | 0,6950         |

*Bảng 4.5. IoU trên tập validation theo nguồn và theo ngưỡng, ClayV1.5 UNet Hybrid, giai đoạn 2.*

| Ngưỡng          | FloodPlanet | RiverScope | UrbanFlood | TB đều 3 nguồn |
|-----------------|-------------|------------|------------|----------------|
| 0,20            | 0,7024      | **0,8695** | 0,6858     | 0,7526         |
| 0,25            | **0,7035**  | 0,8694     | 0,6981     | 0,7570         |
| 0,30            | 0,7033      | 0,8686     | 0,7077     | 0,7599         |
| 0,35            | 0,7026      | 0,8674     | 0,7152     | 0,7617         |
| 0,40            | 0,7012      | 0,8660     | 0,7218     | 0,7630         |
| 0,45            | 0,6991      | 0,8642     | 0,7276     | **0,7636**     |
| **0,50 (chọn)** | 0,6964      | 0,8620     | 0,7324     | **0,7636**     |
| 0,55            | 0,6932      | 0,8592     | 0,7360     | 0,7628         |
| 0,60            | 0,6895      | 0,8558     | 0,7385     | 0,7613         |
| 0,65            | 0,6852      | 0,8515     | 0,7400     | 0,7589         |
| 0,70            | 0,6799      | 0,8462     | **0,7403** | 0,7555         |
| 0,75            | 0,6730      | 0,8397     | 0,7396     | 0,7508         |
| 0,80            | 0,6635      | 0,8314     | 0,7369     | 0,7439         |

Ở giai đoạn 1, quét ngưỡng trên val FloodPlanet của ClayV1.5 UNet Hybrid chọn **0,45** (IoU 0,7004, so với 0,7002 ở 0,50).

![Hình 4.7. Độ đo validation theo ngưỡng của hai mô hình ở giai đoạn 2: (a) ResNet34-UNet, global IoU gộp 3 nguồn; (b) ClayV1.5 UNet Hybrid, IoU trung bình đều 3 nguồn.](../images/chuong-4/hinh-4-7.png)

*Hình 4.7. Độ đo validation theo ngưỡng của hai mô hình ở giai đoạn 2: (a) ResNet34-UNet, global IoU gộp 3 nguồn; (b) ClayV1.5 UNet Hybrid, IoU trung bình đều 3 nguồn.*

Một số nhận xét:

> **•** **Đỉnh rất phẳng ở cả hai mô hình.** Trong khoảng 0,30–0,60, global IoU của ResNet34-UNet chỉ dao động 0,0041 (0,7335 đến 0,7376). Theo tiêu chí val source-event IoU của Notebook 02 V2, điểm tại 0,50 đạt 0,7107, nằm trong vùng ổn định ±0,005 quanh đỉnh 0,7133 (ở 0,60–0,65), nên ngưỡng 0,50 được giữ lại. Với ClayV1.5 UNet Hybrid, IoU trung bình nguồn trong khoảng 0,40–0,60 chỉ chênh 0,0019 (0,7671 đến 0,7690).
>
> **•** **Mỗi nguồn ưa một ngưỡng khác nhau.** Với ClayV1.5 UNet Hybrid, FloodPlanet và RiverScope đạt cao nhất ở 0,25, còn UrbanFlood ở 0,70. UrbanFlood cần ngưỡng cao hơn vì mô hình dễ báo nhầm nước ở khu dân cư (bóng đổ, mái tối). Ngưỡng 0,50 là điểm cân bằng giữa ba nguồn.
>
> **•** **Đánh đổi precision–recall.** Với ResNet34-UNet, hạ ngưỡng từ 0,90 xuống 0,30 làm recall tăng từ 0,748 lên 0,886 và precision giảm từ 0,908 xuống 0,810.

## 4.6. Kết quả trên tập test

### 4.6.1. Giai đoạn 1 — FloodPlanet

*Bảng 4.6. Kết quả test FloodPlanet sau giai đoạn 1 (ngưỡng chọn trên val, không TTA).*

| Mô hình              | Ngưỡng | Global IoU | F1         | Precision  | Recall     | Event-mean IoU |
|---------------|----------|----------|---------|-----------|---------|-----------|
| ResNet34-UNet        | 0,50   | 0,5979     | 0,7483     | 0,6711     | **0,8456** | 0,6128         |
| ClayV1.5 UNet Hybrid | 0,50   | **0,6374** | **0,7786** | **0,7293** | 0,8349     | **0,6413**     |

*Bảng 4.7. IoU theo từng sự kiện của tập test FloodPlanet sau giai đoạn 1.*

| Sự kiện    | ResNet34-UNet | ClayV1.5 UNet Hybrid |
|------------|---------------|----------------------|
| Bangladesh | 0,5237        | **0,6082**           |
| Colombia   | **0,7445**    | 0,6928               |
| Somalia    | 0,5702        | **0,5914**           |

Ở giai đoạn 1, ResNet34-UNet tốt hơn rõ: global IoU 0,6668 so với 0,6260 (chênh 4,08 điểm phần trăm). ClayV1.5 UNet Hybrid có recall cao (0,8516) nhưng precision thấp (0,7027), tức báo nhầm nước nhiều hơn bỏ sót. Khoảng cách lớn nhất nằm ở Somalia (0,5911 so với 0,6791). Global IoU gộp số đếm ở cấp pixel, còn event-mean IoU cho mỗi sự kiện trọng số bằng nhau.

### 4.6.2. Giai đoạn 2 — đa nguồn

*Bảng 4.8. Kết quả test theo từng nguồn sau giai đoạn 2 (ngưỡng chọn trên val, không TTA).*

| Nguồn       | Mô hình              | Ngưỡng | Global IoU | F1         | Precision  | Recall     | Event IoU  | Số nhóm |
|-----------|----------|--------|--------|--------|---------|--------|--------|-------|
| FloodPlanet | ResNet34-UNet        | 0,50   | **0,6772** | **0,8076** | **0,8132** | 0,8020     | **0,6814** | 3       |
| FloodPlanet | ClayV1.5 UNet Hybrid | 0,50   | 0,6580     | 0,7937     | 0,7706     | **0,8182** | 0,6598     | 3       |
| RiverScope  | ResNet34-UNet        | 0,50   | 0,8949     | 0,9446     | 0,9493     | 0,9399     | **0,8018** | 48      |
| RiverScope  | ClayV1.5 UNet Hybrid | 0,50   | **0,8997** | **0,9472** | **0,9539** | **0,9406** | 0,7749     | 48      |
| UrbanFlood  | ResNet34-UNet        | 0,50   | 0,6999     | 0,8235     | 0,7653     | **0,8911** | **0,4871** | 2       |
| UrbanFlood  | ClayV1.5 UNet Hybrid | 0,50   | **0,7147** | **0,8336** | **0,7896** | 0,8828     | 0,4845     | 2       |

*Bảng 4.9. Global IoU test với ngưỡng cố định 0,5 (để tham chiếu).*

| Nguồn       | ResNet34-UNet | ClayV1.5 UNet Hybrid |
|-------------|---------------|----------------------|
| FloodPlanet | **0,6772**    | 0,6580               |
| RiverScope  | 0,8949        | **0,8997**           |
| UrbanFlood  | 0,6999        | **0,7147**           |

Cả hai mô hình đều chọn đúng 0,50 trên tập xác thực, nên Bảng 4.9 trùng với cột global IoU của Bảng 4.8.

*Bảng 4.10. Tổng hợp: trung bình đều giữa ba nguồn.*

| Mô hình              | Ngưỡng               | IoU TB 3 nguồn | F1 TB 3 nguồn | Event IoU TB 3 nguồn |
|-----------------|-----------------|-------------|------------|--------------|
| ResNet34-UNet        | chọn trên val (0,50) | 0,7573         | 0,8586        | **0,6568**           |
| ClayV1.5 UNet Hybrid | chọn trên val (0,50) | 0,7575         | 0,8582        | 0,6397               |

![Hình 4.8. Global IoU trên tập test theo nguồn của hai mô hình (ngưỡng 0,50, không TTA).](../images/chuong-4/hinh-4-8.png)

*Hình 4.8. Global IoU trên tập test theo nguồn của hai mô hình (ngưỡng 0,50, không TTA).*

Nhận xét chính:

> **•** **ClayV1.5 UNet Hybrid tốt hơn ở trung bình ba nguồn.** IoU TB đạt 0,7573 so với 0,7402 (+1,71 điểm phần trăm), F1 TB 0,8581 so với 0,8470, event IoU TB 0,6386 so với 0,6349.
>
> **•** **Lợi thế lớn nhất ở UrbanFlood (+5,30 điểm phần trăm, 0,7155 so với 0,6625).** Precision tăng từ 0,7205 lên 0,7899 trong khi recall gần như giữ nguyên. Ngữ cảnh rộng từ Clay giúp mô hình bớt nhầm bóng đổ, mái tối và mặt đường thành nước.
>
> **•** **RiverScope tăng 1,63 điểm phần trăm (0,8993 so với 0,8830)**, chủ yếu nhờ precision (0,9535 so với 0,9211). Event IoU theo 48 đoạn sông gần như ngang nhau (0,7751 so với 0,7732).
>
> **•** **ResNet34-UNet vẫn dẫn trên FloodPlanet (0,6752 so với 0,6572).** Trên cảnh lũ rộng, chi tiết đường bờ từ skip connection quan trọng hơn ngữ cảnh toàn cục, và giai đoạn 1 của ClayV1.5 UNet Hybrid vốn đã yếu hơn trên nguồn này.
>
> **•** **UrbanFlood vẫn là nguồn khó nhất theo nhóm.** Event IoU của cả hai mô hình dưới 0,49. Với ClayV1.5 UNet Hybrid, event-mean recall chỉ 0,5830 trong khi recall gộp pixel là 0,8837: một trong hai địa điểm bị bỏ sót nhiều. Tập kiểm tra UrbanFlood chỉ có hai nhóm, nên chênh lệch theo nhóm cần được diễn giải thận trọng.

Nếu dùng TTA (trung bình dự đoán của ảnh gốc và ba phép lật), IoU TB 3 nguồn của ClayV1.5 UNet Hybrid tăng lên 0,7632 (FloodPlanet 0,6685; RiverScope 0,9001; UrbanFlood 0,7211). Các bảng chính dùng kết quả không TTA để so sánh cùng điều kiện với ResNet34-UNet.

Các notebook xuất chỉ số từng nhóm giai đoạn 2 vào source_heldout_per_event.csv. ResNet34-UNet V2 ghi nhận thêm Boundary F1 trên tập test lần lượt là 0,5358 (FloodPlanet), 0,6668 (RiverScope) và 0,5204 (UrbanFlood).

## 4.7. So sánh với baseline NDWI

Baseline NDWI được đánh giá trên toàn bộ 847 tile của tập kiểm tra (FloodPlanet 423, RiverScope 235, UrbanFlood 189), dùng phản xạ hai kênh Green và NIR đã quy đổi về thang chung trước chuẩn hóa z-score, cùng mặt nạ hợp lệ (ignore = 255) và vùng lõi eval_core như các mô hình học sâu. Notebook 06 thực hiện hai phương pháp không huấn luyện: ngưỡng cố định NDWI \> 0, và ngưỡng tự động Otsu tính riêng cho từng tile trên các pixel hợp lệ.

$$
NDWI = \frac{\rho_{Green} - \rho_{NIR}}{\rho_{Green} + \rho_{NIR} + 10^{-6}}
$$

*Bảng 4.11. So sánh với baseline NDWI trên tập test (global IoU).*

| Phương pháp          | FloodPlanet | RiverScope | UrbanFlood | TB 3 nguồn |
|----------------------|-------------|------------|------------|------------|
| NDWI \> 0            | 0,2888      | 0,5504     | 0,4450     | 0,4280     |
| NDWI + Otsu          | 0,3432      | 0,7525     | 0,3568     | 0,4842     |
| ResNet34-UNet        | **0,6772**  | 0,8949     | 0,6999     | 0,7573     |
| ClayV1.5 UNet Hybrid | 0,6580      | **0,8997** | **0,7147** | 0,7575     |

Cả hai phương pháp ngưỡng chỉ số phổ đều thấp hơn rõ rệt so với mô hình học sâu. Với ngưỡng cố định NDWI \> 0, global IoU TB ba nguồn chỉ đạt 0,4280 (event IoU TB 0,2739; global F1 TB 0,5913; Boundary F1 tổng thể 0,5342). Nước lũ đục và nước nông thường có NDWI âm, nên ngưỡng 0 bỏ sót nhiều diện tích ngập: recall chỉ đạt 0,4126 trên FloodPlanet, 0,5723 trên RiverScope và 0,5079 trên UrbanFlood; riêng sự kiện urbanflood:BNA có IoU bằng 0.

Ngưỡng Otsu hạ điểm tách xuống vùng âm (trung vị −0,1991 trên FloodPlanet, −0,2749 trên RiverScope, −0,3633 trên UrbanFlood), nâng global IoU TB lên 0,4842 (event IoU TB 0,4299; global F1 TB 0,6319; Boundary F1 tổng thể 0,5236). Cải thiện rõ nhất ở RiverScope: global IoU tăng từ 0,5504 lên 0,7525 (event IoU 0,6245; recall 0,9125). Ngược lại, trên UrbanFlood global IoU giảm từ 0,4450 xuống 0,3568 vì precision chỉ còn 0,3856: Otsu buộc chia đôi histogram cả trên tile ít nước hoặc nhiều bóng đổ và mái công trình.

Hai baseline chạy rất nhẹ trên CPU (2,03 ms/tile với NDWI \> 0 và 6,70 ms/tile với NDWI + Otsu; RAM đỉnh khoảng 286 MB), nhưng khoảng cách chất lượng rất lớn.

ClayV1.5 UNet Hybrid vượt NDWI + Otsu 27,31 điểm phần trăm global IoU TB ba nguồn (0,7573 so với 0,4842): +31,40 trên FloodPlanet, +14,68 trên RiverScope và +35,87 trên UrbanFlood.

Với ResNet34-UNet, mức vượt là 25,60 điểm phần trăm (0,7402 so với 0,4842). Phân đoạn vùng ngập từ ảnh PlanetScope cần học đồng thời đặc trưng phổ bốn kênh và ngữ cảnh không gian, thay vì chỉ phân ngưỡng NDWI.

## 4.8. Kết quả trực quan

Hình 4.9–4.11 minh họa các dạng lỗi điển hình, trích từ lượt chạy Notebook 02 có lưu đầu ra trực quan (ResNet34-UNet, ngưỡng τ chọn trên val, 0,50). Cell trực quan hóa ở lượt chạy chính thức của cả hai mô hình bị Colab ẩn đầu ra khi lưu tệp, nên chưa có hình tương ứng cho ClayV1.5 UNet Hybrid. Mỗi hàng là một tile với ảnh RGB, nhãn thật, xác suất nước và bản đồ lỗi. Khung nét đứt màu vàng là phần dùng để tính độ đo.

Trên bản đồ lỗi, đỏ là pixel báo nhầm nước, xanh là pixel nước bị bỏ sót, xám là pixel bỏ qua. Hai ví dụ mỗi nguồn cho thấy sai khác giữa các tile của cùng một mô hình.

![Hình 4.9. Hai tile kiểm tra FloodPlanet từ Resnet Unet.](../images/chuong-4/hinh-4-9.png)

*Hình 4.9. Hai tile kiểm tra FloodPlanet từ Resnet Unet.*

![Hình 4.10. Hai tile kiểm tra RiverScope từResetUnet.](../images/chuong-4/hinh-4-10.png)

*Hình 4.10. Hai tile kiểm tra RiverScope từResetUnet.*

![Hình 4.11. Hai tile kiểm tra UrbanFlood từ Notebook 02.](../images/chuong-4/hinh-4-11.png)

*Hình 4.11. Hai tile kiểm tra UrbanFlood từ Notebook 02.*

Ví dụ UrbanFlood cho thấy hai tile của cùng địa điểm có thể cho kết quả rất khác nhau. Để so sánh trực quan hai mô hình và NDWI, cần tạo dự đoán trên đúng các tile có cùng mã và cùng nhãn.

## 4.9. Thảo luận

### 4.9.1. Diễn giải kết quả của ResNet34-UNet

ResNet34-UNet gọn nhẹ (24,44 triệu tham số), đạt kết quả tốt trên FloodPlanet ở cả giai đoạn 1 (0,6668) lẫn giai đoạn 2 (0,6752; event IoU 0,6759) và đạt 0,8830 trên RiverScope. Kết nối tắt trong U-Net và dự đoán ở độ phân giải đầy đủ giúp giữ rìa nước rõ nét trên cảnh lũ rộng. Tuy nhiên, ở giai đoạn 2 của bản V2 (T4, batch 16, có nhiễu độ phân giải), mô hình đạt đỉnh sớm ở epoch 5 rồi val loss dao động, và UrbanFlood (0,6625) còn nhiều dư địa cải thiện.

### 4.9.2. Diễn giải kết quả của ClayV1.5 UNet Hybrid

Ngữ cảnh từ Clay chỉ phát huy rõ khi huấn luyện đa nguồn. Ở giai đoạn 1, mô hình lai thua ResNet34-UNet 4,08 điểm phần trăm trên FloodPlanet và quá khớp ngay từ epoch 2. Sang giai đoạn 2, khi dữ liệu đa dạng hơn về địa hình và dạng nước, mô hình vượt lên ở RiverScope và UrbanFlood, và dẫn ở trung bình ba nguồn.

Mức cải thiện chủ yếu đến từ precision: +6,94 điểm phần trăm trên UrbanFlood và +3,24 trên RiverScope. Clay được huấn luyện trước trên ảnh vệ tinh đa phổ, nên bổ sung hiểu biết về ngữ cảnh rộng (khu dân cư, dòng sông), giúp loại bớt các vùng tối không phải nước. Trên FloodPlanet, nơi vùng ngập rộng và liền mảng, lợi ích này nhỏ hơn.

Khối ghép khởi tạo bằng 0, EMA và dropout ngữ cảnh giúp quá trình huấn luyện ổn định: đường val giai đoạn 2 tăng đều, không có epoch "may mắn" như ResNet34-UNet. Đổi lại, mô hình nặng hơn khoảng 14 lần về số tham số (342,18 triệu so với 24,44 triệu), và nhánh Clay vẫn phải chạy forward đầy đủ khi suy luận, khiến chi phí tính toán đạt khoảng 2,96 TFLOP/tile (gấp ~47 lần ResNet34-UNet với ~63 GFLOP/tile).

### 4.9.3. Khác biệt giữa kết quả val và test

Trên tập xác thực giai đoạn 2, ResNet34-UNet đạt val global IoU 0,7374 (ngưỡng 0,50; val source-event IoU 0,7107), còn ClayV1.5 UNet Hybrid đạt val global IoU 0,7316 và val_score ≈ 0,7670 trên trọng số EMA (Mục 4.4.2). Như vậy trên val, global IoU của ClayV1.5 UNet Hybrid thấp hơn một chút, nhưng trên test thì IoU TB của nó lại cao hơn. Khi đối chiếu cần lưu ý ba yếu tố:

> **•** **Khác tiêu chí chọn checkpoint.** ResNet34-UNet chọn theo val source-event IoU, còn ClayV1.5 UNet Hybrid chọn theo val_score. Val global IoU gộp pixel không phải đại lượng được tối ưu trực tiếp ở cả hai mô hình.
>
> **•** **Khác thành phần nguồn khi gộp pixel.** Trong 708 tile xác thực, 450 tile thuộc FloodPlanet, nên global IoU gộp nghiêng về FloodPlanet, đúng nguồn mà ClayV1.5 UNet Hybrid yếu hơn. Trung bình đều theo nguồn (0,7690 trên val) phản ánh công bằng hơn. Tập kiểm tra lại có các nhóm địa lý khác tập xác thực.
>
> **•** **Vai trò của từng tập.** Kết quả validation dùng để chọn checkpoint và ngưỡng; kết quả test dùng để so sánh hai cấu hình đã khóa. Muốn ước lượng hiệu năng không chệch sau bước chọn mô hình, cần thêm một tập đánh giá độc lập.

### 4.9.4. Hạn chế của thực nghiệm

> • Tập kiểm tra có 3 nhóm FloodPlanet, 48 đoạn sông RiverScope và 2 nhóm UrbanFlood. Các chênh lệch nhỏ cần được đọc cùng số nhóm và độ biến thiên giữa các nhóm.
>
> • Mỗi mô hình chỉ huấn luyện một lần, với một seed (42). Chưa có ước lượng độ dao động khi huấn luyện lại với seed khác; mức chênh 1,71 điểm phần trăm chưa được kiểm định thống kê.
>
> • Điều kiện huấn luyện chưa đồng nhất: khác GPU (T4 và L4), khác kiểu số (float16 và bfloat16), khác lịch learning rate và khác độ đo chọn checkpoint (Mục 4.2). Một phần khác biệt là có chủ ý, vì mỗi kiến trúc cần cấu hình phù hợp. Lượt chạy Notebook 02 V2 được thiết kế cho L4 (batch 16) nhưng thực tế chạy trên T4 với LR khởi điểm 10⁻⁴ và không có warmup, dẫn đến checkpoint tốt nhất xuất hiện sớm (epoch 3 ở giai đoạn 1, epoch 5 ở giai đoạn 2).
>
> • ClayV1.5 UNet Hybrid giữ nhánh Clay đóng băng hoàn toàn và chạy lịch ngắn (8 và 6 epoch); chưa khảo sát lượt huấn luyện dài hơn hay mở đóng băng một phần nhánh ngữ cảnh.
>
> • ClayV1.5 UNet Hybrid chưa tổng hợp Boundary F1 trên tập kiểm tra, nên chương này chưa lập bảng đối chiếu chung cho độ đo viền.
>
> • Chưa đo thời gian suy luận và bộ nhớ của hai mô hình trên cùng một GPU.

Có thể đánh giá độ ổn định bằng cách lặp lại nhiều seed và xây dựng khoảng tin cậy bootstrap theo nhóm; cách lấy mẫu theo nhóm giữ các tile chồng lấn của cùng cảnh trong cùng một đơn vị.

## 4.10. Lựa chọn mô hình

*Bảng 4.12. Tổng hợp các tiêu chí lựa chọn.*

| Tiêu chí                            | ResNet34-UNet                                 | ClayV1.5 UNet Hybrid                 |
|------------------------------|-------------------|-----------------------|
| IoU TB 3 nguồn (test)               | 0,7402                                        | **0,7573**                           |
| Event IoU TB 3 nguồn (test)         | 0,6349                                        | **0,6386**                           |
| Số nguồn có global IoU cao nhất     | 1 (FloodPlanet)                               | **2 (RiverScope, UrbanFlood)**       |
| Event IoU RiverScope (48 đoạn sông) | 0,773                                         | **0,775**                            |
| Precision FloodPlanet               | **0,776**                                     | 0,770                                |
| Ổn định khi huấn luyện              | Đạt đỉnh sớm (ep 3 / ep 5), val loss dao động | Ổn định với EMA (6 epoch, đỉnh ep 4) |
| Số tham số                          | **24,44M**                                    | 342,18M (~30,73M huấn luyện; 311,44M đóng băng) |
| Chi phí tính toán (FLOPs/tile)      | **~63 GFLOP (1×)**                            | ~2,96 TFLOP (~47×)                              |
| GPU đã huấn luyện                   | T4                                            | L4                                   |

Hệ thống triển khai đồng thời hai mô hình: ClayV1.5 UNet Hybrid là mô hình chính, ResNet34-UNet (ngưỡng 0,50) là mô hình dự phòng gọn nhẹ. Lựa chọn dựa trên ba tiêu chí:

> **1. Chất lượng tổng quát hóa:** ClayV1.5 UNet Hybrid đạt IoU TB ba nguồn cao nhất (0,7573) và dẫn trên RiverScope (0,8993) lẫn UrbanFlood (0,7155), nhờ tri thức tiền huấn luyện từ khoảng 70 triệu ảnh vệ tinh đa phổ. Mô hình phù hợp với các kịch bản ngập phức tạp, nhất là vùng đô thị nhiều bóng đổ.
>
> **2. Gọn nhẹ và giữ chi tiết biên:** ResNet34-UNet chỉ có 24,44 triệu tham số, đạt IoU TB 0,7402 và dẫn trên FloodPlanet (0,6752), với kết nối tắt U-Net giữ ranh giới vùng ngập rõ nét.
>
> **3. Khả năng triển khai trên GPU T4:** tổng quy mô hai mô hình khoảng 367 triệu tham số, trong đó nhánh Clay v1.5 chỉ chạy suy luận không tính gradient. Hai mô hình dự kiến nạp đồng thời trên GPU T4 16 GB ở độ chính xác nửa, cho phép người dùng chuyển đổi giữa mô hình chính và dự phòng.

Cấu hình mẫu của ứng dụng đặt ClayV1.5 UNet Hybrid làm mặc định cho các preset PlanetScope và giữ ResNet34-UNet (ngưỡng 0,50) làm phương án dự phòng. Khi trình bày kết quả demo, cần ghi rõ tên mô hình và ngưỡng áp dụng của lượt phân tích.

## 4.11. Kết luận chương 4

Hai mô hình ResNet34-UNet và ClayV1.5 UNet Hybrid được huấn luyện qua hai giai đoạn trên cùng bộ dữ liệu PlanetScope ba nguồn. Ở ngưỡng 0,50 chọn trên tập xác thực, ClayV1.5 UNet Hybrid đạt IoU trung bình đều ba nguồn 0,7573 (FloodPlanet 0,6572; RiverScope 0,8993; UrbanFlood 0,7155), cao hơn ResNet34-UNet 1,71 điểm phần trăm, với lợi thế lớn nhất ở UrbanFlood. ResNet34-UNet đạt 0,7402 (FloodPlanet 0,6752; RiverScope 0,8830; UrbanFlood 0,6625), dẫn trên FloodPlanet với chỉ 24,44 triệu tham số.

Cả hai mô hình vượt trội rõ rệt so với baseline NDWI, kể cả khi dùng ngưỡng Otsu (0,4842). Phần còn cần bổ sung là phép đo thời gian suy luận và bộ nhớ trên cùng GPU, Boundary F1 test của ClayV1.5 UNet Hybrid, và đánh giá nhiều seed để kiểm tra độ ổn định của mức chênh giữa hai mô hình.
