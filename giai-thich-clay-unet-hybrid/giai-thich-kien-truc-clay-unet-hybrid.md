# Giải thích kiến trúc ClayV1.5 UNet Hybrid — từng thành phần, từng hình dạng tensor

> Tài liệu dạng bài giảng cho đồ án GeoAI-Flood. Mọi con số (kích thước, số kênh, số tham số) lấy từ notebook `06_M4_Clay15_UNet_Hybrid_PlanetScope_v3.ipynb` và `clay_encoder.py`. Hình minh hoạ nằm trong thư mục `hinh/`.

**Mục lục**

0. [Kiến thức nền: tensor, "pixel đặc trưng", tỉ lệ thu nhỏ](#0-kiến-thức-nền)
1. [Bức tranh tổng thể](#1-bức-tranh-tổng-thể)
2. [Đầu vào](#2-đầu-vào)
3. [Encoder ResNet34](#3-encoder-resnet34)
4. [Encoder Clay v1.5](#4-encoder-clay-v15)
5. [Bản đồ ngữ cảnh ctx](#5-bản-đồ-ngữ-cảnh-ctx)
6. [FuseBlock](#6-fuseblock)
7. [Skip connection](#7-skip-connection)
8. [Decoder U-Net](#8-decoder-u-net)
9. [Đầu ra: logit → sigmoid → mask](#9-đầu-ra-logit--sigmoid--mask)
10. [Tổng kết: tham số và chi phí](#10-tổng-kết)
11. [Bảng thuật ngữ](#11-bảng-thuật-ngữ)

---

## 0. Kiến thức nền

Trước khi đi vào mô hình, cần thống nhất ba khái niệm dùng xuyên suốt bài.

![Tensor và tỉ lệ thu nhỏ](hinh/h00_tensor_va_ti_le.png)

### 0.1. Tensor `B × C × H × W`

Trong PyTorch, ảnh và đặc trưng được lưu dưới dạng tensor 4 chiều:

| Ký hiệu | Ý nghĩa | Ví dụ |
|---|---|---|
| **B** | Batch: số ảnh xử lý cùng lúc | 8 |
| **C** | Channel: số kênh | 4 (B, G, R, NIR) hoặc 64, 128… |
| **H** | Height: chiều cao, tính bằng số ô | 512 |
| **W** | Width: chiều rộng | 512 |

Ảnh vào có C = 4 vì mỗi pixel có 4 giá trị phản xạ. Khi đi sâu vào mạng, C tăng lên (64, 128, 512…) vì mạng tự tạo ra nhiều "kênh đặc trưng". Mỗi kênh là một bộ lọc học được, nhạy với một kiểu mẫu nào đó: cạnh ngang, mặt nước phẳng, mái nhà…

### 0.2. "Pixel" trong feature map

Khi nói "1 pixel" của feature map, ta muốn nói **một vị trí (h, w)**. Tại vị trí đó không còn một con số màu, mà là **một vector C số** chạy theo chiều sâu của khối (ô đỏ trong hình). Ví dụ: tại tầng `128 × 64 × 64`, mỗi pixel là một vector 128 số.

### 0.3. Tỉ lệ 1/s và diện tích thực địa

Nếu feature map có kích thước bằng 1/s ảnh gốc, thì mỗi ô của nó **đại diện cho một khối s × s pixel gốc**. PlanetScope có GSD 3 m/pixel, nên:

| Tỉ lệ | 1 ô = | Diện tích thực địa |
|---|---|---|
| 1/2 | 2 × 2 px | ≈ 6 × 6 m |
| 1/4 | 4 × 4 px | ≈ 12 × 12 m |
| 1/8 | 8 × 8 px | ≈ 24 × 24 m |
| 1/16 | 16 × 16 px | ≈ 48 × 48 m |
| 1/32 | 32 × 32 px | ≈ 96 × 96 m |

**Vùng tiếp nhận (receptive field)** là vùng ảnh gốc mà một ô thực sự "nhìn thấy". Nó luôn rộng hơn khối s × s, vì các lớp tích chập chồng lên nhau làm vùng nhìn lan dần ra.

**Quy tắc đánh đổi:** càng xuống sâu thì mạng càng hiểu *"đây là cái gì"* nhưng càng mất *"nó nằm chính xác ở đâu"*. U-Net sinh ra để giải quyết mâu thuẫn này.

### 0.4. Công thức kích thước đầu ra của tích chập

$$
H_{out} = \left\lfloor \frac{H_{in} + 2p - k}{s} \right\rfloor + 1
$$

**Chú thích ký hiệu:**

| Ký hiệu | Nghĩa |
|---|---|
| $H_{in}$, $H_{out}$ | Chiều cao trước và sau phép tích chập (chiều rộng tính y hệt) |
| $k$ | Kích thước nhân (kernel), ví dụ 3 với Conv 3×3 |
| $s$ | Bước nhảy (stride): mỗi lần trượt nhân dịch đi s ô |
| $p$ | Phần đệm (padding): số hàng/cột số 0 thêm vào mỗi biên |
| $\lfloor\cdot\rfloor$ | Làm tròn xuống |

Ví dụ Conv 7×7, s = 2, p = 3 trên ảnh 512: (512 + 6 − 7)/2 + 1 = 256,5 → làm tròn xuống **256**. Conv 3×3, s = 1, p = 1: (H + 2 − 3)/1 + 1 = **H**, giữ nguyên kích thước.

---

## 1. Bức tranh tổng thể

![Tổng quan kiến trúc](hinh/h01_tong_quan.png)

**ClayV1.5 UNet Hybrid** là mô hình phân đoạn ngữ nghĩa nhị phân: với mỗi pixel, nó trả lời "nước hay không nước". Mô hình gồm 5 thành phần:

| # | Thành phần | Là gì | Trạng thái | Tham số |
|---|---|---|---|---|
| 1 | Encoder ResNet34 | Mạng CNN 34 lớp, pretrain ImageNet. Thu nhỏ ảnh, trích 5 mức đặc trưng | Train | 21,29 triệu |
| 2 | Encoder Clay v1.5 | Foundation model ViT cho ảnh viễn thám. Cho ra đặc trưng có ngữ cảnh rộng | **Đóng băng** | 311,44 triệu |
| 3 | Khối nén `clay_proj` | Nén 3072 kênh Clay → 256 kênh = **ctx** | Train | 0,79 triệu |
| 4 | 3 FuseBlock | Bơm ctx vào 3 mức sâu của ResNet34 | Train | 5,51 triệu |
| 5 | Decoder U-Net + head | Phóng to về 512×512, cho ra logit từng pixel | Train | 3,15 triệu |

**Ý tưởng chính:** ResNet34 giỏi chi tiết cục bộ (biên, kết cấu) nhưng chỉ nhìn được vùng hẹp. Clay đã học từ hàng triệu ảnh vệ tinh và hiểu ngữ cảnh cảnh quan rộng. Mô hình lai lấy **đặc trưng CNN làm xương sống**, rồi dùng **ngữ cảnh Clay để điều chỉnh** ở các tầng sâu.

---

## 2. Đầu vào

```
x : B × 4 × 512 × 512
```

- **Tile 512 × 512 px**, tương đương ≈ 1,5 × 1,5 km ở GSD 3 m.
- **4 kênh theo thứ tự B, G, R, NIR**, đúng thứ tự band của PlanetScope.
- **Chuẩn hoá z-score theo từng nguồn dữ liệu**: với mỗi kênh, `x' = (x − μ)/σ`, trong đó μ và σ tính riêng cho từng nguồn (FloodPlanet, RiverScope, UrbanFlood).
- **Cả hai encoder nhận cùng một tensor `x`.** Clay không dùng bộ chuẩn hoá riêng lúc pretrain.

---

## 3. Encoder ResNet34

### 3.1. Định nghĩa các phép toán cơ bản

| Phép toán | Là gì | Tác dụng |
|---|---|---|
| **Conv k×k** (tích chập) | Trượt một nhân k×k trên ảnh. Tại mỗi vị trí, nhân từng phần tử với vùng ảnh bên dưới rồi cộng lại | Phát hiện mẫu cục bộ: cạnh, góc, kết cấu |
| **Stride s** | Mỗi lần trượt nhảy s ô | s = 2 làm H, W giảm một nửa |
| **BatchNorm (BN)** | Chuẩn hoá mỗi kênh về trung bình 0, phương sai 1 trong batch, rồi co giãn bằng γ, β học được | Train ổn định, hội tụ nhanh |
| **ReLU** | `ReLU(x) = max(0, x)` | Phi tuyến: giữ giá trị dương, cắt âm về 0 |
| **Maxpool** | Lấy giá trị lớn nhất trong mỗi cửa sổ | Thu nhỏ ảnh, giữ phản hồi mạnh nhất |

Công thức BatchNorm:

$$
\mathrm{BN}(x) = \gamma \cdot \frac{x - \mu_B}{\sqrt{\sigma_B^2 + \varepsilon}} + \beta
$$

**Chú thích ký hiệu:**

| Ký hiệu | Nghĩa |
|---|---|
| $x$ | Một giá trị của một kênh, tại một vị trí, của một ảnh |
| $\mu_B$ | Trung bình của kênh đó, tính trên cả batch và mọi vị trí |
| $\sigma_B^2$ | Phương sai của kênh đó, tính cùng cách |
| $\varepsilon$ | Số nhỏ ($10^{-5}$) tránh chia cho 0 |
| $\gamma$, $\beta$ | Hệ số co giãn và dịch **học được**, mỗi kênh một cặp |

Khi suy luận, $\mu_B$, $\sigma_B^2$ được thay bằng trung bình trượt đã lưu lúc train (chi tiết ở mục 5.4).

### 3.2. Khối cơ bản BasicBlock

![BasicBlock của ResNet](hinh/h03_basicblock.png)

ResNet34 được xây từ **BasicBlock**: hai lớp Conv 3×3, kèm một **đường tắt (residual / skip nội bộ)** cộng thẳng đầu vào vào đầu ra:

$$
y = \mathrm{ReLU}\big(x + F(x)\big), \qquad F(x) = \mathrm{BN}(W_2 * \mathrm{ReLU}(\mathrm{BN}(W_1 * x)))
$$

**Chú thích ký hiệu:**

| Ký hiệu | Nghĩa |
|---|---|
| $x$ | Đầu vào của khối (C × H × W) |
| $y$ | Đầu ra của khối |
| $F(x)$ | "Nhánh chính": phần khối phải học (phần dư, residual) |
| $W_1$, $W_2$ | Trọng số của hai lớp Conv 3×3 (học được), mỗi cái C × C × 3 × 3 |
| $*$ | Phép tích chập |
| $x + F(x)$ | Cộng từng phần tử: đường tắt mang x nguyên vẹn cộng vào kết quả nhánh chính |

**Vì sao cần đường tắt?** Ở mạng rất sâu, gradient bị yếu dần khi lan ngược qua nhiều lớp. Đường tắt cho gradient một "đường cao tốc" đi thẳng về các lớp đầu. Ngoài ra, khối chỉ cần học **phần chênh lệch** F(x) thay vì học lại toàn bộ.

Khi khối có stride 2 hoặc đổi số kênh, x và F(x) khác kích thước. Lúc đó đường tắt đi qua thêm `Conv1×1 stride 2 + BN` để khớp.

### 3.3. Hình dạng qua từng tầng

![ResNet34 qua từng tầng](hinh/h02_resnet34_tung_tang.png)

| Bước | Phép toán | Đầu ra | Tỉ lệ | Tên gọi |
|---|---|---|---|---|
| Vào | — | 4 × 512 × 512 | 1/1 | x (f₀) |
| Stem | Conv 7×7, s = 2, p = 3 → BN → ReLU | **64 × 256 × 256** | 1/2 | **f₁** |
| Maxpool | 3×3, s = 2, p = 1 | 64 × 128 × 128 | 1/4 | — |
| layer1 | 3 BasicBlock, 64 kênh | **64 × 128 × 128** | 1/4 | **f₂** |
| layer2 | 4 BasicBlock, khối đầu s = 2 | **128 × 64 × 64** | 1/8 | **f₃** |
| layer3 | 6 BasicBlock, khối đầu s = 2 | **256 × 32 × 32** | 1/16 | **f₄** |
| layer4 | 3 BasicBlock, khối đầu s = 2 | **512 × 16 × 16** | 1/32 | **f₅** |

Tổng số lớp có trọng số: 1 (stem) + (3 + 4 + 6 + 3) × 2 = 33, cộng lớp phân loại của bản gốc = 34. Lớp phân loại bị bỏ khi dùng làm encoder.

**Quy luật:** mỗi lần xuống một bậc, H và W chia 2, số kênh giữ nguyên hoặc nhân 2. Số kênh tăng để bù cho thông tin không gian bị mất: ô ít đi nhưng mỗi ô "biết nhiều hơn".

**Lớp đầu 4 kênh:** ResNet34 ImageNet nhận 3 kênh RGB. Kênh thứ 4 (NIR) được khởi tạo trọng số bằng trung bình có trọng số của trọng số RGB.

### 3.4. Mỗi mức mang thông tin gì?

| Mức | Thấy gì | Vai trò trong mô hình |
|---|---|---|
| f₁, f₂ | Cạnh, mép nước, kết cấu nhỏ | Skip giữ biên sắc nét |
| f₃ | Mảng vật thể (dòng sông, khu dân cư) | Ghép Clay |
| f₄, f₅ | Ngữ nghĩa thô, vùng rộng | Ghép Clay; f₅ là bottleneck |

---

## 4. Encoder Clay v1.5

### 4.1. Clay là gì?

**Clay v1.5** là một *foundation model* (mô hình nền tảng) cho ảnh quan sát Trái Đất, kiến trúc **Vision Transformer (ViT)**. Nó được pretrain tự giám sát trên lượng lớn ảnh từ nhiều cảm biến (Sentinel-2, Landsat, NAIP…). Trong đồ án, Clay được **đóng băng hoàn toàn**: không cập nhật trọng số, chạy trong `torch.no_grad()`. Nó chỉ đóng vai "chuyên gia đọc cảnh" có sẵn kiến thức.

**ViT khác CNN ở chỗ nào?**

- CNN nhìn qua cửa sổ nhỏ (3×3) và thu nhỏ ảnh dần.
- ViT **cắt ảnh thành các mảnh (patch) một lần duy nhất**, biến mỗi mảnh thành một **token** (một vector), rồi cho **mọi token "nói chuyện" với mọi token khác** qua self-attention. Kích thước được giữ nguyên qua tất cả các khối.

### 4.2. Các khái niệm trong Clay

| Khái niệm | Giải thích |
|---|---|
| **Patch** | Mảnh ảnh 8 × 8 px. Một ô 256 × 256 có 32 × 32 = 1024 patch |
| **Token** | Vector 1024 số đại diện cho một patch |
| **Nhúng patch động** (Dynamic Embedding, từ DOFA) | Thay vì một ma trận chiếu cố định, một mạng nhỏ **tự sinh trọng số tích chập từ bước sóng** của từng kênh. Vì vậy Clay nhận được ảnh từ bất kỳ cảm biến nào. Đồ án khai báo: B 0,490 · G 0,565 · R 0,665 · NIR 0,865 µm |
| **Mã hoá vị trí theo GSD** | Cộng vào mỗi token một vector sin–cos 2D cho biết vị trí của nó, có tần số nhân với GSD = 3 m. Nhờ vậy Clay hiểu khoảng cách thực địa. 8 chiều cho thời gian và toạ độ được truyền **bằng 0** |
| **Token CLS** | Một token thêm vào đầu chuỗi, dùng để tóm tắt cả ảnh. Đồ án bỏ nó đi khi lấy đặc trưng không gian |
| **LayerNorm (LN)** | Chuẩn hoá theo chiều đặc trưng của từng token |
| **MHSA** (Multi-Head Self-Attention) | Mỗi token tính độ liên quan với mọi token khác rồi lấy tổng có trọng số. Clay có 16 head × 64 chiều |
| **FFN** | Mạng 2 lớp cho từng token: 1024 → 4096 → 1024, GELU |

Công thức self-attention cho một head:

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right) V, \qquad d = 64
$$

với $Q = X W_Q$, $K = X W_K$, $V = X W_V$.

**Chú thích ký hiệu:**

| Ký hiệu | Nghĩa | Kích thước (1 ô, 1 head) |
|---|---|---|
| $X$ | Chuỗi token đầu vào (sau LayerNorm) | 1025 × 1024 |
| $W_Q, W_K, W_V$ | Ma trận chiếu (đã pretrain, đóng băng), không bias | 1024 × 64 |
| $Q$ (query) | "Tôi đang tìm gì?" của từng token | 1025 × 64 |
| $K$ (key) | "Tôi có gì để được tìm thấy?" của từng token | 1025 × 64 |
| $V$ (value) | "Nội dung tôi đưa ra nếu được chọn" | 1025 × 64 |
| $K^\top$ | Ma trận chuyển vị của K | 64 × 1025 |
| $QK^\top$ | Điểm tương đồng giữa mọi cặp token (tích vô hướng) | 1025 × 1025 |
| $d = 64$ | Số chiều mỗi head. Chia $\sqrt{d} = 8$ để điểm không quá lớn, tránh softmax bị "bão hoà" | |
| $\mathrm{softmax}$ | Theo từng hàng: $\mathrm{softmax}(a)_j = e^{a_j}/\sum_t e^{a_t}$, biến điểm thành trọng số dương, tổng = 1 | 1025 × 1025 |
| Kết quả | Mỗi token mới = tổng có trọng số các V | 1025 × 64 |

Hàng i của ma trận softmax cho biết token i "chú ý" bao nhiêu vào từng token khác. **Multi-head:** 16 head chạy song song, mỗi head 64 chiều; nối lại được 16 × 64 = 1024 chiều, rồi nhân thêm một ma trận chiếu ra $W_O$ (1024 × 1024).

Mỗi khối Transformer (kiểu pre-norm):

$$
x \leftarrow x + \mathrm{MHSA}\big(\mathrm{LN}(x)\big), \qquad x \leftarrow x + \mathrm{FFN}\big(\mathrm{LN}(x)\big)
$$

**Chú thích ký hiệu:**

| Ký hiệu | Nghĩa |
|---|---|
| $x$ | Chuỗi token (1025 × 1024) |
| $\leftarrow$ | "Gán lại": x mới bằng vế phải |
| $\mathrm{LN}$ | LayerNorm: với **mỗi token**, trừ trung bình và chia độ lệch chuẩn của 1024 số của chính nó, rồi nhân γ cộng β (khác BN ở chỗ không tính qua batch) |
| $\mathrm{MHSA}$ | Multi-head self-attention ở trên |
| $\mathrm{FFN}(t)$ | $W_2\,\mathrm{GELU}(W_1 t + b_1) + b_2$, với $W_1$: 1024 → 4096, $W_2$: 4096 → 1024, áp riêng cho từng token |
| $x + \dots$ | Kết nối dư, giống ResNet |
| Pre-norm | LN đặt **trước** MHSA/FFN (không phải sau) |

### 4.3. Hình dạng qua từng bước

![Luồng token trong Clay](hinh/h04_clay_token.png)

| Bước | Việc làm | Kích thước |
|---|---|---|
| 0 | Tile đầu vào | B × 4 × 512 × 512 |
| ① | Chia lưới 2 × 2 ô 256 × 256 (`rearrange`), coi mỗi ô là một ảnh riêng | **4B** × 4 × 256 × 256 |
| ② ③ | Nhúng patch động 8 × 8, stride 8 → mỗi ô thành 32 × 32 = 1024 token | 4B × 1024 × 1024 *(token × chiều)* |
| ③ | Cộng mã hoá vị trí, thêm token CLS | 4B × **1025** × 1024 |
| ④ | Qua 24 khối Transformer — **kích thước không đổi** | 4B × 1025 × 1024 |
| ⑤ | Lấy đầu ra khối **8, 16, 24** → LN cuối → bỏ CLS | 3 × [4B × 1024 × 1024] |
| ⑤ | Reshape 1024 token về lưới 32 × 32, ghép 4 ô về đúng vị trí | 3 × [**B × 1024 × 64 × 64**] |
| ⑤ | Nối kênh 3 tầng | **B × 3072 × 64 × 64** |

**Vì sao chia 4 ô?** Clay được pretrain với ảnh 256 × 256. Chi phí attention tăng theo bình phương số token, nên chạy cả tile 512 (4096 token) sẽ rất nặng.

**Vì sao đầu ra là 64 × 64?** Mỗi ô cho 32 × 32 token, 4 ô ghép lại thành 64 × 64. Tức Clay cho đặc trưng ở **tỉ lệ 1/8** (512 / 64 = 8), đúng bằng kích thước patch.

**Vì sao lấy 3 khối 8, 16, 24 thay vì chỉ khối cuối?**

| Khối | Mang thông tin |
|---|---|
| 8 (nông) | Phổ và vị trí cục bộ, gần với "pixel này có phải nước không" |
| 16 (giữa) | Trung gian |
| 24 (sâu) | Ngữ nghĩa cảnh: sông, đô thị, đồng ruộng ngập |

Phân đoạn cần cả hai đầu, nên lấy một khối ở mỗi phần ba độ sâu (giống cách UPerNet/ViTDet lấy đặc trưng đa tầng từ ViT).

**Lưu ý giới hạn:** self-attention chỉ chạy *trong từng ô* 256 × 256 px (≈ 768 × 768 m). Bốn ô không trao đổi thông tin bên trong Clay; chúng chỉ được trộn sau đó, qua FuseBlock và decoder.

---

## 5. Bản đồ ngữ cảnh ctx

### 5.0. Bài toán cần giải

Sau mục 4, Clay cho ra ba tensor:

$$
z_8,\ z_{16},\ z_{24} \in \mathbb{R}^{B \times 1024 \times 64 \times 64}
$$

**Chú thích ký hiệu:**

| Ký hiệu | Nghĩa |
|---|---|
| $z_8$ | Đặc trưng lấy ở **đầu ra khối Transformer thứ 8** của Clay (chỉ số 7 trong code, vì Python đếm từ 0), đã qua LayerNorm cuối và bỏ token CLS |
| $z_{16}$, $z_{24}$ | Tương tự, ở khối 16 và khối 24 (khối cuối cùng) |
| $\mathbb{R}^{B\times 1024\times 64\times 64}$ | "Tập các tensor số thực có 4 chiều kích thước B, 1024, 64, 64" |
| B | Số tile trong batch |
| 1024 | Số chiều của một token Clay (mỗi vị trí có 1024 số) |
| 64 × 64 | Lưới vị trí. Mỗi vị trí ứng với một patch 8 × 8 px của tile 512 × 512 |

Ta muốn đưa thông tin này vào ResNet34, nhưng **không thể ghép thẳng** vì ba lý do:

1. **Quá nhiều kênh.** Ba tensor cộng lại là 3072 kênh, trong khi f₃ của ResNet34 chỉ có 128 kênh. Ghép thẳng thì ngữ cảnh "át" đặc trưng CNN, và các lớp conv phía sau sẽ phình to.
2. **Thang đo khác nhau.** Giá trị trong z₈, z₁₆, z₂₄ có trung bình và độ lớn khác nhau, và khác hẳn đặc trưng CNN (CNN sau ReLU thì toàn ≥ 0).
3. **Clay đóng băng.** Ta không chỉnh được Clay, nên cần **một lớp học được nằm giữa** để "phiên dịch" ngôn ngữ của Clay sang ngôn ngữ mà ResNet hiểu.

Lớp phiên dịch đó là khối **`clay_proj`**, và đầu ra của nó gọi là **ctx** (context map, bản đồ ngữ cảnh).

### 5.1. Bước A — Ghép token thành bản đồ 64 × 64

Đầu ra của mỗi khối Clay là một **chuỗi token**, chưa phải ảnh. Sau khi bỏ CLS, mỗi ô 256 × 256 còn 1024 token, đánh số $n = 0, 1, \dots, 1023$. Token thứ n được đặt về hàng r, cột c trong lưới 32 × 32 của ô:

$$
r = \left\lfloor \frac{n}{32} \right\rfloor, \qquad c = n \bmod 32
$$

Ô thứ q (q = 0, 1, 2, 3, theo thứ tự trên-trái, trên-phải, dưới-trái, dưới-phải) nằm ở hàng ô $q_r = \lfloor q/2 \rfloor$, cột ô $q_c = q \bmod 2$. Vị trí cuối cùng trên lưới 64 × 64 là:

$$
z_\ell\big[b,\ :,\ 32\,q_r + r,\ 32\,q_c + c\big] = \text{token}_{\ell}(b, q, n)
$$

**Chú thích ký hiệu:**

| Ký hiệu | Nghĩa |
|---|---|
| $n$ | Số thứ tự token trong một ô (0 đến 1023) |
| $\lfloor \cdot \rfloor$ | Phép làm tròn xuống (lấy phần nguyên) |
| $n \bmod 32$ | Phần dư khi chia n cho 32 |
| $r, c$ | Hàng, cột của token trong lưới 32 × 32 của một ô |
| $q$, $q_r$, $q_c$ | Số thứ tự ô (0–3), hàng ô (0/1), cột ô (0/1) |
| $\ell$ | Khối Transformer được lấy: 8, 16 hoặc 24 |
| $b$ | Chỉ số tile trong batch |
| $:$ | "Lấy tất cả" theo chiều kênh (1024 số của token) |
| $\text{token}_\ell(b,q,n)$ | Vector 1024 số của token n, ô q, tile b, tại khối ℓ |

Ví dụ: token n = 33 của ô q = 3 (dưới-phải) có r = 1, c = 1, nên nằm ở vị trí (32 + 1, 32 + 1) = **(33, 33)** trên lưới 64 × 64.

### 5.2. Bước B — Nối kênh ba tầng

$$
Z = [\,z_8;\ z_{16};\ z_{24}\,] \in \mathbb{R}^{B\times 3072\times 64\times 64}
$$

**Chú thích:** dấu $[\,\cdot\,;\,\cdot\,]$ là **nối theo chiều kênh** (`torch.cat(..., dim=1)`): đặt các tensor chồng lên nhau theo chiều sâu, không cộng. Kênh 1–1024 của Z là z₈, kênh 1025–2048 là z₁₆, kênh 2049–3072 là z₂₄. Phép này không có tham số.

Tại mỗi vị trí (i, j), $Z_b(i,j)$ là một vector 3072 số: 1024 số "góc nhìn nông", 1024 số "góc nhìn giữa", 1024 số "góc nhìn sâu" của Clay về đúng patch đó.

### 5.3. Bước C — Conv 1×1: nén 3072 → 256 kênh

![Conv 1×1 tại từng vị trí](hinh/h10_conv1x1_tung_pixel.png)

**Công thức tại một vị trí:**

$$
a_{b,k}(i,j) = \sum_{m=1}^{3072} W_p[k, m]\cdot Z_{b,m}(i,j), \qquad k = 1,\dots,256
$$

Viết gọn dạng ma trận: $a_b(i,j) = W_p\, Z_b(i,j)$.

**Chú thích ký hiệu:**

| Ký hiệu | Nghĩa | Kích thước |
|---|---|---|
| $Z_{b,m}(i,j)$ | Giá trị kênh m của Z, tile b, tại vị trí (i, j) | 1 số |
| $W_p$ | Ma trận trọng số **học được** của Conv 1×1 (p = projection, phép chiếu) | 256 × 3072 |
| $W_p[k,m]$ | Trọng số nối kênh vào m với kênh ra k | 1 số |
| $\sum_{m=1}^{3072}$ | Cộng dồn qua cả 3072 kênh vào | |
| $a_{b,k}(i,j)$ | Kênh ra thứ k tại (i, j), **trước** BN | 1 số |
| $k$ | Chỉ số kênh ra (1 đến 256) | |

**Hiểu thế nào?**

- Mỗi kênh ra k là một **tổ hợp tuyến tính có trọng số** của 3072 đặc trưng Clay. Có thể hình dung mỗi kênh là một "câu hỏi" mà mạng tự học, ví dụ "vùng này có giống đồng bằng ngập không?". Hàng k của $W_p$ chính là cách đặt câu hỏi đó.
- Nhân 1 × 1 nên phép này **không nhìn sang hàng xóm**: chỉ trộn kênh tại chỗ. Mọi vị trí dùng **chung một** $W_p$.
- Khi viết trong toàn bộ tensor: $a = W_p * Z$, với dấu $*$ là tích chập (ở đây nhân 1 × 1 nên chính là nhân ma trận tại từng vị trí).

**Số tham số:** $256 \times 3072 = 786\,432$.

**Vì sao không có bias?** Nếu có bias $b_k$ thì $a_k + b_k$ đi vào BN, mà BN lại trừ trung bình theo kênh, nên $b_k$ bị triệt tiêu:

$$
\mathrm{BN}(a_k + b_k) = \gamma_k\frac{(a_k + b_k) - (\mu_k + b_k)}{\sqrt{\sigma_k^2+\varepsilon}} + \beta_k = \mathrm{BN}(a_k)
$$

Bias là thừa; vai trò "dịch" đã có $\beta_k$ của BN đảm nhận.

### 5.4. Bước D — BatchNorm2d(256)

**Bước D.1: tính thống kê theo từng kênh k** trên cả batch và mọi vị trí:

$$
\mu_k = \frac{1}{B\cdot 64\cdot 64}\sum_{b=1}^{B}\sum_{i=1}^{64}\sum_{j=1}^{64} a_{b,k}(i,j), \qquad
\sigma_k^2 = \frac{1}{B\cdot 64\cdot 64}\sum_{b,i,j}\big(a_{b,k}(i,j)-\mu_k\big)^2
$$

**Bước D.2: chuẩn hoá rồi co giãn, dịch:**

$$
\hat a_{b,k}(i,j) = \frac{a_{b,k}(i,j)-\mu_k}{\sqrt{\sigma_k^2+\varepsilon}}, \qquad
y_{b,k}(i,j) = \gamma_k\,\hat a_{b,k}(i,j) + \beta_k
$$

**Chú thích ký hiệu:**

| Ký hiệu | Nghĩa |
|---|---|
| $\mu_k$ | Trung bình của kênh k (đọc là "muy") |
| $\sigma_k^2$ | Phương sai của kênh k (đọc là "xích-ma bình phương"); $\sigma_k$ là độ lệch chuẩn |
| $B\cdot 64\cdot 64$ | Tổng số giá trị của kênh k trong batch |
| $\varepsilon$ | Số rất nhỏ (mặc định $10^{-5}$) để tránh chia cho 0 |
| $\hat a$ | Giá trị đã chuẩn hoá: trung bình 0, phương sai 1 |
| $\gamma_k$ | Hệ số co giãn **học được** của kênh k (đọc là "gam-ma"), khởi tạo 1 |
| $\beta_k$ | Hệ số dịch **học được** của kênh k (đọc là "bê-ta"), khởi tạo 0 |
| $y_{b,k}(i,j)$ | Đầu ra BN |

**Khi train và khi suy luận:**

- **Khi train:** dùng $\mu_k, \sigma_k^2$ tính ngay trên batch hiện tại, đồng thời cập nhật trung bình trượt: $\mu^{run}_k \leftarrow 0{,}9\,\mu^{run}_k + 0{,}1\,\mu_k$ (tương tự cho phương sai). Hệ số 0,1 là `momentum` mặc định của PyTorch.
- **Khi suy luận:** dùng $\mu^{run}_k$ và $\sigma^{2,run}_k$ đã lưu, nên kết quả không phụ thuộc vào ảnh nào nằm chung batch.

**Số tham số học được:** $\gamma$ và $\beta$, mỗi cái 256 số, tổng 512. ($\mu^{run}, \sigma^{2,run}$ là bộ đệm, không học bằng gradient.)

**Vì sao cần BN ở đây?** z₈, z₁₆, z₂₄ có thang đo khác nhau. Sau khi trộn qua $W_p$, mỗi kênh có thể có trung bình và độ lớn tuỳ ý. BN đưa từng kênh về quanh 0 với độ lớn cỡ 1, rồi để mạng tự chọn thang đo phù hợp qua $\gamma, \beta$. Nhờ vậy ctx có thang đo "dễ chịu" với FuseBlock phía sau.

### 5.5. Bước E — GELU

$$
\mathrm{ctx}_{b,k}(i,j) = \mathrm{GELU}\big(y_{b,k}(i,j)\big), \qquad
\mathrm{GELU}(x) = x\cdot\Phi(x), \qquad \Phi(x) = \tfrac{1}{2}\Big[1 + \mathrm{erf}\big(\tfrac{x}{\sqrt 2}\big)\Big]
$$

**Chú thích ký hiệu:**

| Ký hiệu | Nghĩa |
|---|---|
| $\Phi(x)$ | Hàm phân phối tích luỹ của phân phối chuẩn N(0, 1): xác suất một biến chuẩn ≤ x. Giá trị trong (0, 1) |
| $\mathrm{erf}$ | Hàm sai số (error function), dùng để tính $\Phi$ |
| $x\cdot\Phi(x)$ | Giữ lại x theo "mức độ" x lớn hơn phần lớn các giá trị chuẩn |

**Bảng giá trị để hình dung:**

| x | −3 | −1 | −0,75 | 0 | 1 | 2 |
|---|---|---|---|---|---|---|
| Φ(x) | 0,001 | 0,159 | 0,227 | 0,5 | 0,841 | 0,977 |
| GELU(x) | −0,004 | −0,159 | **−0,170** (nhỏ nhất) | 0 | 0,841 | 1,954 |

So với ReLU (cắt cứng về 0), GELU mượt hơn và cho phép một chút giá trị âm. Clay dùng GELU bên trong, nên dùng GELU ở đây giữ cho "phong cách" đặc trưng nhất quán.

### 5.6. Công thức gộp và ý nghĩa của ctx

Gộp bước B–E:

$$
\boxed{\ \mathrm{ctx} = \mathrm{GELU}\Big(\mathrm{BN}\big(W_p * [\,z_8;\ z_{16};\ z_{24}\,]\big)\Big) \in \mathbb{R}^{B\times 256\times 64\times 64}\ }
$$

Viết tại một vị trí, cho kênh k:

$$
\mathrm{ctx}_{b,k}(i,j) = \mathrm{GELU}\!\left(\gamma_k\,\frac{\sum_{m=1}^{3072}W_p[k,m]\,Z_{b,m}(i,j) - \mu_k}{\sqrt{\sigma_k^2+\varepsilon}} + \beta_k\right)
$$

**ctx mang gì?**

- **Hình dạng:** 256 kênh × lưới 64 × 64, tỉ lệ **1/8** của tile.
- **Một "pixel" của ctx:** vector 256 số, phủ 8 × 8 px gốc (≈ 24 × 24 m ở GSD 3 m).
- **Nội dung:** không phải màu, không phải xác suất. Đó là 256 "câu trả lời" mà mạng tự học, tóm tắt điều Clay hiểu về patch đó **trong ngữ cảnh cả ô 256 × 256 px** (≈ 768 × 768 m), nhờ self-attention.
- **Miền giá trị:** sau GELU, mỗi giá trị ≥ −0,17, thường nằm quanh 0 đến vài đơn vị.

**Tổng tham số `clay_proj`:** $786\,432 + 512 = 786\,944 \approx$ **0,79 triệu**.

### 5.7. Ví dụ số (thu nhỏ)

Để dễ tính tay, giả sử chỉ có **4 kênh vào** (thay cho 3072) và **2 kênh ra** (thay cho 256).

**Đầu vào tại một vị trí:** $Z(i,j) = [\,0{,}5;\ -1{,}0;\ 2{,}0;\ 0{,}3\,]$

**Trọng số:**

$$
W_p = \begin{bmatrix} 0{,}2 & 0{,}1 & 0{,}3 & -0{,}5 \\ -0{,}4 & 0{,}2 & 0{,}1 & 0{,}6 \end{bmatrix}
$$

**Conv 1×1:**

- $a_1 = 0{,}2(0{,}5) + 0{,}1(-1) + 0{,}3(2) - 0{,}5(0{,}3) = 0{,}1 - 0{,}1 + 0{,}6 - 0{,}15 = 0{,}45$
- $a_2 = -0{,}4(0{,}5) + 0{,}2(-1) + 0{,}1(2) + 0{,}6(0{,}3) = -0{,}2 - 0{,}2 + 0{,}2 + 0{,}18 = -0{,}02$

**BN** (giả sử thống kê của batch là $\mu = (0{,}05;\ 0{,}30)$, $\sigma^2 = (0{,}16;\ 0{,}04)$, $\gamma = 1$, $\beta = 0$, bỏ qua ε):

- $\hat a_1 = (0{,}45 - 0{,}05)/\sqrt{0{,}16} = 0{,}40/0{,}4 = 1{,}0$
- $\hat a_2 = (-0{,}02 - 0{,}30)/\sqrt{0{,}04} = -0{,}32/0{,}2 = -1{,}6$

**GELU:**

- $\mathrm{ctx}_1 = 1{,}0 \cdot \Phi(1{,}0) = 0{,}841$
- $\mathrm{ctx}_2 = -1{,}6 \cdot \Phi(-1{,}6) = -1{,}6 \cdot 0{,}055 \approx -0{,}088$

**Kết quả:** ctx tại vị trí này là $[\,0{,}841;\ -0{,}088\,]$. Kênh 1 "bật" mạnh, kênh 2 gần như tắt.

### 5.8. Điều chuẩn ctx khi train

![Hai lớp dropout trên ctx](hinh/h13_dropout_ctx.png)

Hai phép dropout áp **liên tiếp** lên ctx, **chỉ khi train** (`model.train()`). Khi suy luận (`model.eval()`), cả hai là phép đồng nhất (giữ nguyên ctx).

**(1) Dropout2d theo kênh, $p_c = 0{,}1$:**

$$
\mathrm{ctx}_{b,k} \leftarrow \frac{r_{b,k}}{1-p_c}\,\mathrm{ctx}_{b,k}, \qquad r_{b,k}\sim\mathrm{Bernoulli}(1-p_c)
$$

**(2) Context dropout theo mẫu, $p_s = 0{,}3$:**

$$
\mathrm{ctx}_{b} \leftarrow \frac{m_{b}}{1-p_s}\,\mathrm{ctx}_{b}, \qquad m_{b}\sim\mathrm{Bernoulli}(1-p_s)
$$

**Chú thích ký hiệu:**

| Ký hiệu | Nghĩa |
|---|---|
| $\mathrm{ctx}_{b,k}$ | **Toàn bộ** bản đồ 64 × 64 của kênh k, tile b |
| $\mathrm{ctx}_{b}$ | Toàn bộ ctx (256 × 64 × 64) của tile b |
| $r_{b,k}$ | Số ngẫu nhiên 0 hoặc 1, bằng 1 với xác suất 0,9. Rút riêng cho từng cặp (b, k) |
| $m_b$ | Số ngẫu nhiên 0 hoặc 1, bằng 1 với xác suất 0,7. Rút riêng cho từng tile |
| $\mathrm{Bernoulli}(q)$ | Phân phối "tung đồng xu lệch": ra 1 với xác suất q, ra 0 với xác suất 1 − q |
| $1/(1-p)$ | Hệ số bù (inverted dropout) |

**Vì sao cần hệ số bù $1/(1-p)$?** Lấy kỳ vọng: $\mathbb{E}[r/(1-p)] = (1-p)/(1-p) = 1$. Vậy **trung bình** ctx sau dropout bằng ctx gốc. Khi suy luận không dropout, ctx có đúng thang đo mà mạng đã quen lúc train.

**Hệ quả kết hợp:** một kênh của một tile sống sót với xác suất $0{,}9 \times 0{,}7 = 0{,}63$, và khi sống thì được nhân $1/0{,}63 \approx 1{,}59$.

**Mục đích của từng lớp:**

- **Dropout2d:** không cho mạng phụ thuộc vào vài kênh ctx đơn lẻ. Mạng phải phân tán thông tin ra nhiều kênh.
- **Context dropout:** khoảng 30% tile trong mỗi batch train **hoàn toàn không có Clay** (ctx = 0). Ở các tile đó, FuseBlock chỉ còn thấy f. Như vậy ResNet34 buộc phải tự phân đoạn tốt; Clay chỉ đóng vai "bổ sung", không phải "chỗ dựa". Điều này quan trọng vì Clay đóng băng và chưa từng thấy ảnh 8-bit đã giãn màu của FloodPlanet, nên ngữ cảnh của nó có thể kém tin cậy ở một số ảnh.

---

## 6. FuseBlock

### 6.0. FuseBlock là gì, nằm ở đâu, làm gì?

**FuseBlock** (khối ghép ngữ cảnh có điều kiện) là một module nhỏ, học được, có nhiệm vụ:

- **Nhận vào:** đặc trưng CNN $f_k$ của một tầng ResNet34, và bản đồ ngữ cảnh ctx.
- **Trả ra:** $f'_k$ có **đúng cùng kích thước** với $f_k$, nhưng đã được hiệu chỉnh theo ngữ cảnh Clay.

Có **3 FuseBlock riêng biệt** (không dùng chung trọng số), đặt sau layer2, layer3, layer4 của ResNet34:

| FuseBlock | Nhận | Trả | Đi tiếp vào |
|---|---|---|---|
| Fuse₃ | $f_3$: 128 × 64 × 64 | $f'_3$: 128 × 64 × 64 | Skip sang D2 |
| Fuse₄ | $f_4$: 256 × 32 × 32 | $f'_4$: 256 × 32 × 32 | Skip sang D1 |
| Fuse₅ | $f_5$: 512 × 16 × 16 | $f'_5$: 512 × 16 × 16 | Bottleneck, vào D1 |

**Lưu ý quan trọng:** FuseBlock ghép vào **đặc trưng encoder**, không ghép vào decoder. Decoder chỉ nhận lại $f'_3, f'_4, f'_5$ qua skip và bottleneck, như một U-Net bình thường. Vì vậy decoder không cần sửa gì.

![Cấu trúc FuseBlock](hinh/h06_fuseblock.png)

Từ đây, viết gọn $f$ thay cho $f_k$, với $f\in\mathbb{R}^{B\times C_f\times h\times w}$:

| Ký hiệu | Nghĩa | Fuse₃ | Fuse₄ | Fuse₅ |
|---|---|---|---|---|
| $C_f$ | Số kênh của f | 128 | 256 | 512 |
| $h \times w$ | Kích thước không gian của f | 64 × 64 | 32 × 32 | 16 × 16 |

### 6.1. Bước 1 — Nội suy ctx về kích thước của f

$$
\tilde c = \mathrm{Interp}_{\text{bilinear}}\big(\mathrm{ctx};\ h\times w\big) \in \mathbb{R}^{B\times 256\times h\times w}
$$

**Chú thích:** $\tilde c$ (đọc là "c ngã") là ctx đã đổi kích thước. Phép nội suy **không có tham số**, làm riêng cho từng kênh.

**Nội suy song tuyến (bilinear) tính thế nào?** Với mỗi ô đích (i, j) trong lưới h × w, tìm toạ độ tương ứng (thường không nguyên) trên lưới nguồn 64 × 64 (giả sử dùng mặc định `align_corners=False` của PyTorch):

$$
u = \Big(i + \tfrac12\Big)\frac{64}{h} - \tfrac12, \qquad v = \Big(j + \tfrac12\Big)\frac{64}{w} - \tfrac12
$$

Đặt $i_0 = \lfloor u\rfloor$, $j_0 = \lfloor v\rfloor$, $\alpha = u - i_0$, $\beta = v - j_0$. Khi đó:

$$
\tilde c(i,j) = (1-\alpha)(1-\beta)\,c(i_0,j_0) + (1-\alpha)\beta\,c(i_0,j_0{+}1) + \alpha(1-\beta)\,c(i_0{+}1,j_0) + \alpha\beta\,c(i_0{+}1,j_0{+}1)
$$

| Ký hiệu | Nghĩa |
|---|---|
| $(i, j)$ | Hàng, cột của ô đích (đánh số từ 0) |
| $u, v$ | Toạ độ tương ứng trên lưới ctx 64 × 64 (số thực) |
| $i_0, j_0$ | Ô nguồn gần nhất phía trên-trái |
| $\alpha, \beta$ | Phần lẻ của u, v: khoảng cách tới ô trên-trái, trong [0, 1). (β ở đây khác β của BN) |
| $c(\cdot,\cdot)$ | Giá trị ctx (một kênh) tại ô nguồn |
| 4 hệ số $(1-\alpha)(1-\beta)$… | Trọng số của 4 ô lân cận; ô càng gần thì trọng số càng lớn; tổng 4 trọng số = 1 |

![Nội suy ctx tại ba tầng](hinh/h11_noi_suy_bilinear.png)

**Áp vào ba tầng:**

| Tầng | h | u | Kết quả |
|---|---|---|---|
| 1/8 | 64 | $u = i$, α = 0 | $\tilde c = \mathrm{ctx}$, **chép nguyên** |
| 1/16 | 32 | $u = 2i + 0{,}5$, α = 0,5 | Mỗi ô = **trung bình khối 2 × 2** của ctx |
| 1/32 | 16 | $u = 4i + 1{,}5$, α = 0,5 | Mỗi ô = trung bình **2 × 2 ở giữa** của khối 4 × 4 |

Ở tầng 1/32, mỗi ô đích đại diện cho 4 × 4 = 16 ô ctx, nhưng bilinear chỉ đọc 4 ô ở giữa; **12 ô còn lại bị bỏ qua** (vì không bật `antialias`). Đây là một hạn chế nhỏ, nên ghi trung thực trong báo cáo.

### 6.2. Bước 2 — Nối kênh

$$
u = [\,f;\ \tilde c\,] \in \mathbb{R}^{B\times(C_f+256)\times h\times w}
$$

Kênh 1 đến $C_f$ của u là f; kênh $C_f + 1$ đến $C_f + 256$ là $\tilde c$. Không có tham số. Đến đây, tại mỗi vị trí (i, j), ta có một vector chứa **cả** "CNN thấy gì" **lẫn** "Clay nói gì" về cùng một chỗ.

| Tầng | Số kênh của u |
|---|---|
| 1/8 | 128 + 256 = **384** |
| 1/16 | 256 + 256 = **512** |
| 1/32 | 512 + 256 = **768** |

### 6.3. Bước 3 — Conv 3×3 + BN + ReLU: trộn CNN với ngữ cảnh

**Công thức Conv 3×3 tại một vị trí:**

$$
s_{b,o}(i,j) = \sum_{m=1}^{C_f+256}\ \sum_{\delta_i=-1}^{1}\ \sum_{\delta_j=-1}^{1} W_3[o, m, \delta_i, \delta_j]\cdot u_{b,m}(i+\delta_i,\ j+\delta_j), \qquad o = 1,\dots,C_f
$$

**Chú thích ký hiệu:**

| Ký hiệu | Nghĩa | Kích thước |
|---|---|---|
| $W_3$ | Trọng số **học được** của Conv 3×3 | $C_f\times(C_f+256)\times 3\times 3$ |
| $o$ | Chỉ số kênh ra (1 đến $C_f$) | |
| $m$ | Chỉ số kênh vào (1 đến $C_f+256$) | |
| $\delta_i, \delta_j$ | Độ lệch hàng, cột trong cửa sổ 3 × 3: −1, 0, +1 | |
| $u_{b,m}(i+\delta_i, j+\delta_j)$ | Giá trị kênh m tại ô lân cận. Ô nằm ngoài biên coi bằng 0 (padding = 1) | |
| $s_{b,o}(i,j)$ | Kết quả conv, kênh o, trước BN | 1 số |

Padding = 1 giữ nguyên kích thước h × w. Không có bias (lý do giống mục 5.3: BN ngay sau).

**Chỗ "kết hợp" thực sự nằm ở đây.** Tách $W_3$ thành hai phần theo chiều kênh vào:

$$
W_3 = [\,A \mid B\,], \qquad A\in\mathbb{R}^{C_f\times C_f\times 3\times 3},\quad B\in\mathbb{R}^{C_f\times 256\times 3\times 3}
$$

Khi đó (vì tổng theo m tách được thành hai đoạn):

$$
\boxed{\ s = A * f\ +\ B * \tilde c\ }
$$

![Conv 3×3 trên phần nối = A*f + B*c̃](hinh/h12_conv3x3_tach_A_B.png)

| Phần | Ý nghĩa |
|---|---|
| $A * f$ | "Bằng chứng" từ CNN trong lân cận 3 × 3: biên, kết cấu, phổ cục bộ |
| $B * \tilde c$ | "Bằng chứng" từ ngữ cảnh Clay trong lân cận 3 × 3 |
| $s$ | Tổng hai bằng chứng, cho từng kênh ra o |

Cửa sổ 3 × 3 cho phép ngữ cảnh của các ô bên cạnh ảnh hưởng tới ô giữa, và cũng giúp làm mờ bớt đường nối giữa 4 ô của Clay.

**Tiếp theo là BN và ReLU:**

$$
h = \mathrm{ReLU}\big(\mathrm{BN}(s)\big), \qquad \mathrm{ReLU}(x) = \max(0, x)
$$

BN ở đây có cùng công thức như mục 5.4, với $C_f$ kênh (tham số $\gamma, \beta$ riêng). Ký hiệu $h \in \mathbb{R}^{B\times C_f\times h\times w}$ là đặc trưng trung gian ("hidden"). *(Chữ h in nghiêng chỉ tensor; h trong "h × w" chỉ chiều cao, hai thứ khác nhau.)*

**Vì sao ReLU tạo ra "có điều kiện"?** Nếu không có ReLU, toàn bộ khối là tuyến tính, và đóng góp của ctx luôn là một lượng cố định $B * \tilde c$, cộng vào bất kể f là gì. Có ReLU, một kênh o chỉ "mở" khi $A*f + B*\tilde c$ (sau BN) **vượt 0**. Do đó:

- Cùng một ctx, nhưng nếu f đã có bằng chứng ngược chiều rất mạnh thì tổng vẫn âm, kênh đóng lại, và ctx không tác động.
- Cùng một f mơ hồ, thì ctx quyết định kênh nào mở.

Nói cách khác, **tác động của ctx phụ thuộc vào f tại đúng vị trí đó**. Đây là nghĩa của chữ "có điều kiện" (conditional).

### 6.4. Bước 4 — Conv 1×1 khởi tạo bằng 0: tạo lượng hiệu chỉnh Δf

$$
\Delta f_{b,o}(i,j) = \sum_{m=1}^{C_f} W_o[o,m]\cdot h_{b,m}(i,j) + b_o[o], \qquad o = 1,\dots,C_f
$$

**Chú thích ký hiệu:**

| Ký hiệu | Nghĩa | Kích thước |
|---|---|---|
| $W_o$ | Trọng số **học được** của Conv 1×1 đầu ra (o = output) | $C_f\times C_f$ |
| $b_o$ | Bias **học được** (lớp này có bias vì không có BN sau) | $C_f$ |
| $\Delta f$ | "Lượng hiệu chỉnh" sẽ cộng vào f (Δ đọc là "đen-ta", nghĩa là "độ thay đổi") | $C_f\times h\times w$ |

**Khởi tạo:** $W_o = 0$ và $b_o = 0$ (`nn.init.zeros_`). Hệ quả: lúc bắt đầu train, $\Delta f = 0$ ở mọi nơi.

Lớp này có hai việc: (1) chọn và trộn các kênh trung gian h thành "hướng sửa" trong không gian kênh của f; (2) đóng vai **"van" điều chỉnh độ lớn**, mở từ 0 dần lên.

### 6.5. Bước 5 — Kết nối dư

$$
f' = f + \Delta f
$$

f' có đúng hình dạng $C_f\times h\times w$ như f. Đường cộng thẳng f bảo đảm thông tin CNN gốc **luôn được giữ nguyên**; FuseBlock chỉ "cộng thêm" chứ không thay thế. Gradient cũng đi thẳng qua đường này về ResNet34 ($\partial f'/\partial f$ chứa ma trận đơn vị).

### 6.6. Công thức FuseBlock đầy đủ

$$
\boxed{\ f' = f + W_o * \mathrm{ReLU}\Big(\mathrm{BN}\big(W_3 * [\,f;\ \mathrm{Interp}(\mathrm{ctx})\,]\big)\Big) + b_o\ }
$$

Viết tại một vị trí, kênh o, dùng dạng tách A, B:

$$
f'_o(i,j) = f_o(i,j) + \sum_{m=1}^{C_f} W_o[o,m]\cdot \mathrm{ReLU}\!\left(\gamma_m\frac{(A*f + B*\tilde c)_m(i,j) - \mu_m}{\sqrt{\sigma_m^2+\varepsilon}} + \beta_m\right) + b_o[o]
$$

**Bảng tổng hợp toàn bộ ký hiệu trong FuseBlock:**

| Ký hiệu | Loại | Nghĩa |
|---|---|---|
| $f$ | Đầu vào | Đặc trưng ResNet34 tại tầng đang xét ($C_f\times h\times w$) |
| $\mathrm{ctx}$ | Đầu vào | Bản đồ ngữ cảnh Clay (256 × 64 × 64), dùng chung 3 tầng |
| $\mathrm{Interp}$ | Phép toán | Nội suy bilinear về h × w (không tham số) |
| $\tilde c$ | Trung gian | ctx đã nội suy (256 × h × w) |
| $[\,\cdot\,;\,\cdot\,]$ | Phép toán | Nối kênh (không tham số) |
| $W_3 = [A\mid B]$ | **Học được** | Conv 3×3, $(C_f+256)\to C_f$, không bias |
| $A$, $B$ | Phần của $W_3$ | Phần áp lên f, phần áp lên $\tilde c$ |
| $*$ | Phép toán | Tích chập |
| $\mu, \sigma^2$ | Thống kê | Trung bình, phương sai theo kênh (batch khi train, trung bình trượt khi suy luận) |
| $\gamma, \beta$ | **Học được** | Co giãn, dịch của BN ($C_f$ mỗi loại) |
| $\varepsilon$ | Hằng số | $10^{-5}$ |
| $\mathrm{ReLU}$ | Hàm | $\max(0,x)$ |
| $h$ | Trung gian | Đặc trưng ẩn ($C_f\times h\times w$) |
| $W_o$, $b_o$ | **Học được** | Conv 1×1 $C_f\to C_f$, **khởi tạo 0** |
| $\Delta f$ | Trung gian | Lượng hiệu chỉnh |
| $f'$ | Đầu ra | Đặc trưng đã ghép ngữ cảnh ($C_f\times h\times w$) |

### 6.7. Đếm tham số từng FuseBlock

| Thành phần | Công thức | Fuse₃ ($C_f$=128) | Fuse₄ (256) | Fuse₅ (512) |
|---|---|---|---|---|
| $W_3$ | $C_f(C_f+256)\cdot 9$ | 442 368 | 1 179 648 | 3 538 944 |
| BN ($\gamma,\beta$) | $2C_f$ | 256 | 512 | 1 024 |
| $W_o$ + $b_o$ | $C_f^2 + C_f$ | 16 512 | 65 792 | 262 656 |
| **Tổng** | | **459 136** | **1 245 952** | **3 802 624** |

Tổng 3 FuseBlock: **5 507 712 ≈ 5,51 triệu**. Hơn 2/3 nằm ở $W_3$ của Fuse₅.

### 6.8. Ví dụ số: cùng một pixel, hai ngữ cảnh

Thu nhỏ để tính tay: $C_f = 2$ kênh CNN, ctx chỉ 1 kênh, chỉ xét ô giữa của nhân 3 × 3 (coi các ô lân cận giống hệt), và coi BN là phép đồng nhất ($\gamma=1, \beta=0, \mu=0, \sigma=1$).

**Ý nghĩa giả định của các kênh:**

- $f_1$: "trông giống mặt nước"; $f_2$: "trông giống bóng/mái tối".
- ctx: $c = +1$ nghĩa là "đồng bằng ven sông", $c = -1$ nghĩa là "khu đô thị".

**Pixel đang xét:** một vệt tối mơ hồ, $f = [\,0{,}5;\ 0{,}5\,]$.

**Trọng số đã học** (giả định sau một thời gian train):

$$
A = \begin{bmatrix}0{,}8 & 0\\ 0 & 0{,}8\end{bmatrix},\quad
B = \begin{bmatrix}1{,}0\\ -1{,}0\end{bmatrix},\quad
W_o = \begin{bmatrix}0{,}5 & -0{,}5\\ -0{,}5 & 0{,}5\end{bmatrix},\quad b_o = 0
$$

**Trường hợp 1: ngữ cảnh "đồng bằng ven sông" (c = +1)**

- $s = A f + B c = [\,0{,}4 + 1;\ 0{,}4 - 1\,] = [\,1{,}4;\ -0{,}6\,]$
- $h = \mathrm{ReLU}(s) = [\,1{,}4;\ 0\,]$ (kênh 2 bị đóng)
- $\Delta f = W_o h = [\,0{,}7;\ -0{,}7\,]$
- $f' = f + \Delta f = [\,\mathbf{1{,}2};\ -0{,}2\,]$ → nghiêng hẳn về **nước**

**Trường hợp 2: ngữ cảnh "đô thị" (c = −1)**

- $s = [\,0{,}4 - 1;\ 0{,}4 + 1\,] = [\,-0{,}6;\ 1{,}4\,]$
- $h = [\,0;\ 1{,}4\,]$
- $\Delta f = [\,-0{,}7;\ 0{,}7\,]$
- $f' = [\,-0{,}2;\ \mathbf{1{,}2}\,]$ → nghiêng hẳn về **bóng/mái tối**

**Trường hợp 3: CNN đã chắc chắn là bóng, $f = [\,0;\ 2{,}0\,]$, dù ngữ cảnh là ven sông (c = +1)**

- $s = [\,0 + 1;\ 1{,}6 - 1\,] = [\,1{,}0;\ 0{,}6\,]$
- $h = [\,1{,}0;\ 0{,}6\,]$
- $\Delta f = [\,0{,}5 - 0{,}3;\ -0{,}5 + 0{,}3\,] = [\,0{,}2;\ -0{,}2\,]$
- $f' = [\,0{,}2;\ 1{,}8\,]$ → **vẫn là bóng**. Ngữ cảnh chỉ "kéo" nhẹ, không lật được bằng chứng CNN mạnh.

**Trường hợp 4: lúc mới khởi tạo ($W_o = 0$, $b_o = 0$)**

- Mọi trường hợp trên đều cho $\Delta f = 0$, nên $f' = f$. Mô hình hành xử y hệt ResNet34-UNet.

**Trường hợp 5: tile bị context dropout (ctx = 0)**

- $s = A f = [\,0{,}4;\ 0{,}4\,]$, $h = [\,0{,}4;\ 0{,}4\,]$, $\Delta f = [\,0;\ 0\,]$, nên $f' = f$. Khi không có Clay, FuseBlock gần như "đứng ngoài", và ResNet phải tự lo.

Ba trường hợp đầu cho thấy đúng tinh thần thiết kế: **ngữ cảnh giải quyết chỗ mơ hồ, nhưng không đè lên bằng chứng cục bộ rõ ràng.**

### 6.9. Khởi tạo bằng 0: gradient chạy thế nào?

Ký hiệu $L$ là hàm loss, $g = \partial L / \partial f'$ là gradient đi từ decoder về tới $f'$ (cùng kích thước với f).

**Gradient của từng phần:**

$$
\frac{\partial L}{\partial W_o[o,m]} = \sum_{b,i,j} g_{b,o}(i,j)\, h_{b,m}(i,j), \qquad
\frac{\partial L}{\partial b_o[o]} = \sum_{b,i,j} g_{b,o}(i,j)
$$

$$
\frac{\partial L}{\partial h_{b,m}(i,j)} = \sum_{o} W_o[o,m]\, g_{b,o}(i,j), \qquad
\frac{\partial L}{\partial f} = g + (\text{phần đi qua } W_3)
$$

**Chú thích:** $\partial L/\partial X$ là đạo hàm riêng của loss theo X: cho biết thay đổi X một chút thì loss thay đổi bao nhiêu. Tổng $\sum_{b,i,j}$ là cộng dồn qua mọi tile và mọi vị trí, vì $W_o$ dùng chung ở mọi vị trí.

**Bước 0** ($W_o = 0$):

- $\partial L/\partial W_o \neq 0$, vì h ≠ 0 (h là ReLU của dữ liệu thật) và g ≠ 0.
- $\partial L/\partial h = 0$ (vì nhân với $W_o = 0$), nên **$W_3$, BN của FuseBlock và `clay_proj` chưa nhận gradient**.
- $\partial L/\partial f = g$: ResNet34 vẫn nhận gradient bình thường qua đường dư.

**Từ bước 1:** sau một lần cập nhật, $W_o$ khác 0, nên gradient bắt đầu chảy ngược vào $W_3$ và `clay_proj`. Lượng đóng góp của Clay tăng dần từ 0, và chỉ tăng nếu điều đó giúp giảm loss.

**Vì sao thiết kế như vậy?** ResNet34 đã có đặc trưng ImageNet tốt. Nếu FuseBlock khởi tạo ngẫu nhiên, ngay bước đầu $\Delta f$ sẽ là nhiễu lớn cộng vào f, làm hỏng đặc trưng đã học và train không ổn định. Zero-init giúp mô hình **bắt đầu từ một điểm an toàn đã biết** (ResNet34-UNet) rồi mới thêm Clay vào. Kỹ thuật này giống *zero convolution* trong ControlNet (Zhang và cộng sự, 2023).

**Vì sao không khởi tạo $W_3$ bằng 0 luôn?** Nếu $W_3 = 0$ thì s = 0 ở mọi nơi, BN cho ra β = 0, và h = ReLU(0) = 0. Khi đó $\partial L/\partial W_o = g\,h^\top = 0$, còn gradient về $W_3$ phải đi qua ReLU tại điểm 0 (đạo hàm bằng 0 trong PyTorch), nên cũng bằng 0. Cả khối **"chết" vĩnh viễn**, không bao giờ học được. Chỉ cần **lớp cuối** ($W_o$) bằng 0 là đủ để Δf = 0, trong khi $W_3$ giữ khởi tạo ngẫu nhiên để h giàu thông tin.

### 6.10. Vì sao nối kênh rồi conv, thay vì cộng thẳng ctx vào f?

So sánh hai cách:

| Cách | Công thức | Tác động của ctx |
|---|---|---|
| Cộng thẳng | $f' = f + P * \tilde c$ (P là một phép chiếu 256 → $C_f$) | Cố định, **không phụ thuộc f**: cùng ctx thì luôn cộng cùng một lượng |
| FuseBlock | $f' = f + W_o * \mathrm{ReLU}(\mathrm{BN}(A*f + B*\tilde c))$ | **Phụ thuộc cả f lẫn ctx** nhờ ReLU (mục 6.3, ví dụ 6.8) |

Cộng thẳng không làm được trường hợp 3 ở ví dụ 6.8: nó sẽ đẩy pixel "bóng chắc chắn" về phía nước chỉ vì ngữ cảnh là ven sông. FuseBlock thì không.

### 6.11. Vì sao chỉ ghép ở 1/8, 1/16, 1/32?

- **ctx không có chi tiết mịn hơn 1/8.** Patch của Clay là 8 × 8 px, nên mỗi ô ctx đã là tóm tắt của 8 × 8 px. Phóng ctx lên 1/4 hay 1/2 chỉ cho ra các khối giống nhau, không thêm thông tin biên.
- **Tốn bộ nhớ.** Conv 3×3 ở tầng 1/2 phải chạy trên 256 × 256 vị trí với 64 + 256 = 320 kênh vào.
- **Bảo vệ skip nông.** f₁, f₂ chuyên giữ cạnh và chi tiết nhỏ (sông hẹp, mép nước). Giữ nguyên chúng nghĩa là decoder có một nguồn biên "sạch", không bị ngữ cảnh thô làm nhoè.

### 6.12. Tóm tắt mục 5–6 trong một sơ đồ chữ

```text
z₈, z₁₆, z₂₄ (3 × 1024×64²)
   │ nối kênh
   ▼
Z (3072×64²) ──Conv1×1 W_p (3072→256)──BN(γ,β)──GELU──► ctx (256×64²)
                                                         │ (train: Dropout2d 0,1 → tắt 30% tile)
           ┌─────────────────────────────────────────────┼───────────────┐
           ▼                                             ▼               ▼
  Interp → 64×64 (chép)                         Interp → 32×32    Interp → 16×16
           │                                             │               │
f₃ ─[f₃;c̃]─Conv3×3─BN─ReLU─Conv1×1(0)─(+f₃)→ f'₃   (tương tự f'₄)  (tương tự f'₅)
```

---

## 7. Skip connection

![U-Net với skip connection](hinh/h07_unet_skip.png)

### 7.1. Skip connection là gì?

**Skip connection** (trong U-Net) là đường **chuyển thẳng feature map của encoder sang decoder ở cùng độ phân giải**. Tại decoder, nó được **nối theo kênh (concatenate)** với tín hiệu đi lên từ dưới.

Lưu ý phân biệt hai loại "skip":

- **Đường tắt trong BasicBlock** (mục 3.2): **cộng**, nằm bên trong encoder.
- **Skip connection của U-Net**: **nối kênh**, đi từ encoder sang decoder.

### 7.2. Vì sao cần?

Tín hiệu từ bottleneck (16 × 16) biết "đây là nước" nhưng vị trí chỉ chính xác theo khối 32 × 32 px. Skip mang lại **vị trí chi tiết** mà encoder đã thấy trước khi thu nhỏ. Decoder kết hợp hai nguồn: **ngữ nghĩa từ dưới lên, biên sắc nét từ skip**.

### 7.3. Dữ liệu gửi qua từng skip

| Skip | Kích thước | Nội dung | Đi vào khối |
|---|---|---|---|
| f₁ | 64 × 256 × 256 | CNN thuần: cạnh, mép nước nhỏ | D4 |
| f₂ | 64 × 128 × 128 | CNN thuần: kết cấu | D3 |
| **f'₃** | 128 × 64 × 64 | CNN **+ Clay** | D2 |
| **f'₄** | 256 × 32 × 32 | CNN **+ Clay** | D1 |
| **f'₅** | 512 × 16 × 16 | Bottleneck, CNN **+ Clay** | Đầu vào D1 |

Như vậy ngữ cảnh Clay đi vào decoder qua **ba đường** (f'₃, f'₄, f'₅). Hai skip nông giữ nguyên đặc trưng CNN để khôi phục biên.

---

## 8. Decoder U-Net

### 8.1. Decoder là gì và vì sao phải phóng to?

**Decoder** là nửa phải của chữ U, có nhiệm vụ **khôi phục độ phân giải** từ 16 × 16 về 512 × 512.

Phải phóng to vì **nhãn (mask) có kích thước 512 × 512** và loss so sánh **từng pixel**. Nếu chỉ dùng bottleneck 16 × 16, mỗi dự đoán phải áp cho cả khối 32 × 32 px, khiến biên vùng nước vỡ thành ô vuông. Nếu chỉ phóng to bằng nội suy một lần thì biên bị nhoè. Decoder phóng to **từng bước ×2**, và ở mỗi bước dùng skip để "vẽ lại" biên.

### 8.2. Một khối decoder

![Một khối decoder](hinh/h08_decoder_block.png)

Mỗi khối (theo `segmentation_models_pytorch`) làm 3 việc:

1. **Phóng ×2 bằng nearest:** mỗi giá trị được chép thành khối 2 × 2 (hình nhỏ bên dưới). Không có tham số.
2. **Nối kênh** với skip cùng kích thước: (C_in + C_s) × 2h × 2w.
3. **Hai lần Conv 3×3 → BN → ReLU**, về C_out kênh. Hai lớp conv này *học* cách trộn ngữ nghĩa với chi tiết, làm mượt khối vuông do nearest tạo ra.

Số kênh decoder: (256, 128, 64, 32, 16).

Viết thành công thức cho khối thứ k:

$$
d_k = \phi_2\Big(\phi_1\big([\,\mathrm{Up}_{\times 2}(d_{k-1});\ s_k\,]\big)\Big), \qquad \phi(x) = \mathrm{ReLU}\big(\mathrm{BN}(W * x)\big)
$$

| Ký hiệu | Nghĩa |
|---|---|
| $d_{k-1}$ | Đầu ra khối trước (với D1 là bottleneck $f'_5$) |
| $\mathrm{Up}_{\times2}$ | Phóng to ×2 bằng nearest: $\mathrm{Up}(x)(i,j) = x(\lfloor i/2\rfloor, \lfloor j/2\rfloor)$ |
| $s_k$ | Skip cùng kích thước (f'₄, f'₃, f₂, f₁; D5 không có) |
| $[\,\cdot\,;\,\cdot\,]$ | Nối kênh |
| $\phi_1, \phi_2$ | Hai lớp Conv 3×3 (padding 1) → BN → ReLU, mỗi lớp có trọng số W riêng |
| $d_k$ | Đầu ra khối k |

### 8.3. Hình dạng qua từng khối

| Khối | Đầu vào (sau ×2) | + Skip | Sau nối kênh | Đầu ra |
|---|---|---|---|---|
| D1 | f'₅: 512 × 16² → **512 × 32²** | f'₄ (256) | 768 × 32 × 32 | **256 × 32 × 32** |
| D2 | 256 × 64 × 64 | f'₃ (128) | 384 × 64 × 64 | **128 × 64 × 64** |
| D3 | 128 × 128 × 128 | f₂ (64) | 192 × 128 × 128 | **64 × 128 × 128** |
| D4 | 64 × 256 × 256 | f₁ (64) | 128 × 256 × 256 | **32 × 256 × 256** |
| D5 | 32 × 512 × 512 | *(không có skip)* | 32 × 512 × 512 | **16 × 512 × 512** |
| Head | Conv 3×3, 16 → 1 | — | — | **logit B × 1 × 512 × 512** |

D5 không có skip vì encoder không giữ đặc trưng ở 1/1 (stem đã thu nhỏ ngay xuống 1/2).

---

## 9. Đầu ra: logit → sigmoid → mask

![Từ logit đến mask](hinh/h09_logit_sigmoid.png)

### 9.1. Logit

**Head** là Conv 3×3 biến 16 kênh thành 1 kênh. Tại mỗi pixel, nó tính một số thực **z** gọi là **logit**: một "điểm số" chưa chuẩn hoá. z > 0 nghiêng về nước, z < 0 nghiêng về không phải nước. Trọng số của head dùng chung cho mọi pixel.

### 9.2. Sigmoid

$$
p = \sigma(z) = \frac{1}{1 + e^{-z}}
$$

**Chú thích ký hiệu:**

| Ký hiệu | Nghĩa |
|---|---|
| $z$ | Logit tại một pixel (số thực bất kỳ) |
| $e$ | Hằng số Euler ≈ 2,718 |
| $e^{-z}$ | Rất lớn khi z âm nhiều; gần 0 khi z dương nhiều |
| $\sigma$ | Ký hiệu hàm sigmoid (khác σ là độ lệch chuẩn ở BN) |
| $p$ | Xác suất pixel là nước, trong (0, 1) |

Sigmoid ép z về khoảng (0, 1) để thành **xác suất là nước**:

| z | p |
|---|---|
| −3 | ≈ 0,05 → gần như chắc chắn **không** phải nước |
| 0 | 0,50 → phân vân |
| +3 | ≈ 0,95 → gần như chắc chắn **là** nước |

### 9.3. Ngưỡng → mask

$$
\text{mask}(i, j) = \begin{cases} 1 & \text{nếu } p(i, j) > t \\ 0 & \text{ngược lại} \end{cases}
$$

Trong đó $(i, j)$ là hàng, cột của pixel trên ảnh 512 × 512, $p(i,j)$ là xác suất tại pixel đó, $t$ là ngưỡng, và mask(i, j) = 1 nghĩa là "nước".

Ngưỡng mặc định t = 0,5 (tương đương z > 0). Notebook quét t từ **0,20 đến 0,80, bước 0,05** trên tập validation (`tune_threshold`) để chọn ngưỡng tốt nhất.

### 9.4. Khi train

Logit được đưa thẳng vào hàm loss có sẵn sigmoid bên trong (dạng `BCEWithLogits`), vì tính gộp như vậy ổn định số học hơn. Sigmoid riêng chỉ dùng lúc suy luận. Loss được tính ở **từng pixel** so với nhãn 0/1, rồi lấy trung bình. Phần BCE (binary cross-entropy) có dạng:

$$
\mathcal{L}_{BCE} = -\frac{1}{N}\sum_{n=1}^{N}\Big[\,y_n\log p_n + (1-y_n)\log(1-p_n)\,\Big], \qquad p_n = \sigma(z_n)
$$

| Ký hiệu | Nghĩa |
|---|---|
| $N$ | Tổng số pixel được tính loss (B × 512 × 512, trừ pixel không có nhãn nếu có) |
| $n$ | Chỉ số một pixel |
| $y_n$ | Nhãn thật: 1 = nước, 0 = không |
| $p_n$ | Xác suất mô hình dự đoán |
| $\log$ | Logarit tự nhiên |

Pixel là nước ($y=1$): loss = $-\log p$, nhỏ khi p gần 1. Pixel không phải nước ($y=0$): loss = $-\log(1-p)$, nhỏ khi p gần 0. (Nếu notebook kết hợp thêm loss khác, ví dụ Dice, thì cộng thêm vào đây.)

---

## 10. Tổng kết

### 10.1. Luồng dữ liệu một dòng

```text
x (B×4×512×512)
 ├─ ResNet34 ─→ f₁(64×256²) f₂(64×128²) f₃(128×64²) f₄(256×32²) f₅(512×16²)
 └─ Clay (đóng băng) ─→ z₈, z₁₆, z₂₄ ─→ 3072×64² ─→ clay_proj ─→ ctx (256×64²)

FuseBlock(f₃, ctx) → f'₃     FuseBlock(f₄, ctx) → f'₄     FuseBlock(f₅, ctx) → f'₅

Decoder: f'₅ ─D1(+f'₄)→ 256×32² ─D2(+f'₃)→ 128×64² ─D3(+f₂)→ 64×128²
             ─D4(+f₁)→ 32×256² ─D5→ 16×512² ─Head→ logit 1×512² ─sigmoid→ p ─ngưỡng→ mask
```

### 10.2. Mã giả lượt forward

```text
f1..f5 ← ResNet34Encoder(x)
chips  ← split_2x2(x)                                  # 4B×4×256×256
z8,z16,z24 ← ClayEncoder(chips, waves=BGRN, gsd=3.0, meta=0)   # no_grad
Z      ← concat(merge_2x2(z8), merge_2x2(z16), merge_2x2(z24)) # B×3072×64×64
ctx    ← GELU(BN(Conv1x1(Z)))                          # B×256×64×64
if training: ctx ← SampleDrop(Dropout2d(ctx, 0.1), 0.3)
for k in {3,4,5}:
    c   ← bilinear(ctx, size(f_k))
    f_k ← f_k + Conv1x1_zero(ReLU(BN(Conv3x3([f_k; c]))))
logit  ← Head(UNetDecoder(f1, f2, f3, f4, f5))         # B×1×512×512
```

### 10.3. Tham số và chi phí

| Khối | Tham số | Trạng thái |
|---|---|---|
| Encoder ResNet34 | 21,29 triệu | Train |
| Decoder U-Net + head | 3,15 triệu | Train |
| `clay_proj` | 0,79 triệu | Train |
| 3 FuseBlock | 5,51 triệu | Train |
| **Phần huấn luyện được** | **30,73 triệu** | |
| Encoder Clay v1.5 | 311,44 triệu | Đóng băng |
| **Tổng** | **342,18 triệu** | |

So với ResNet34-UNet thuần (24,44 triệu), mô hình lai chỉ thêm **6,29 triệu** tham số học được. Tuy vậy, chi phí tính toán là **~2,96 TFLOP/tile**, gấp ~47 lần ResNet34-UNet (~63 GFLOP), và gần như toàn bộ nằm ở Clay.

---

## 11. Bảng thuật ngữ

| Thuật ngữ | Nghĩa |
|---|---|
| Encoder | Nửa mạng thu nhỏ ảnh, trích đặc trưng |
| Decoder | Nửa mạng phóng to, khôi phục độ phân giải |
| Feature map | Tensor đặc trưng C × H × W |
| Stride | Bước nhảy của phép trượt; stride 2 làm ảnh nhỏ đi một nửa |
| Receptive field | Vùng ảnh gốc mà một ô đặc trưng nhìn thấy |
| Residual / đường tắt | Cộng đầu vào vào đầu ra của khối: y = x + F(x) |
| Skip connection (U-Net) | Nối kênh feature map encoder vào decoder cùng độ phân giải |
| Bottleneck | Tầng sâu nhất, nhỏ nhất (f'₅, 16 × 16) |
| Patch / token | Mảnh ảnh 8 × 8 / vector đại diện cho mảnh đó |
| Self-attention | Mỗi token lấy tổng có trọng số của mọi token, trọng số = độ liên quan |
| Foundation model | Mô hình lớn pretrain trên dữ liệu rộng, dùng lại cho nhiều bài toán |
| Đóng băng (freeze) | Không cập nhật trọng số khi train |
| ctx | Bản đồ ngữ cảnh 256 × 64 × 64 từ Clay |
| FuseBlock | Khối ghép ctx vào đặc trưng CNN, kết nối dư, zero-init |
| Zero-init | Khởi tạo trọng số bằng 0 để nhánh mới bắt đầu "im lặng" |
| Nội suy bilinear | Tính giá trị mới từ 4 điểm lân cận theo khoảng cách |
| Nearest upsampling | Phóng to bằng cách chép mỗi giá trị thành khối 2 × 2 |
| Logit | Điểm số thô trước sigmoid |
| Sigmoid | Hàm ép số thực về (0, 1) |
| Ngưỡng (threshold) | Mốc xác suất để quyết định 0 hay 1 |
