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

với `k` là kích thước nhân, `s` là bước nhảy (stride), `p` là phần đệm (padding). Ví dụ Conv 7×7, s = 2, p = 3 trên ảnh 512: (512 + 6 − 7)/2 + 1 = **256**.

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

### 3.2. Khối cơ bản BasicBlock

![BasicBlock của ResNet](hinh/h03_basicblock.png)

ResNet34 được xây từ **BasicBlock**: hai lớp Conv 3×3, kèm một **đường tắt (residual / skip nội bộ)** cộng thẳng đầu vào vào đầu ra:

$$
y = \mathrm{ReLU}\big(x + F(x)\big), \qquad F(x) = \mathrm{BN}(W_2 * \mathrm{ReLU}(\mathrm{BN}(W_1 * x)))
$$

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

Q (query), K (key), V (value) là ba phép chiếu tuyến tính của chính các token. Ma trận `softmax(QKᵀ/√d)` có kích thước 1025 × 1025: hàng i cho biết token i "chú ý" bao nhiêu vào từng token khác.

Mỗi khối Transformer (kiểu pre-norm):

$$
x \leftarrow x + \mathrm{MHSA}\big(\mathrm{LN}(x)\big), \qquad x \leftarrow x + \mathrm{FFN}\big(\mathrm{LN}(x)\big)
$$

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

![Nén đặc trưng Clay thành ctx](hinh/h05_ctx.png)

### 5.1. Công thức

$$
\mathrm{ctx} = \mathrm{GELU}\Big(\mathrm{BN}\big(W_{p} * [z_{8};\, z_{16};\, z_{24}]\big)\Big), \qquad W_{p} \in \mathbb{R}^{256\times 3072\times 1\times 1}
$$

- `[z₈; z₁₆; z₂₄]`: nối kênh ba tầng → 3072 × 64 × 64.
- `W_p *`: **Conv 1×1, 3072 → 256, không bias**.
- `BN`: BatchNorm2d(256).
- `GELU`: hàm kích hoạt.

Kết quả: **ctx : B × 256 × 64 × 64** (tỉ lệ 1/8). Mỗi pixel của ctx là một vector 256 số, phủ 8 × 8 px gốc (≈ 24 × 24 m), nhưng mang ngữ cảnh của cả ô 768 m.

### 5.2. Giải thích từng phép

**Conv 1×1 là gì?** Nhân chỉ có kích thước 1 × 1 nên không nhìn sang hàng xóm. Tại mỗi vị trí (h, w), nó nhân vector 3072 số với ma trận 256 × 3072 để ra vector 256 số. Đây là phép **trộn và nén kênh**, không đụng tới không gian. Số tham số: 256 × 3072 = 786 432. Không cần bias vì BN ngay sau đã có tham số dịch β.

**Vì sao cần BN?** Ba tầng ViT có thang đo khác nhau, và phân phối đặc trưng ViT khác hẳn đặc trưng CNN sắp được ghép. BN đưa ctx về quanh 0, phương sai 1.

**GELU là gì?**

$$
\mathrm{GELU}(x) = x \cdot \Phi(x)
$$

trong đó Φ là hàm phân phối tích luỹ của phân phối chuẩn. GELU giống ReLU nhưng mượt hơn: giá trị dương giữ gần nguyên, giá trị âm bị ép về gần 0 (nhỏ nhất ≈ −0,17). Đây cũng là hàm kích hoạt bên trong Clay.

**Vì sao chọn 256 kênh?** Ghép thẳng 3072 kênh vào tầng 1/8 (CNN chỉ có 128 kênh) thì ngữ cảnh sẽ lấn át đặc trưng CNN, và riêng Conv 3×3 của FuseBlock đã tốn ~3,5 triệu tham số. Với 256 kênh, ctx có số kênh cùng cỡ với các tầng 1/8 → 1/32 của ResNet34 (128/256/512).

**Giá trị trong ctx không phải xác suất.** Đó là đặc trưng trừu tượng, dương hoặc âm nhẹ.

### 5.3. Điều chuẩn (chỉ khi train)

Hai lớp dropout áp liên tiếp lên ctx:

1. **Dropout2d, p = 0,1:** mỗi kênh trong 256 kênh có xác suất 0,1 bị tắt toàn bộ bản đồ. Mô hình không thể dựa vào vài kênh riêng lẻ.
2. **Context dropout theo mẫu, p = 0,3:** với mỗi mẫu i trong batch, rút `mᵢ ~ Bernoulli(0,7)`:

$$
\mathrm{ctx}_i \leftarrow \frac{m_i}{1 - 0{,}3}\,\mathrm{ctx}_i
$$

Khoảng 30% mẫu **không có ctx** (ctx = 0). Hệ số 1/0,7 giữ kỳ vọng không đổi, nên lúc suy luận chỉ cần tắt dropout. **Mục đích:** ép nhánh ResNet34 tự phân đoạn tốt, không "lười" dựa hết vào Clay.

---

## 6. FuseBlock

### 6.1. FuseBlock là gì?

FuseBlock (khối ghép ngữ cảnh có điều kiện) là module nhận **đặc trưng CNN f** và **ctx**, rồi trả về **f' cùng kích thước với f** nhưng đã được điều chỉnh theo ngữ cảnh. Nó được đặt tại **f₃, f₄, f₅** (1/8, 1/16, 1/32).

![Cấu trúc FuseBlock](hinh/h06_fuseblock.png)

### 6.2. Năm bước

Với `f ∈ ℝ^{B×C_f×h×w}` và `ctx ∈ ℝ^{B×256×64×64}`:

1. **Nội suy:** `c̃ = Interp_bilinear(ctx, h × w)`. Đưa ctx về cùng kích thước không gian với f. Nội suy song tuyến tính mỗi giá trị mới từ 4 điểm lân cận, theo khoảng cách.
2. **Nối kênh:** `u = [f ; c̃]` → (C_f + 256) × h × w.
3. **Trộn cục bộ:** `h = ReLU(BN(W₃ * u))`, với W₃ là Conv 3×3, padding 1, không bias, C_f + 256 → C_f. Nhân 3×3 trộn đặc trưng CNN với ngữ cảnh trong vùng lân cận 3×3.
4. **Tạo lượng chỉnh:** `Δf = W_o * h + b_o`, với W_o là Conv 1×1, C_f → C_f, **khởi tạo W_o = 0, b_o = 0**.
5. **Cộng dư:** `f' = f + Δf`.

Gộp lại:

$$
\boxed{\,f' = f + W_{o} * \mathrm{ReLU}\Big(\mathrm{BN}\big(W_{3} * [\,f;\ \mathrm{Interp}(\mathrm{ctx})\,]\big)\Big) + b_{o}\,}
$$

### 6.3. Hình dạng tại ba điểm ghép

| Tầng | f | c̃ (ctx sau nội suy) | [f; c̃] | f' | Tham số |
|---|---|---|---|---|---|
| 1/8 (layer2) | 128 × 64 × 64 | 256 × 64 × 64 *(giữ nguyên)* | 384 × 64 × 64 | 128 × 64 × 64 | 0,46 triệu |
| 1/16 (layer3) | 256 × 32 × 32 | 256 × 32 × 32 | 512 × 32 × 32 | 256 × 32 × 32 | 1,25 triệu |
| 1/32 (layer4) | 512 × 16 × 16 | 256 × 16 × 16 | 768 × 16 × 16 | 512 × 16 × 16 | 3,80 triệu |
| **Tổng** | | | | | **5,51 triệu** |

Phần lớn tham số nằm ở tầng 1/32: Conv 3×3 có 768 × 512 × 9 ≈ 3,54 triệu trọng số.

Chỉ có **một** bản ctx, dùng chung cho cả 3 FuseBlock. Ở tầng 1/16 và 1/32, nó được thu nhỏ bằng nội suy bilinear, nên mỗi ô khi đó đại diện cho 16 × 16 px (≈ 48 m) và 32 × 32 px (≈ 96 m).

### 6.4. Khởi tạo bằng 0 (zero-init) — vì sao quan trọng?

Ở bước train đầu tiên, W_o = 0 và b_o = 0, nên Δf = 0 và **f' = f** tại mọi tầng. Mô hình lai cho ra **đúng kết quả của ResNet34-UNet**. Clay chưa thể phá hỏng các đặc trưng ImageNet đã học.

Mô hình vẫn học được. Với g = ∂L/∂f':

$$
\frac{\partial L}{\partial W_o} = g\, h^\top \neq 0, \qquad \frac{\partial L}{\partial h} = W_o^\top g = 0 \ \text{(chỉ ở bước 0)}
$$

- Bước 0: chỉ W_o, b_o nhận gradient (vì h ≠ 0, là đầu ra ReLU của dữ liệu thật).
- Từ bước 1: W_o ≠ 0, nên gradient chảy ngược vào W₃, BN và `clay_proj`.
- Đóng góp của Clay tăng dần từ 0, **chỉ khi tối ưu thấy ngữ cảnh giúp giảm loss**.

Kỹ thuật này giống *zero convolution* trong ControlNet (Zhang và cộng sự, 2023).

### 6.5. Vì sao nối kênh rồi conv, thay vì cộng thẳng ctx vào f?

- Cộng thẳng `f + proj(ctx)` buộc ngữ cảnh tác động như nhau ở mọi vị trí, bất kể CNN thấy gì tại đó.
- Nối kênh rồi conv cho phép **Δf phụ thuộc vào cả f lẫn ctx**. Đó là nghĩa của chữ "có điều kiện". Ví dụ: cùng một pixel tối, nếu ngữ cảnh là *đô thị* thì có thể là bóng nhà; nếu ngữ cảnh là *đồng bằng ngập* thì nhiều khả năng là nước.

### 6.6. Vì sao không ghép ở 1/2 và 1/4?

- Patch của Clay là 8 × 8, nên **độ phân giải gốc cao nhất của ctx là 1/8**. Phóng ctx lên 1/4 hay 1/2 không thêm chi tiết biên, chỉ tốn thêm VRAM (Conv 3×3 ở tầng 1/2 chạy trên 256 × 256 vị trí).
- f₁, f₂ chuyên giữ cạnh và chi tiết nhỏ (sông hẹp, mép nước). Giữ nguyên chúng nghĩa là skip tầng nông không bị nhiễu bởi ngữ cảnh thô.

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

Ngưỡng mặc định t = 0,5 (tương đương z > 0). Notebook quét t từ **0,20 đến 0,80, bước 0,05** trên tập validation (`tune_threshold`) để chọn ngưỡng tốt nhất.

### 9.4. Khi train

Logit được đưa thẳng vào hàm loss có sẵn sigmoid bên trong (dạng `BCEWithLogits`), vì tính gộp như vậy ổn định số học hơn. Sigmoid riêng chỉ dùng lúc suy luận. Loss được tính ở **từng pixel** so với nhãn 0/1, rồi lấy trung bình.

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
