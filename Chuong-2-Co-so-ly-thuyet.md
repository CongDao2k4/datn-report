# CHƯƠNG 2: CƠ SỞ LÝ THUYẾT

Chương này trình bày các kiến thức nền tảng mà đồ án sử dụng. Phần đầu nhắc lại các thành phần cơ bản của mạng nơ-ron tích chập và cơ chế self-attention của Transformer. Tiếp theo là ba kiến trúc phân đoạn được huấn luyện trong đồ án: **U-Net với encoder ResNet34**, **SegFormer-B2** và **UPerNet với backbone Swin-L**. Phần sau của chương trình bày hàm mất mát, thuật toán tối ưu (Adam, AdamW), lịch learning rate, các kỹ thuật huấn luyện, các độ đo đánh giá, và cuối cùng là phương pháp baseline NDWI dùng để so sánh.

---

## 2.1. Các thành phần cơ bản của mạng nơ-ron tích chập

### 2.1.1. Nơ-ron, lớp và hàm kích hoạt

Một **nơ-ron nhân tạo (artificial neuron)** nhận vào vector $\mathbf{x}$, tính tổng có trọng số rồi đưa qua một **hàm kích hoạt (activation function)** $\sigma$:

$$
y = \sigma\left(\mathbf{w}^\top \mathbf{x} + b\right)
$$

trong đó $\mathbf{w}$ là trọng số (weight) và $b$ là độ lệch (bias). Hàm kích hoạt tạo ra tính phi tuyến. Không có nó, chồng bao nhiêu lớp tuyến tính cũng chỉ tương đương một lớp tuyến tính.

Ba hàm kích hoạt xuất hiện trong các mô hình của đồ án:

- **ReLU (Rectified Linear Unit):** $\text{ReLU}(x) = \max(0, x)$. Đơn giản, tính nhanh, giảm hiện tượng triệt tiêu gradient (vanishing gradient). Được dùng trong ResNet34, decoder U-Net và đầu UPerNet.
- **GELU (Gaussian Error Linear Unit):** $\text{GELU}(x) = x \cdot \Phi(x)$, với $\Phi$ là hàm phân phối tích lũy của phân phối chuẩn. Đây là một phiên bản "mềm" của ReLU, được dùng trong các khối Transformer (SegFormer, Swin).
- **Sigmoid:** $\text{sigmoid}(z) = \dfrac{1}{1 + e^{-z}}$. Hàm này đưa một số thực bất kỳ về khoảng $(0,1)$, nên được dùng ở đầu ra để biến **logit** $z$ thành xác suất pixel là nước.

### 2.1.2. Lớp tích chập

Với ảnh, nếu nối mỗi pixel với mọi nơ-ron (lớp kết nối đầy đủ, fully connected) thì số tham số sẽ khổng lồ, và mô hình bỏ qua cấu trúc không gian của ảnh. **Lớp tích chập (convolutional layer)** giải quyết vấn đề này bằng một **bộ lọc (kernel)** nhỏ, ví dụ 3×3, trượt trên toàn ảnh. Tại mỗi vị trí, bộ lọc tính tổng có trọng số của vùng lân cận:

$$
Y_{c', i, j} = b_{c'} + \sum_{c=1}^{C_{in}} \sum_{u=0}^{k-1} \sum_{v=0}^{k-1} W_{c', c, u, v} \cdot X_{c,\, i \cdot s + u,\, j \cdot s + v}
$$

với $k$ là kích thước kernel và $s$ là bước trượt (stride). Hai tính chất quan trọng là **chia sẻ trọng số (weight sharing)**, tức cùng một bộ lọc dùng cho mọi vị trí, và **tính cục bộ (locality)**, tức mỗi đầu ra chỉ phụ thuộc vào một vùng nhỏ. Nhờ hai tính chất này, CNN học hiệu quả các đặc trưng như cạnh, góc, kết cấu, bất kể chúng nằm ở đâu trên ảnh.

Kích thước đầu ra theo một chiều được tính như sau, với $p$ là phần đệm (padding):

$$
H_{out} = \left\lfloor \frac{H_{in} + 2p - k}{s} \right\rfloor + 1
$$

Kết quả của một lớp tích chập gọi là **bản đồ đặc trưng (feature map)**. Vùng ảnh đầu vào ảnh hưởng tới một pixel đầu ra gọi là **trường tiếp nhận (receptive field)**. Càng đi sâu và càng giảm kích thước (downsampling), trường tiếp nhận càng lớn, và mô hình càng "nhìn" được ngữ cảnh rộng hơn.

### 2.1.3. Giảm và tăng kích thước

- **Giảm kích thước (downsampling)** bằng tích chập stride 2 hoặc **max pooling**, tức lấy giá trị lớn nhất trong mỗi cửa sổ. Thao tác này giảm chi phí tính toán và mở rộng trường tiếp nhận, nhưng làm mất chi tiết vị trí.
- **Tăng kích thước (upsampling)** để đưa bản đồ đặc trưng về lại độ phân giải ảnh gốc. Cách làm có thể là **nội suy (interpolation)** song tuyến tính (bilinear) hoặc láng giềng gần nhất (nearest), hoặc **tích chập chuyển vị (transposed convolution)** có tham số học được. Các mô hình trong đồ án dùng nội suy rồi tích chập 3×3 phía sau.

### 2.1.4. Chuẩn hóa

Các lớp chuẩn hóa giúp quá trình huấn luyện ổn định và hội tụ nhanh hơn:

- **Batch Normalization (BN)** chuẩn hóa mỗi kênh theo trung bình và phương sai của cả **batch**, rồi co giãn bằng hai tham số học được $\gamma$, $\beta$:
$$
\hat{x} = \frac{x - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad y = \gamma \hat{x} + \beta
$$
- **Group Normalization (GN)** chia các kênh thành nhóm và chuẩn hóa trong từng nhóm của **từng ảnh**, nên không phụ thuộc kích thước batch. Đầu UPerNet trong đồ án dùng GN vì mô hình Swin-L chỉ chạy được batch 4. Với batch nhỏ như vậy, BN ước lượng thống kê kém.
- **Layer Normalization (LN)** chuẩn hóa theo toàn bộ vector đặc trưng của mỗi token. Đây là lựa chọn chuẩn trong các khối Transformer.

### 2.1.5. Kết nối dư (residual connection)

Khi mạng quá sâu, gradient có thể suy giảm qua từng lớp, khiến các lớp đầu gần như không học được. **ResNet** (He và cộng sự, 2016) đưa ra **kết nối dư (residual connection)**: thay vì học trực tiếp ánh xạ $H(x)$, khối mạng chỉ học phần dư $F(x) = H(x) - x$:

$$
\mathbf{y} = F(\mathbf{x}) + \mathbf{x}
$$

Đường tắt $+\mathbf{x}$ giúp gradient truyền thẳng về các lớp đầu. Nhờ đó có thể huấn luyện mạng rất sâu. Kết nối dư cũng có mặt trong mọi khối Transformer.

```mermaid
flowchart TB
    X["x"] --> C1["Conv 3×3 → BN → ReLU"]
    C1 --> C2["Conv 3×3 → BN"]
    C2 --> ADD(("+"))
    X -->|"identity shortcut"| ADD
    ADD --> R["ReLU"] --> Y["y = F(x) + x"]
```

*Hình 2.1. Khối BasicBlock của ResNet34.*

## 2.2. Bài toán phân đoạn ngữ nghĩa và kiến trúc encoder–decoder

Phân đoạn ngữ nghĩa đòi hỏi hai thứ có phần mâu thuẫn. Thứ nhất là **ngữ cảnh rộng**, để hiểu một vùng tối là sông chứ không phải bóng nhà. Thứ hai là **chi tiết vị trí chính xác**, để vẽ đúng đường bờ nước. Muốn có ngữ cảnh rộng thì phải giảm kích thước nhiều lần, nhưng làm vậy lại mất chi tiết.

Kiến trúc **encoder–decoder** dung hòa hai yêu cầu này:

- **Encoder (bộ mã hóa)**, còn gọi là **backbone**, giảm dần kích thước không gian và tăng số kênh để trích xuất đặc trưng ngữ nghĩa ở nhiều tỉ lệ (multi-scale). Thường dùng một mạng phân loại ảnh đã được **huấn luyện trước (pretrained)** trên ImageNet.
- **Decoder (bộ giải mã)** khôi phục dần độ phân giải, kết hợp đặc trưng sâu (ngữ nghĩa) với đặc trưng nông (chi tiết) để tạo ra bản đồ dự đoán cùng kích thước với ảnh đầu vào.

Ba mô hình của đồ án đều theo khung chung này. Chúng khác nhau ở **loại encoder** (CNN hay Transformer) và **cách decoder kết hợp các tỉ lệ**.

```mermaid
flowchart LR
    I["Ảnh 4×512×512"] --> E1["Đặc trưng 1/4"]
    E1 --> E2["Đặc trưng 1/8"]
    E2 --> E3["Đặc trưng 1/16"]
    E3 --> E4["Đặc trưng 1/32<br/>(ngữ nghĩa sâu)"]
    E4 --> DEC["Decoder<br/>kết hợp đa tỉ lệ"]
    E3 -.-> DEC
    E2 -.-> DEC
    E1 -.-> DEC
    DEC --> O["Logit 1×512×512"]
    subgraph ENC["Encoder / Backbone"]
        E1
        E2
        E3
        E4
    end
```

*Hình 2.2. Khung encoder–decoder chung của ba mô hình. Đường nét đứt là các đặc trưng đa tỉ lệ được đưa sang decoder.*

## 2.3. Transformer và cơ chế self-attention

### 2.3.1. Self-attention

Transformer (Vaswani và cộng sự, 2017) ban đầu được thiết kế cho xử lý ngôn ngữ. Thành phần cốt lõi là **self-attention**. Đầu vào là một chuỗi $N$ **token** (vector đặc trưng) $X \in \mathbb{R}^{N \times C}$. Mỗi token được chiếu thành ba vector: **query** $Q$, **key** $K$, **value** $V$:

$$
Q = XW_Q,\quad K = XW_K,\quad V = XW_V
$$

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d}}\right) V
$$

Hiểu đơn giản: mỗi token đặt câu hỏi (query), so với "nhãn" (key) của mọi token khác để xem token nào liên quan đến mình. Sau đó nó tổng hợp thông tin (value) của các token đó theo mức độ liên quan. Hệ số $\sqrt{d}$ giữ cho giá trị tích vô hướng không quá lớn. **Multi-head attention** chạy nhiều phép attention song song với các phép chiếu khác nhau, cho phép mô hình chú ý tới nhiều kiểu quan hệ cùng lúc.

Một khối Transformer chuẩn gồm self-attention và một mạng truyền thẳng (Feed-Forward Network, FFN), mỗi phần đều có LayerNorm và kết nối dư:

$$
X' = X + \text{MSA}(\text{LN}(X)), \qquad X'' = X' + \text{FFN}(\text{LN}(X'))
$$

### 2.3.2. Áp dụng cho ảnh và hạn chế

**Vision Transformer (ViT)** (Dosovitskiy và cộng sự, 2021) cắt ảnh thành các mảnh (patch) 16×16, coi mỗi mảnh là một token. Ưu điểm lớn nhất so với CNN là **trường tiếp nhận toàn cục ngay từ lớp đầu**: mỗi vùng ảnh đều liên hệ được với mọi vùng khác.

Tuy nhiên ViT nguyên bản có hai hạn chế với bài toán phân đoạn. Thứ nhất, chi phí attention tăng theo **bình phương số token** ($O(N^2)$). Một ảnh 512×512 chia mảnh 4×4 cho $N = 16\,384$ token, khiến ma trận attention quá lớn. Thứ hai, ViT chỉ tạo đặc trưng ở **một tỉ lệ duy nhất**, trong khi phân đoạn cần đặc trưng đa tỉ lệ. SegFormer và Swin Transformer là hai cách khác nhau để giải quyết hai vấn đề này.

## 2.4. Mô hình 1 — U-Net với encoder ResNet34

### 2.4.1. Kiến trúc U-Net

**U-Net** (Ronneberger và cộng sự, 2015) ban đầu được thiết kế cho phân đoạn ảnh y sinh, nơi dữ liệu có nhãn rất ít. Đặc điểm trùng hợp này khiến nó rất hợp với ảnh viễn thám. Kiến trúc có hình chữ U:

- **Nhánh co (contracting path)**, tức encoder, giảm kích thước qua nhiều tầng.
- **Nhánh mở rộng (expanding path)**, tức decoder. Ở mỗi tầng, decoder phóng to bản đồ đặc trưng lên gấp đôi rồi **ghép nối (concatenate)** với bản đồ đặc trưng cùng kích thước từ encoder qua **skip connection**, sau đó cho qua hai lớp tích chập 3×3.

Skip connection là chìa khóa của U-Net. Đặc trưng nông từ encoder mang thông tin chính xác về cạnh và đường biên, thứ bị mất khi đi xuống sâu. Ghép chúng vào decoder giúp mặt nạ đầu ra có đường bờ nước sắc nét, ngay cả với các đối tượng nhỏ chỉ vài pixel như kênh rạch.

### 2.4.2. Encoder ResNet34

Đồ án dùng U-Net trong thư viện `segmentation-models-pytorch` (smp), với encoder là **ResNet34** đã huấn luyện trước trên ImageNet. ResNet34 gồm một lớp tích chập 7×7 stride 2, một max pooling, và bốn tầng (stage) BasicBlock:

*Bảng 2.1. Cấu trúc encoder ResNet34 với đầu vào 512×512.*

| Tầng | Thành phần | Số khối | Số kênh | Kích thước đầu ra | Tỉ lệ |
|---|---|---|---|---|---|
| Stem | Conv 7×7, stride 2 | — | 64 | 256×256 | 1/2 |
| Layer 1 | MaxPool + BasicBlock | 3 | 64 | 128×128 | 1/4 |
| Layer 2 | BasicBlock | 4 | 128 | 64×64 | 1/8 |
| Layer 3 | BasicBlock | 6 | 256 | 32×32 | 1/16 |
| Layer 4 | BasicBlock | 3 | 512 | 16×16 | 1/32 |

Decoder của smp có năm khối với số kênh lần lượt 256, 128, 64, 32, 16. Mỗi khối gồm phóng to ×2 → ghép với đặc trưng encoder tương ứng → hai lớp Conv 3×3 + BN + ReLU. Cuối cùng là một lớp tích chập 3×3 đưa ra **1 kênh logit**. Tổng số tham số khoảng **24,4 triệu**.

```mermaid
flowchart TB
    IN["Ảnh 4×512×512"] --> S0["Stem conv 7×7<br/>64 × 256²"]
    S0 --> L1["Layer1 · 64 × 128²"]
    L1 --> L2["Layer2 · 128 × 64²"]
    L2 --> L3["Layer3 · 256 × 32²"]
    L3 --> L4["Layer4 · 512 × 16²<br/>(bottleneck)"]
    L4 --> D1["Decoder block 1<br/>256 × 32²"]
    L3 -->|"skip"| D1
    D1 --> D2["Decoder block 2<br/>128 × 64²"]
    L2 -->|"skip"| D2
    D2 --> D3["Decoder block 3<br/>64 × 128²"]
    L1 -->|"skip"| D3
    D3 --> D4["Decoder block 4<br/>32 × 256²"]
    S0 -->|"skip"| D4
    D4 --> D5["Decoder block 5<br/>16 × 512²"]
    D5 --> HEAD["Conv 3×3 → logit<br/>1 × 512²"]
```

*Hình 2.3. Kiến trúc U-Net với encoder ResNet34 dùng trong Notebook 02.*

### 2.4.3. Ưu và nhược điểm

**Ưu điểm.** Mô hình nhỏ, nhanh, tiết kiệm bộ nhớ, chạy tốt trên GPU T4. Skip connection cho đường biên sắc nét và giữ được đối tượng nhỏ. Thiên hướng quy nạp (inductive bias) cục bộ của CNN giúp học tốt khi dữ liệu ít. Kiến trúc đã được kiểm chứng rộng rãi trong viễn thám.

**Nhược điểm.** Trường tiếp nhận mở rộng dần theo độ sâu, nên khả năng nắm quan hệ rất xa trong ảnh kém hơn Transformer. Encoder được huấn luyện trước trên ảnh RGB tự nhiên, khác với ảnh vệ tinh đa phổ.

## 2.5. Mô hình 2 — SegFormer-B2

**SegFormer** (Xie và cộng sự, 2021) là kiến trúc phân đoạn dựa trên Transformer, được thiết kế để vừa chính xác vừa hiệu quả. Nó gồm hai phần: encoder **Mix Transformer (MiT)** phân cấp và decoder **All-MLP** rất nhẹ. Đồ án dùng biến thể **MiT-B2**, với trọng số `nvidia/mit-b2` từ thư viện Hugging Face `transformers`.

### 2.5.1. Encoder Mix Transformer

MiT có bốn tầng, tạo ra đặc trưng ở các tỉ lệ 1/4, 1/8, 1/16, 1/32 giống một backbone CNN. Ba điểm thiết kế chính:

**Overlapped Patch Embedding.** Thay vì cắt ảnh thành các mảnh rời nhau như ViT, SegFormer dùng tích chập có chồng lấn để tạo token: kernel 7×7, stride 4 ở tầng đầu và kernel 3×3, stride 2 ở các tầng sau. Nhờ vậy thông tin cục bộ quanh ranh giới các mảnh không bị cắt đứt.

**Efficient Self-Attention.** Để giảm chi phí $O(N^2)$, SegFormer rút gọn chuỗi key và value theo tỉ lệ $R$ (sequence reduction ratio) trước khi tính attention:

$$
\hat{K} = \text{Linear}\big(\text{Reshape}(K,\ \tfrac{N}{R^2},\ C \cdot R^2)\big)
$$

Độ phức tạp giảm từ $O(N^2)$ xuống $O(N^2 / R^2)$. Với MiT, $R$ lần lượt là 8, 4, 2, 1 cho bốn tầng. Tầng đầu có nhiều token nhất nên được rút gọn mạnh nhất.

**Mix-FFN.** SegFormer không dùng mã hóa vị trí (positional encoding). Thay vào đó, nó chèn một lớp tích chập depthwise 3×3 vào giữa mạng FFN để mô hình tự suy ra thông tin vị trí:

$$
\mathbf{x}_{out} = \text{MLP}\Big(\text{GELU}\big(\text{Conv}_{3\times3}(\text{MLP}(\mathbf{x}_{in}))\big)\Big) + \mathbf{x}_{in}
$$

Lợi ích của cách này là mô hình hoạt động tốt với ảnh có kích thước khác ảnh lúc huấn luyện, điều thường gặp khi suy luận trên ảnh vệ tinh lớn.

*Bảng 2.2. Cấu hình encoder MiT-B2.*

| Tầng | Tỉ lệ | Số kênh | Số khối | Số head | Hệ số rút gọn R |
|---|---|---|---|---|---|
| 1 | 1/4 | 64 | 3 | 1 | 8 |
| 2 | 1/8 | 128 | 4 | 2 | 4 |
| 3 | 1/16 | 320 | 6 | 5 | 2 |
| 4 | 1/32 | 512 | 3 | 8 | 1 |

### 2.5.2. Decoder All-MLP

Decoder của SegFormer rất đơn giản. Đặc trưng từ bốn tầng được chiếu về cùng số kênh (768) bằng lớp MLP, phóng to về tỉ lệ 1/4, ghép lại, rồi qua một lớp MLP hợp nhất và một lớp phân loại. Decoder có thể nhẹ như vậy vì encoder Transformer đã có trường tiếp nhận đủ rộng. Đầu ra ở độ phân giải **1/4** (128×128 với ảnh 512×512) được nội suy song tuyến tính lên 512×512. Tổng số tham số của mô hình trong đồ án khoảng **27,4 triệu**.

```mermaid
flowchart LR
    IN["Ảnh 4×512²"] --> T1["Tầng 1 · 64 × 128²<br/>OPE 7×7 s4 · R=8"]
    T1 --> T2["Tầng 2 · 128 × 64²<br/>R=4"]
    T2 --> T3["Tầng 3 · 320 × 32²<br/>R=2"]
    T3 --> T4["Tầng 4 · 512 × 16²<br/>R=1"]
    T1 --> M1["MLP → 768<br/>giữ 128²"]
    T2 --> M2["MLP → 768<br/>up → 128²"]
    T3 --> M3["MLP → 768<br/>up → 128²"]
    T4 --> M4["MLP → 768<br/>up → 128²"]
    M1 --> CAT["Concat → MLP fuse<br/>→ dropout → classifier"]
    M2 --> CAT
    M3 --> CAT
    M4 --> CAT
    CAT --> UP["Logit 1 × 128²<br/>→ bilinear 512²"]
```

*Hình 2.4. Kiến trúc SegFormer-B2 dùng trong Notebook 04 (OPE: Overlapped Patch Embedding).*

### 2.5.3. Ưu và nhược điểm

**Ưu điểm.** Có ngữ cảnh toàn cục nhờ self-attention mà vẫn nhẹ, với số tham số tương đương ResNet34-UNet. Không cần mã hóa vị trí nên linh hoạt với kích thước ảnh. Các nghiên cứu gốc cho thấy SegFormer bền vững tốt trước nhiễu và thay đổi miền dữ liệu.

**Nhược điểm.** Dự đoán ở độ phân giải 1/4 rồi nội suy lên nên đường biên có thể kém sắc nét hơn U-Net, nhất là với đối tượng hẹp vài pixel. Transformer thường cần nhiều dữ liệu hơn CNN để phát huy hết khả năng. Mô hình nhạy với learning rate và cần lịch warmup.

## 2.6. Mô hình 3 — UPerNet với backbone Swin Transformer Large

### 2.6.1. Swin Transformer

**Swin Transformer** (Liu và cộng sự, 2021) giải quyết bài toán chi phí attention theo một hướng khác: **giới hạn attention trong các cửa sổ cục bộ** rồi **dịch cửa sổ** để các cửa sổ trao đổi thông tin với nhau.

**Window-based Multi-head Self-Attention (W-MSA).** Bản đồ đặc trưng $h \times w$ được chia thành các cửa sổ không chồng lấn kích thước $M \times M$. Self-attention chỉ tính bên trong mỗi cửa sổ. Độ phức tạp trở thành tuyến tính theo kích thước ảnh:

$$
\Omega(\text{MSA}) = 4hwC^2 + 2(hw)^2 C \qquad \text{so với} \qquad \Omega(\text{W-MSA}) = 4hwC^2 + 2M^2 hwC
$$

**Shifted Window (SW-MSA).** Nếu chỉ có W-MSA thì các cửa sổ hoàn toàn cô lập. Swin xen kẽ hai loại khối. Khối thứ nhất chia cửa sổ bình thường. Khối thứ hai **dịch lưới cửa sổ** đi $\lfloor M/2 \rfloor$ pixel, nên mỗi cửa sổ mới bao trùm phần của nhiều cửa sổ cũ. Sau nhiều khối, thông tin lan ra toàn ảnh.

**Patch Merging.** Giữa các tầng, các nhóm 2×2 token kề nhau được gộp lại. Kích thước không gian giảm một nửa và số kênh tăng gấp đôi, tạo cấu trúc phân cấp giống CNN.

Swin còn dùng **relative position bias**: một độ lệch học được, cộng vào điểm attention, phụ thuộc vào vị trí tương đối của hai token trong cửa sổ.

```mermaid
flowchart LR
    Z["Đặc trưng<br/>tầng l"] --> A["LN → W-MSA<br/>(cửa sổ thường)"]
    A --> A2["+ residual → LN → MLP<br/>+ residual"]
    A2 --> B["LN → SW-MSA<br/>(cửa sổ dịch M/2)"]
    B --> B2["+ residual → LN → MLP<br/>+ residual"]
    B2 --> Z2["Đặc trưng<br/>tầng l + 2"]
```

*Hình 2.5. Một cặp khối Swin Transformer liên tiếp: W-MSA rồi SW-MSA.*

Đồ án dùng **Swin-L (Large)**, biến thể lớn nhất, với trọng số `swin_large_patch4_window12_384.ms_in22k` từ thư viện `timm`. Trọng số này được huấn luyện trước trên **ImageNet-22k** (khoảng 14 triệu ảnh, 21 nghìn lớp), lớn hơn nhiều so với ImageNet-1k mà ResNet34 và MiT-B2 dùng.

*Bảng 2.3. Cấu hình backbone Swin-L.*

| Tầng | Tỉ lệ | Số kênh | Số khối | Số head |
|---|---|---|---|---|
| 1 | 1/4 | 192 | 2 | 6 |
| 2 | 1/8 | 384 | 2 | 12 |
| 3 | 1/16 | 768 | 18 | 24 |
| 4 | 1/32 | 1536 | 2 | 48 |

### 2.6.2. Decoder UPerNet

**UPerNet (Unified Perceptual Parsing Network)** (Xiao và cộng sự, 2018) là decoder kết hợp hai ý tưởng:

- **Pyramid Pooling Module (PPM)**, lấy từ PSPNet (Zhao và cộng sự, 2017). Đặc trưng tầng sâu nhất được pooling về các lưới 1×1, 2×2, 3×3, 6×6. Lưới 1×1 cho thông tin tổng thể của cả ảnh; lưới 6×6 cho thông tin theo vùng. Kết quả được phóng to và ghép lại, bổ sung ngữ cảnh toàn cục.
- **Feature Pyramid Network (FPN)** (Lin và cộng sự, 2017). Thông tin đi theo hướng từ trên xuống (top-down): đặc trưng sâu được phóng to rồi cộng với đặc trưng nông hơn (qua lớp 1×1 gọi là lateral connection) ở từng tầng. Nhờ vậy mọi tỉ lệ đều mang cả ngữ nghĩa lẫn chi tiết.

Bốn mức đặc trưng của FPN được phóng to về tỉ lệ 1/4, ghép lại, qua tích chập 3×3 và lớp phân loại. Trong đồ án, decoder dùng 512 kênh và GroupNorm. Một **đầu phụ (auxiliary head)** gắn vào tầng 3, chỉ dùng khi huấn luyện, với hàm mất mát tổng:

$$
\mathcal{L} = \mathcal{L}_{main} + 0{,}2 \cdot \mathcal{L}_{aux}
$$

Đầu phụ giúp gradient đến các tầng giữa của backbone mạnh hơn. Tổng số tham số của mô hình khoảng **233,9 triệu**, gấp gần 10 lần hai mô hình còn lại.

```mermaid
flowchart TB
    IN["Ảnh 4×512²"] --> S1["Swin tầng 1 · 192 × 128²"]
    S1 --> S2["Swin tầng 2 · 384 × 64²"]
    S2 --> S3["Swin tầng 3 · 768 × 32²"]
    S3 --> S4["Swin tầng 4 · 1536 × 16²"]
    S4 --> PPM["PPM<br/>pool 1, 2, 3, 6"]
    PPM --> F4["FPN mức 1/32"]
    F4 -->|"up + lateral"| F3["FPN mức 1/16"]
    S3 -->|"lateral 1×1"| F3
    F3 -->|"up + lateral"| F2["FPN mức 1/8"]
    S2 -->|"lateral 1×1"| F2
    F2 -->|"up + lateral"| F1["FPN mức 1/4"]
    S1 -->|"lateral 1×1"| F1
    F1 --> FUSE["Up về 1/4 · concat 4 mức<br/>→ Conv 3×3 GN ReLU → classifier"]
    F2 --> FUSE
    F3 --> FUSE
    F4 --> FUSE
    FUSE --> OUT["Logit → bilinear 512²"]
    S3 --> AUX["Auxiliary head<br/>(chỉ khi train, trọng số 0,2)"]
```

*Hình 2.6. Kiến trúc UPerNet với backbone Swin-L dùng trong Notebook 05.*

### 2.6.3. Ưu và nhược điểm

**Ưu điểm.** Năng lực biểu diễn rất lớn, được huấn luyện trước trên tập dữ liệu lớn nhất trong ba mô hình. Decoder UPerNet kết hợp ngữ cảnh toàn cục (PPM) và đa tỉ lệ (FPN). Đây là cấu hình thường đứng đầu các bảng xếp hạng phân đoạn như ADE20K.

**Nhược điểm.** Rất nặng. Mô hình cần gradient checkpointing và batch nhỏ mới vừa bộ nhớ GPU, suy luận chậm và tốn tài nguyên khi triển khai. Với dữ liệu huấn luyện chỉ vài nghìn tile, mô hình có nguy cơ **quá khớp (overfitting)** cao.

## 2.7. So sánh ba kiến trúc

*Bảng 2.4. So sánh đặc điểm của ba mô hình.*

| Tiêu chí | ResNet34-UNet | SegFormer-B2 | UPerNet Swin-L |
|---|---|---|---|
| Loại encoder | CNN | Transformer (efficient attention) | Transformer (shifted window) |
| Pretrain | ImageNet-1k | ImageNet-1k | ImageNet-22k |
| Số tham số | ~24,4M | ~27,4M | ~233,9M |
| Decoder | U-Net (skip connection) | All-MLP | UPerNet (PPM + FPN) |
| Độ phân giải dự đoán | 1/1 (đầy đủ) | 1/4 rồi nội suy | 1/4 rồi nội suy |
| Ngữ cảnh toàn cục | Hạn chế | Tốt | Tốt |
| Chi tiết đường biên | Tốt nhất | Trung bình | Khá |
| Nhu cầu dữ liệu | Thấp | Trung bình | Cao |
| Chi phí tính toán | Thấp | Thấp–trung bình | Rất cao |
| Vai trò trong đồ án | Đại diện CNN cổ điển, nhẹ | Đại diện Transformer hiệu quả | Đại diện mô hình lớn, mạnh nhất |

Ba mô hình được chọn để trả lời một câu hỏi thực tế: với lượng dữ liệu PlanetScope có nhãn hiện có, **kiến trúc lớn hơn và hiện đại hơn có thực sự tốt hơn không**, hay một CNN gọn nhẹ đã đủ? Câu trả lời được trình bày ở Chương 4.

## 2.8. Học chuyển giao và thích nghi đầu vào 4 kênh

### 2.8.1. Học chuyển giao

**Học chuyển giao (transfer learning)** là dùng lại trọng số của một mô hình đã học trên tập dữ liệu lớn (ImageNet) làm điểm khởi đầu, rồi **tinh chỉnh (fine-tune)** trên dữ liệu của bài toán mới. Các lớp đầu của mạng học những đặc trưng chung như cạnh, góc, kết cấu, có ích cho hầu hết mọi loại ảnh. Nhờ vậy mô hình hội tụ nhanh hơn và cần ít dữ liệu hơn nhiều so với huấn luyện từ đầu (from scratch). Điều này đặc biệt quan trọng khi dữ liệu nhãn ngập lụt rất hạn chế.

### 2.8.2. Chuyển lớp đầu tiên từ 3 kênh sang 4 kênh

Mô hình huấn luyện trước nhận ảnh RGB 3 kênh, còn ảnh PlanetScope có 4 kênh theo thứ tự **B, G, R, NIR**. Lớp đầu tiên (conv1 của ResNet, patch embedding của MiT và Swin) được thay bằng lớp mới 4 kênh đầu vào, khởi tạo từ trọng số cũ $W^{RGB}$ như sau:

$$
W^{new}_{:, B} = W^{RGB}_{:, B},\quad W^{new}_{:, G} = W^{RGB}_{:, G},\quad W^{new}_{:, R} = W^{RGB}_{:, R},\quad W^{new}_{:, NIR} = \frac{1}{3}\sum_{c \in \{R,G,B\}} W^{RGB}_{:, c}
$$

Ba kênh khả kiến giữ đúng trọng số pretrain, chỉ đảo thứ tự từ RGB sang BGR. Kênh NIR được khởi tạo bằng trung bình của ba kênh, nên ban đầu nó hoạt động như một kênh "độ sáng" rồi sẽ học đặc trưng riêng trong quá trình tinh chỉnh. Riêng với Swin-L, toàn bộ trọng số mới được nhân thêm hệ số 0,75. Lý do là có thêm một kênh thì tổng đầu vào của lớp tăng lên, và hệ số này giữ cho biên độ đầu ra gần với lúc pretrain.

## 2.9. Hàm mất mát

**Hàm mất mát (loss function)** đo mức độ sai lệch giữa dự đoán và nhãn thật. Quá trình huấn luyện là quá trình tìm trọng số làm hàm này nhỏ nhất. Cả ba mô hình dùng chung một hàm mất mát kết hợp **Binary Cross-Entropy** và **Dice**.

### 2.9.1. Binary Cross-Entropy

Với pixel $i$ có nhãn $y_i \in \{0,1\}$ và xác suất dự đoán $p_i = \text{sigmoid}(z_i)$:

$$
\mathcal{L}_{BCE} = -\frac{1}{N}\sum_{i=1}^{N} \Big[ y_i \log p_i + (1 - y_i)\log(1 - p_i) \Big]
$$

BCE phạt mạnh các dự đoán sai mà tự tin, và cho gradient ổn định. Trong thực tế, mô hình tính trực tiếp trên logit (`binary_cross_entropy_with_logits`) để tránh lỗi số học khi $p_i$ quá gần 0 hoặc 1. Nhược điểm của BCE là mỗi pixel có trọng số như nhau. Khi nước chỉ chiếm phần nhỏ của ảnh, lớp "không nước" lấn át quá trình học.

### 2.9.2. Dice loss

**Hệ số Dice** đo độ chồng lấp giữa vùng dự đoán và vùng thật. Dice loss (Milletari và cộng sự, 2016) dùng xác suất thay cho nhãn cứng để có thể lấy đạo hàm:

$$
\mathcal{L}_{Dice} = 1 - \frac{2\sum_i p_i y_i + \epsilon}{\sum_i p_i + \sum_i y_i + \epsilon}
$$

Dice chỉ quan tâm đến **vùng nước**: nó so phần giao với tổng hai vùng, nên không bị ảnh hưởng bởi số lượng lớn pixel nền. Hàm này cũng gần với độ đo IoU dùng để đánh giá. Nhược điểm là gradient có thể dao động mạnh khi vùng nước rất nhỏ.

### 2.9.3. Hàm mất mát kết hợp có mặt nạ

Đồ án kết hợp hai hàm với trọng số bằng nhau để tận dụng ưu điểm của cả hai: BCE cho gradient ổn định ở từng pixel, Dice xử lý mất cân bằng lớp. Điểm quan trọng là hàm mất mát **chỉ tính trên pixel hợp lệ**. Gọi $v_i \in \{0, 1\}$ là mặt nạ hợp lệ, bằng 0 ở các pixel có nhãn bỏ qua (mã 255: mây, NoData, phần đệm):

$$
\mathcal{L}_{BCE}^{mask} = \frac{\sum_i v_i \cdot \ell_{BCE}(z_i, y_i)}{\max\left(\sum_i v_i,\ 1\right)}
$$

$$
\mathcal{L}_{Dice}^{mask} = 1 - \frac{2\sum_i v_i\, p_i\, y_i + \epsilon}{\sum_i v_i\, p_i + \sum_i v_i\, y_i + \epsilon}
$$

$$
\boxed{\ \mathcal{L} = 0{,}5 \cdot \mathcal{L}_{BCE}^{mask} + 0{,}5 \cdot \mathcal{L}_{Dice}^{mask}\ }
$$

Nhờ mặt nạ $v$, mô hình không bị "dạy" điều gì ở những chỗ mà chính nhãn cũng không biết đáp án. Ví dụ, mô hình không bị phạt khi dự đoán vùng bị mây che.

## 2.10. Thuật toán tối ưu

### 2.10.1. Gradient descent và mini-batch

Ý tưởng cơ bản của **gradient descent** là cập nhật trọng số $\theta$ theo hướng ngược với gradient của hàm mất mát, với **learning rate** $\eta$ quyết định độ dài mỗi bước:

$$
\theta_{t} = \theta_{t-1} - \eta \, \nabla_\theta \mathcal{L}(\theta_{t-1})
$$

Tính gradient trên toàn bộ dữ liệu thì quá tốn kém, nên thực tế dùng **mini-batch stochastic gradient descent**: mỗi bước chỉ tính gradient trên một nhóm nhỏ mẫu (batch). Trong đồ án, batch có 8 tile. Gradient được tính tự động bằng thuật toán **lan truyền ngược (backpropagation)**, dựa trên quy tắc đạo hàm hàm hợp (chain rule).

Gradient descent thuần có hai vấn đề. Nó dao động khi bề mặt hàm mất mát có dạng "khe hẹp". Và nó dùng cùng một learning rate cho mọi tham số, trong khi mỗi tham số có thể cần tốc độ học khác nhau. Các thuật toán sau đây cải tiến hai điểm này.

### 2.10.2. Momentum và RMSProp

**Momentum** tích lũy một "vận tốc" là trung bình trượt của các gradient gần đây. Giống một quả bóng lăn xuống dốc có quán tính, nó vượt qua các vùng gồ ghề và giảm dao động:

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t
$$

**RMSProp** chuẩn hóa bước cập nhật của từng tham số theo độ lớn gần đây của gradient. Tham số có gradient lớn thì đi bước nhỏ lại, tham số có gradient nhỏ thì đi bước lớn hơn:

$$
v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2
$$

### 2.10.3. Adam

**Adam (Adaptive Moment Estimation)** (Kingma và Ba, 2015) kết hợp cả hai ý tưởng trên. Với $g_t$ là gradient ở bước $t$:

$$
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1 - \beta_1)\, g_t && \text{(moment bậc 1 — hướng đi)}\\
v_t &= \beta_2 v_{t-1} + (1 - \beta_2)\, g_t^2 && \text{(moment bậc 2 — độ lớn)}\\
\hat{m}_t &= \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t} && \text{(hiệu chỉnh độ lệch ban đầu)}\\
\theta_t &= \theta_{t-1} - \eta\,\frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
\end{aligned}
$$

Các giá trị mặc định thường dùng (và được dùng trong đồ án) là $\beta_1 = 0{,}9$, $\beta_2 = 0{,}999$, $\epsilon = 10^{-8}$. Bước hiệu chỉnh độ lệch (bias correction) cần thiết vì $m_0 = v_0 = 0$: ở những bước đầu, $m_t$ và $v_t$ bị kéo về 0, và phép chia cho $1 - \beta^t$ bù lại phần này.

### 2.10.4. AdamW

Cả ba mô hình trong đồ án dùng **AdamW** (Loshchilov và Hutter, 2019) chứ không dùng Adam nguyên bản. Sự khác biệt nằm ở **weight decay**, một kỹ thuật chống quá khớp bằng cách kéo trọng số về gần 0.

Với Adam thông thường, weight decay được cài như một phần của gradient ($g_t \leftarrow g_t + \lambda\theta$). Khi đó nó cũng bị chia cho $\sqrt{\hat{v}_t}$, nên tham số có gradient lớn lại bị phạt ít hơn, và hiệu quả điều chuẩn không đồng đều. AdamW **tách rời (decouple)** weight decay khỏi gradient và áp dụng trực tiếp lên trọng số:

$$
\theta_t = \theta_{t-1} - \eta\left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda\,\theta_{t-1}\right)
$$

Với Transformer, AdamW gần như là lựa chọn mặc định. Trong đồ án, weight decay **không áp dụng** cho bias, tham số của các lớp chuẩn hóa (BN, LN, GN) và relative position bias của Swin. Đây là các tham số không nên bị kéo về 0.

```mermaid
flowchart LR
    B["Mini-batch<br/>8 tile"] --> F["Forward<br/>→ logit"]
    F --> L["Loss<br/>0,5·BCE + 0,5·Dice<br/>(có mặt nạ)"]
    L --> BP["Backward<br/>(backpropagation)"]
    BP --> CLIP["Gradient clipping<br/>‖g‖ ≤ 1"]
    CLIP --> OPT["AdamW<br/>cập nhật θ"]
    OPT --> SCH["Scheduler<br/>cập nhật η"]
    SCH --> B
```

*Hình 2.7. Một vòng lặp huấn luyện (training step).*

### 2.10.5. Lịch learning rate

Learning rate là siêu tham số quan trọng nhất. Lớn quá thì mô hình dao động hoặc phân kỳ; nhỏ quá thì học chậm và dễ kẹt. Thay vì giữ cố định, người ta dùng **lịch learning rate (learning rate schedule)**. Đồ án dùng hai loại:

**ReduceLROnPlateau** (dùng cho ResNet34-UNet). Learning rate được giữ nguyên cho đến khi độ đo trên tập validation không cải thiện sau một số epoch (patience = 3). Khi đó nó được nhân với hệ số 0,5. Đây là cách tiếp cận "phản ứng": chỉ giảm khi thấy mô hình chững lại.

**Warmup + Cosine Annealing** (dùng cho SegFormer-B2 và Swin-L). Gọi $s$ là số bước đã thực hiện, $S_w$ là số bước warmup (bằng 1 epoch), $S$ là tổng số bước và $\eta_{min} = 0{,}01 \cdot \eta_{max}$. Hệ số nhân learning rate là:

$$
f(s) = \begin{cases}
\dfrac{s + 1}{S_w} & s < S_w \quad \text{(warmup tuyến tính)}\\[2ex]
0{,}01 + 0{,}99 \cdot \dfrac{1}{2}\left(1 + \cos\left(\pi \cdot \dfrac{s - S_w}{S - S_w}\right)\right) & s \geq S_w \quad \text{(cosine)}
\end{cases}
$$

Giai đoạn **warmup** tăng dần learning rate từ gần 0. Lý do là ở những bước đầu, decoder còn khởi tạo ngẫu nhiên nên gradient rất lớn và hỗn loạn; một learning rate lớn ngay lúc đó có thể phá hỏng trọng số pretrain của encoder. Transformer đặc biệt nhạy cảm với vấn đề này. Sau warmup, learning rate giảm mượt theo hình cosine, cho phép mô hình "dò" nhỏ dần quanh điểm tối ưu ở cuối quá trình.

```mermaid
xychart-beta
    title "Hệ số learning rate theo epoch (warmup 1 epoch + cosine, 15 epoch)"
    x-axis "epoch" [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    y-axis "f(s)" 0 --> 1.05
    line [0.0, 1.0, 0.99, 0.95, 0.89, 0.81, 0.72, 0.62, 0.51, 0.40, 0.30, 0.21, 0.13, 0.07, 0.03, 0.01]
```

*Hình 2.8. Dạng lịch warmup + cosine annealing.*

### 2.10.6. Learning rate phân tầng và đóng băng encoder

Encoder đã có trọng số pretrain tốt, còn decoder khởi tạo ngẫu nhiên. Nếu dùng chung một learning rate, hoặc decoder học quá chậm, hoặc encoder bị thay đổi quá mạnh và "quên" kiến thức pretrain. Với SegFormer và Swin-L, đồ án dùng hai kỹ thuật:

- **Learning rate phân tầng (discriminative learning rate):** encoder dùng learning rate bằng 0,1 lần của decoder.
- **Đóng băng encoder (freeze)** ở epoch đầu tiên: chỉ huấn luyện decoder, để decoder "bắt nhịp" với đặc trưng của encoder trước khi cả mạng cùng được tinh chỉnh.

## 2.11. Các kỹ thuật điều chuẩn và tăng hiệu quả huấn luyện

### 2.11.1. Chống quá khớp

**Quá khớp (overfitting)** xảy ra khi mô hình học thuộc dữ liệu huấn luyện, gồm cả nhiễu, thay vì học quy luật chung. Dấu hiệu là loss trên tập train tiếp tục giảm trong khi độ đo trên tập validation đứng yên hoặc xấu đi. Đồ án dùng các kỹ thuật sau:

- **Tăng cường dữ liệu (data augmentation):** biến đổi ngẫu nhiên ảnh huấn luyện bằng lật, xoay, thay đổi độ sáng, để mô hình thấy nhiều biến thể hơn. Chi tiết ở Chương 3.
- **Weight decay** trong AdamW (mục 2.10.4).
- **Dropout:** tắt ngẫu nhiên một phần nơ-ron khi huấn luyện. SegFormer dùng dropout 0,1 trước lớp phân loại.
- **Stochastic depth (drop path)** (Huang và cộng sự, 2016): bỏ qua ngẫu nhiên toàn bộ một khối Transformer, chỉ giữ đường residual. Mạng buộc phải học sao cho không phụ thuộc vào bất kỳ khối đơn lẻ nào. Tỉ lệ là 0,2 cho SegFormer và 0,3 cho Swin-L.
- **Dừng sớm (early stopping):** theo dõi độ đo trên validation sau mỗi epoch, lưu lại checkpoint tốt nhất, và dừng nếu sau một số epoch (patience) không có cải thiện.

### 2.11.2. Ổn định và tăng tốc huấn luyện

- **Gradient clipping:** nếu chuẩn (norm) của vector gradient vượt quá ngưỡng (1,0), gradient được thu nhỏ lại theo tỉ lệ. Kỹ thuật này tránh các bước cập nhật quá lớn làm mô hình mất ổn định, thường gặp ở Transformer.
- **Mixed precision (AMP — Automatic Mixed Precision)** (Micikevicius và cộng sự, 2018): thực hiện phần lớn phép tính ở độ chính xác 16 bit thay vì 32 bit, giúp giảm khoảng một nửa bộ nhớ và tăng tốc đáng kể trên GPU có Tensor Core. GPU T4 dùng **float16**, cần thêm **GradScaler** để nhân loss lên trước khi lan truyền ngược, tránh gradient nhỏ bị làm tròn về 0. GPU L4 hỗ trợ **bfloat16**, có dải giá trị rộng như float32 nên không cần scaler.
- **Gradient accumulation:** khi bộ nhớ chỉ đủ cho batch nhỏ, cộng dồn gradient qua nhiều batch rồi mới cập nhật trọng số. Swin-L dùng batch thật bằng 4, tích lũy 2 bước, cho **batch hiệu dụng (effective batch) bằng 8**, bằng hai mô hình còn lại.
- **Gradient checkpointing** (Chen và cộng sự, 2016): không lưu toàn bộ kết quả trung gian của lượt forward, mà tính lại khi cần trong lượt backward. Kỹ thuật này đổi thêm khoảng 30% thời gian tính toán lấy lượng bộ nhớ giảm đáng kể, và là điều kiện để Swin-L với ảnh 512×512 vừa bộ nhớ GPU.

## 2.12. Các độ đo đánh giá

### 2.12.1. Ma trận nhầm lẫn

Mọi độ đo đều xuất phát từ việc đếm bốn loại pixel. Chỉ các pixel hợp lệ được tính; pixel có nhãn 255 bị loại.

*Bảng 2.5. Ma trận nhầm lẫn (confusion matrix) cho bài toán nước / không nước.*

| | Thực tế: nước | Thực tế: không nước |
|---|---|---|
| **Dự đoán: nước** | TP (True Positive) | FP (False Positive) — báo nhầm |
| **Dự đoán: không nước** | FN (False Negative) — bỏ sót | TN (True Negative) |

### 2.12.2. Precision, Recall, F1 và IoU

$$
\text{Precision} = \frac{TP}{TP + FP}, \qquad \text{Recall} = \frac{TP}{TP + FN}
$$

$$
F1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2\,TP}{2\,TP + FP + FN}
$$

$$
\text{IoU} = \frac{|\hat{Y} \cap Y|}{|\hat{Y} \cup Y|} = \frac{TP}{TP + FP + FN}
$$

Ý nghĩa thực tế của từng độ đo:

- **Precision** trả lời: trong những pixel mô hình bảo là nước, bao nhiêu phần đúng là nước? Precision thấp nghĩa là báo động giả nhiều. Với phân tích tác động, điều đó dẫn đến đếm thừa công trình bị ngập.
- **Recall** trả lời: trong toàn bộ vùng nước thật, mô hình tìm được bao nhiêu phần? Recall thấp nghĩa là bỏ sót vùng ngập.
- **F1** là trung bình điều hòa của hai độ đo trên, chỉ cao khi cả hai cùng cao. F1 bằng đúng hệ số Dice.
- **IoU (Intersection over Union)**, hay chỉ số Jaccard, là tỉ lệ giữa phần giao và phần hợp của vùng dự đoán với vùng thật. Đây là **độ đo chính** của đồ án và của hầu hết nghiên cứu phân đoạn, vì nó phạt cả bỏ sót lẫn báo nhầm. Giữa IoU và F1 có quan hệ $\text{IoU} = F1 / (2 - F1)$, nên IoU luôn thấp hơn F1.

Đồ án **không dùng accuracy** (tỉ lệ pixel đúng). Khi nước chỉ chiếm 20% ảnh, một mô hình dự đoán toàn bộ "không nước" vẫn đạt accuracy 80% mà không có giá trị gì.

### 2.12.3. Global IoU và event-mean IoU

Có hai cách gộp kết quả trên nhiều ảnh, và chúng trả lời hai câu hỏi khác nhau:

- **Global IoU (IoU toàn cục):** cộng dồn TP, FP, FN của **mọi pixel** trong tập kiểm tra rồi mới tính IoU. Cảnh có nhiều nước đóng góp nhiều hơn. Độ đo này phản ánh chất lượng tổng thể trên toàn bộ diện tích.
- **Event-mean IoU (IoU trung bình theo sự kiện):** tính IoU riêng cho từng sự kiện lũ (hoặc từng đoạn sông), rồi lấy trung bình cộng, mỗi sự kiện có trọng số như nhau. Độ đo này phản ánh mô hình có làm tốt **đều** trên các tình huống khác nhau hay không. Một sự kiện khó sẽ kéo giá trị xuống rõ rệt. Sự kiện không có nước và mô hình cũng không dự đoán nước có IoU không xác định ($0/0$) và được loại khỏi phép trung bình, thay vì tính là 0.

Khi so sánh các nguồn dữ liệu, đồ án còn dùng **trung bình đều giữa các nguồn** (source-mean IoU): lấy global IoU của từng nguồn rồi trung bình cộng, để nguồn có nhiều tile không lấn át nguồn ít tile.

### 2.12.4. Boundary F1

Nước lũ thường có diện tích lớn, nên một mô hình có thể đạt IoU cao chỉ nhờ đoán đúng phần lõi vùng nước, dù đường biên sai lệch. Để đánh giá riêng chất lượng **đường bờ nước**, đồ án tính thêm **boundary F1**: chỉ xét các pixel nằm trong dải 2 pixel quanh đường biên của nhãn thật hoặc của dự đoán. Dải biên được tìm bằng phép giãn nở trừ phép co (dilation − erosion), cài đặt bằng max-pooling.

### 2.12.5. Chọn ngưỡng quyết định

Mô hình xuất ra xác suất, và mặc định ngưỡng là $\tau = 0{,}5$. Tuy nhiên ngưỡng tối ưu có thể khác 0,5 tùy độ cân bằng của dữ liệu. Ngưỡng thấp hơn tăng recall nhưng giảm precision, và ngược lại. Đồ án quét $\tau$ từ 0,30 đến 0,90 với bước 0,05, **chỉ trên tập validation**, chọn ngưỡng cho global IoU cao nhất, rồi áp dụng ngưỡng đó cho tập test. Tuyệt đối không chọn ngưỡng trên tập test; làm vậy sẽ khiến kết quả lạc quan hơn thực tế.

## 2.13. Phương pháp baseline: ngưỡng chỉ số NDWI

Để đánh giá học sâu mang lại cải thiện bao nhiêu, cần một **baseline** (mô hình cơ sở) không học từ dữ liệu. Đồ án dùng chỉ số **NDWI** (McFeeters, 1996), tính được trực tiếp từ hai kênh Green và NIR của PlanetScope:

$$
\text{NDWI} = \frac{\rho_{Green} - \rho_{NIR}}{\rho_{Green} + \rho_{NIR}} \in [-1, 1]
$$

Hai cách chọn ngưỡng được thử:

1. **Ngưỡng cố định** $\text{NDWI} > 0$, theo đúng đề xuất gốc.
2. **Ngưỡng Otsu** (Otsu, 1979): tự động tìm ngưỡng $t$ chia histogram NDWI thành hai lớp, sao cho phương sai giữa hai lớp lớn nhất:

$$
t^* = \arg\max_t \; \omega_0(t)\,\omega_1(t)\,\big[\mu_0(t) - \mu_1(t)\big]^2
$$

với $\omega_0, \omega_1$ là tỉ lệ pixel và $\mu_0, \mu_1$ là giá trị trung bình của hai lớp.

Baseline được đánh giá trên **cùng các tile test**, cùng mặt nạ hợp lệ và cùng hàm tính độ đo như ba mô hình học sâu. Nhờ vậy phép so sánh là công bằng.

## 2.14. Kết luận chương 2

Chương 2 đã trình bày nền tảng lý thuyết cho đồ án. Từ các thành phần cơ bản của CNN và Transformer, chương giới thiệu ba kiến trúc phân đoạn đại diện cho ba hướng thiết kế: **ResNet34-UNet** (CNN gọn nhẹ với skip connection), **SegFormer-B2** (Transformer hiệu quả với decoder MLP) và **UPerNet Swin-L** (Transformer lớn với decoder đa tỉ lệ). Quá trình huấn luyện dùng hàm mất mát **BCE + Dice có mặt nạ**, thuật toán tối ưu **AdamW** cùng các lịch learning rate và kỹ thuật điều chuẩn phù hợp với từng kiến trúc. Kết quả được đánh giá bằng **IoU** là độ đo chính, cùng F1, precision, recall và boundary F1, và được so sánh với baseline **NDWI**.

Chương tiếp theo trình bày dữ liệu và quy trình tiền xử lý để đưa dữ liệu vào các mô hình này.

---

### Tài liệu tham khảo của chương

1. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR 2016*.
2. Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *MICCAI 2015*.
3. Vaswani, A., et al. (2017). Attention is all you need. *NeurIPS 2017*.
4. Dosovitskiy, A., et al. (2021). An image is worth 16x16 words: Transformers for image recognition at scale. *ICLR 2021*.
5. Xie, E., et al. (2021). SegFormer: Simple and efficient design for semantic segmentation with Transformers. *NeurIPS 2021*.
6. Liu, Z., et al. (2021). Swin Transformer: Hierarchical Vision Transformer using shifted windows. *ICCV 2021*.
7. Xiao, T., Liu, Y., Zhou, B., Jiang, Y., & Sun, J. (2018). Unified perceptual parsing for scene understanding. *ECCV 2018*.
8. Zhao, H., Shi, J., Qi, X., Wang, X., & Jia, J. (2017). Pyramid scene parsing network. *CVPR 2017*.
9. Lin, T.-Y., et al. (2017). Feature pyramid networks for object detection. *CVPR 2017*.
10. Ioffe, S., & Szegedy, C. (2015). Batch normalization. *ICML 2015*.
11. Wu, Y., & He, K. (2018). Group normalization. *ECCV 2018*.
12. Milletari, F., Navab, N., & Ahmadi, S.-A. (2016). V-Net: Fully convolutional neural networks for volumetric medical image segmentation. *3DV 2016*.
13. Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR 2015*.
14. Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *ICLR 2019*.
15. Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic gradient descent with warm restarts. *ICLR 2017*.
16. Huang, G., et al. (2016). Deep networks with stochastic depth. *ECCV 2016*.
17. Micikevicius, P., et al. (2018). Mixed precision training. *ICLR 2018*.
18. Chen, T., Xu, B., Zhang, C., & Guestrin, C. (2016). Training deep nets with sublinear memory cost. *arXiv:1604.06174*.
19. McFeeters, S. K. (1996). The use of the Normalized Difference Water Index (NDWI) in the delineation of open water features. *International Journal of Remote Sensing*, 17(7).
20. Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Trans. SMC*, 9(1).
21. Deng, J., et al. (2009). ImageNet: A large-scale hierarchical image database. *CVPR 2009*.

> *Ghi chú khi hoàn thiện:* sơ đồ Hình 2.8 dùng cú pháp `xychart-beta` của Mermaid (cần Mermaid ≥ 10.3). Nếu trình xuất của bạn không hỗ trợ, có thể thay bằng biểu đồ vẽ từ matplotlib.
