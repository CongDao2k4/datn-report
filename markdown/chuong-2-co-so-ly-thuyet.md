# CHƯƠNG 2: CƠ SỞ LÝ THUYẾT

Chương này trình bày các kiến thức nền tảng mà đồ án sử dụng. Phần đầu nhắc lại các thành phần cơ bản của mạng nơ-ron tích chập và cơ chế self-attention của Transformer. Tiếp theo là hai kiến trúc phân đoạn được huấn luyện trong đồ án: U-Net với encoder ResNet34 và ClayV1.5 UNet Hybrid. Phần sau của chương trình bày hàm mất mát, thuật toán tối ưu (Adam, AdamW), Learning Rate, các kỹ thuật huấn luyện, các độ đo đánh giá, và cuối cùng là phương pháp baseline NDWI dùng để so sánh.

## 2.1. Các thành phần cơ bản của mạng nơ-ron tích chập

### 2.1.1. Nơ-ron, lớp và hàm kích hoạt

Một **nơ-ron nhân tạo (artificial neuron)** nhận vào vector $x$, tính tổng có trọng số rồi đưa qua một **hàm kích hoạt (activation function)** $\sigma$:

$$
y=\sigma\left( w^{\top}x+b \right)
$$

trong đó $w$ là trọng số (weight) và $b$ là độ lệch (bias). Hàm kích hoạt tạo ra tính phi tuyến. Nếu không có hàm phi tuyến, việc xếp chồng nhiều lớp tuyến tính vẫn chỉ tương đương với một ánh xạ tuyến tính duy nhất.

Ba hàm kích hoạt xuất hiện trong các mô hình của đồ án:

-   **ReLU (Rectified Linear Unit):** $\mathrm{ReLU}(x)=\max(0,x)$. Đơn giản, tính nhanh, giảm hiện tượng triệt tiêu gradient (vanishing gradient). Được dùng trong encoder ResNet34 và decoder U-Net.

-   **GELU (Gaussian Error Linear Unit):** $\mathrm{GELU}(x)=x\cdot\Phi(x)$, với $\Phi$ là hàm phân phối tích lũy của phân phối chuẩn. Đây là hàm kích hoạt trơn tương tự ReLU, thường được sử dụng trong các khối Transformer (như nhánh encoder ViT-Large của Clay v1.5).

-   **Sigmoid:** $\mathrm{sigmoid}(z)=\frac{1}{1+e^{-z}}$. Hàm này đưa một số thực bất kỳ về khoảng $(0,1)$, được sử dụng ở lớp đầu ra để chuyển đổi **logit** $z$ thành xác suất pixel thuộc lớp nước.

### 2.1.2. Lớp tích chập

Đối với dữ liệu ảnh, việc kết nối mỗi pixel với toàn bộ nơ-ron (lớp kết nối đầy đủ — fully connected) làm số lượng tham số tăng rất lớn và bỏ qua cấu trúc không gian hai chiều của ảnh. **Lớp tích chập (convolutional layer)** giải quyết vấn đề này bằng một **bộ lọc (kernel)** nhỏ, ví dụ 3×3, trượt trên toàn ảnh. Tại mỗi vị trí, bộ lọc tính tổng có trọng số của vùng lân cận:

$$
Y_{c^{'},i,j}=b_{c^{'}}+\sum_{c=1}^{C_{in}} \sum_{u=0}^{k-1} \sum_{v=0}^{k-1} W_{c^{'},c,u,v}\cdot X_{c,is+u,js+v}
$$

với $k$ là kích thước kernel và $s$ là bước trượt (stride). Hai tính chất quan trọng là **chia sẻ trọng số (weight sharing)**, tức cùng một bộ lọc dùng cho mọi vị trí, và **tính cục bộ (locality)**, tức mỗi đầu ra chỉ phụ thuộc vào một vùng nhỏ. Nhờ hai tính chất này, CNN học hiệu quả các đặc trưng như cạnh, góc, kết cấu, bất kể chúng nằm ở đâu trên ảnh.

Kích thước đầu ra theo một chiều được tính như sau, với $p$ là phần đệm (padding):

$$
H_{\mathrm{out}}=\lfloor\frac{H_{in}+2p-k}{s}\rfloor+1
$$

Kết quả của một lớp tích chập gọi là **bản đồ đặc trưng (feature map)**. Vùng ảnh đầu vào ảnh hưởng tới một pixel đầu ra gọi là **trường tiếp nhận (receptive field)**. Khi mạng đi sâu hơn và thực hiện giảm kích thước không gian (downsampling), trường tiếp nhận mở rộng dần, giúp mô hình nắm bắt ngữ cảnh trên phạm vi lớn hơn.

### 2.1.3. Giảm và tăng kích thước

-   **Giảm kích thước (downsampling)** bằng tích chập stride 2 hoặc **max pooling**, tức lấy giá trị lớn nhất trong mỗi cửa sổ. Thao tác này giảm chi phí tính toán và mở rộng trường tiếp nhận, nhưng làm mất chi tiết vị trí.

-   **Tăng kích thước (upsampling)** để đưa bản đồ đặc trưng về lại độ phân giải ảnh gốc. Cách làm có thể là **nội suy (interpolation)** song tuyến tính (bilinear) hoặc láng giềng gần nhất (nearest), hoặc **tích chập chuyển vị (transposed convolution)** có tham số học được. Các mô hình trong đồ án dùng nội suy rồi tích chập 3×3 phía sau.

### 2.1.4. Chuẩn hóa

Các lớp chuẩn hóa giúp quá trình huấn luyện ổn định và hội tụ nhanh hơn:

-   **Batch Normalization (BN)** chuẩn hóa mỗi kênh theo trung bình và phương sai của cả **batch**, rồi co giãn bằng hai tham số học được $\gamma$, $\beta$:

$$
\widehat{x}=\frac{x-{\mu}_{B}}{\sqrt{{\sigma}_B^{2}+\epsilon}}, y=\gamma\widehat{x}+\beta
$$

-   **Group Normalization (GN)** chia các kênh thành nhóm và chuẩn hóa trong từng nhóm của **từng ảnh**, nên không phụ thuộc kích thước batch. Kỹ thuật này hữu ích khi huấn luyện với kích thước batch nhỏ — mức batch khiến ước lượng thống kê của BN kém ổn định (trong đồ án, nhánh ResNet34-UNet chạy với batch hiệu dụng 8–16 nên dùng BN, còn nhánh Clay v1.5 dùng LN).

-   **Layer Normalization (LN)** chuẩn hóa theo toàn bộ vector đặc trưng của mỗi token. Đây là lựa chọn chuẩn trong các khối Transformer.

### 2.1.5. Kết nối dư (residual connection)

Khi mạng quá sâu, gradient có thể suy giảm qua từng lớp, khiến các lớp đầu gần như không học được. **ResNet** (He và cộng sự, 2016) đưa ra **kết nối dư (residual connection)**: thay vì học trực tiếp ánh xạ $H(x)$, khối mạng chỉ học phần dư $F(x)=H(x)-x$:

$$
y=F(x)+x
$$

Đường tắt $+x$ giúp gradient truyền thẳng về các lớp đầu. Nhờ đó có thể huấn luyện mạng rất sâu. Kết nối dư cũng có mặt trong mọi khối Transformer.

![Hình 2.1. Khối BasicBlock của ResNet34.](../images/chuong-2/hinh-2-1.png)

*Hình 2.1. Khối BasicBlock của ResNet34.*

## 2.2. Bài toán phân đoạn ngữ nghĩa và kiến trúc encoder–decoder

Bài toán phân đoạn ngữ nghĩa đồng thời đòi hỏi hai yêu cầu có tính đánh đổi. Thứ nhất là **ngữ cảnh rộng**, giúp phân biệt một vùng phản xạ thấp là mặt sông hay bóng công trình. Thứ hai là **chi tiết vị trí chính xác**, nhằm xác định sắc nét đường bờ nước. Việc giảm độ phân giải qua nhiều tầng giúp mở rộng ngữ cảnh nhưng lại làm suy giảm thông tin chi tiết không gian.

Kiến trúc **encoder–decoder** dung hòa hai yêu cầu này:

-   **Encoder (bộ mã hóa)**, còn gọi là **backbone**, giảm dần kích thước không gian và tăng số kênh để trích xuất đặc trưng ngữ nghĩa ở nhiều tỉ lệ (multi-scale). Thường dùng một mạng phân loại ảnh đã được **huấn luyện trước (pretrained)** trên ImageNet.

-   **Decoder (bộ giải mã)** khôi phục dần độ phân giải, kết hợp đặc trưng sâu (ngữ nghĩa) với đặc trưng nông (chi tiết) để tạo ra bản đồ dự đoán cùng kích thước với ảnh đầu vào.

Hai mô hình của đồ án đều theo khung chung này, khác nhau ở việc chỉ dùng encoder CNN thuần (ResNet34) hay kết hợp bổ sung nhánh ngữ cảnh toàn cục từ Transformer nền tảng (Clay v1.5).

![Hình 2.2. Khung encoder–decoder chung của ba mô hình. Đường nét đứt là các đặc trưng đa tỉ lệ được đưa sang decoder.](../images/chuong-2/hinh-2-2.png)

*Hình 2.2. Khung encoder–decoder chung của hai mô hình. Đường nét đứt là các đặc trưng đa tỉ lệ được đưa sang decoder.*

## 2.3. Transformer và cơ chế self-attention

### 2.3.1. Self-attention

Transformer ban đầu được thiết kế cho xử lý ngôn ngữ. Thành phần cốt lõi là **self-attention**. Đầu vào là một chuỗi $N$ **token** (vector đặc trưng) $X\in R^{N\times C}$. Mỗi token được chiếu thành ba vector: **query** $Q$, **key** $K$, **value** $V$:

$$
Q=XW_{Q}, K=XW_{K}, V=XW_{V}
$$

Trong công thức attention, $d_{k}$ là số chiều của vector key trong mỗi đầu chú ý.

$$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left( \frac{QK^{\top}}{\sqrt{d_{k}}} \right)V
$$

Mỗi token đặt câu hỏi (query), so với "nhãn" (key) của mọi token khác để xem token nào liên quan đến mình. Sau đó nó tổng hợp thông tin (value) của các token đó theo mức độ liên quan. Hệ số giữ cho giá trị tích vô hướng không quá lớn. **Multi-head attention** chạy nhiều phép attention song song với các phép chiếu khác nhau, cho phép mô hình chú ý tới nhiều kiểu quan hệ cùng lúc.

Một khối Transformer chuẩn gồm self-attention và một mạng truyền thẳng (Feed-Forward Network, FFN), mỗi phần đều có LayerNorm và kết nối dư:

$$
X^{'}=X+\mathrm{MSA}(LN(X)), X^{''}=X^{'}+\mathrm{FFN}(LN(X^{'}))
$$

### 2.3.2. Áp dụng cho ảnh và hạn chế

Transformer nguyên bản xử lý chuỗi token 1 chiều (từ trong câu), trong khi ảnh là dữ liệu 2 chiều. **Vision Transformer (ViT)** giải quyết khác biệt này bằng cách chia ảnh đầu vào thành các **mảnh (patch)** vuông cùng kích thước, trải phẳng từng mảnh và chiếu tuyến tính thành một vector, coi mỗi mảnh như một token.

Một **vị trí nhúng (position embedding)** được cộng thêm vào mỗi token để mô hình biết thứ tự không gian của các mảnh, do bản thân self-attention không phân biệt thứ tự đầu vào. Chuỗi token này sau đó được đưa qua các khối Transformer như mô tả ở trên, cho ra đặc trưng ở cùng số lượng token với đầu vào. Nhờ cơ chế self-attention toàn cục, mỗi patch có thể "nhìn" trực tiếp mọi patch khác trên ảnh ngay từ lớp đầu tiên, khác với CNN cần nhiều lớp tích chập để mở rộng trường tiếp nhận.

Tuy nhiên ViT nguyên bản có hai hạn chế với bài toán phân đoạn. Thứ nhất, chi phí attention tăng theo **bình phương số token** ($O(N^{2})$). Một ảnh 512×512 chia mảnh 4×4 cho $N = 16\,384$ token, khiến ma trận attention quá lớn. Thứ hai, ViT chỉ tạo đặc trưng ở **một tỉ lệ duy nhất**, trong khi phân đoạn cần đặc trưng đa tỉ lệ. Trong đồ án, kiến trúc lai ClayV1.5 UNet Hybrid khắc phục hạn chế này bằng cách chia ảnh 512×512 thành bốn ô 256×256 đưa qua nhánh Clay v1.5 và ghép ngữ cảnh đa tầng vào các mức sâu của encoder ResNet34.

## 2.4. Mô hình 1 — U-Net với encoder ResNet34

### 2.4.1. Kiến trúc U-Net

-   **Nhánh co (contracting path)**, tức encoder, giảm kích thước qua nhiều tầng.

-   **Nhánh mở rộng (expanding path)**, tức decoder. Ở mỗi tầng, decoder phóng to bản đồ đặc trưng lên gấp đôi rồi **ghép nối (concatenate)** với bản đồ đặc trưng cùng kích thước từ encoder qua **skip connection**, sau đó cho qua hai lớp tích chập 3×3.

Kết nối tắt (skip connection) là thành phần cốt lõi của kiến trúc U-Net. Các đặc trưng nông từ encoder lưu giữ thông tin chính xác về cạnh và đường biên vốn bị suy giảm qua các tầng giảm kích thước sâu. Ghép chúng vào decoder giúp mặt nạ đầu ra có đường bờ nước sắc nét, ngay cả với các đối tượng nhỏ chỉ vài pixel như kênh rạch.

### 2.4.2. Encoder ResNet34

Đồ án dùng U-Net trong thư viện segmentation-models-pytorch (smp), với encoder là **ResNet34** đã huấn luyện trước trên ImageNet. ResNet34 gồm một lớp tích chập 7×7 stride 2, một max pooling, và bốn tầng (stage) BasicBlock:

*Bảng 2.1. Cấu trúc encoder ResNet34 với đầu vào 512×512.*

| **Tầng** | **Thành phần**       | **Số khối** | **Số kênh** | **Kích thước đầu ra** | **Tỉ lệ** |
|------------|------------|------------|------------|------------|------------|
| Stem     | Conv 7×7, stride 2   | —           | 64          | 256×256               | 1/2       |
| Layer 1  | MaxPool + BasicBlock | 3           | 64          | 128×128               | 1/4       |
| Layer 2  | BasicBlock           | 4           | 128         | 64×64                 | 1/8       |
| Layer 3  | BasicBlock           | 6           | 256         | 32×32                 | 1/16      |
| Layer 4  | BasicBlock           | 3           | 512         | 16×16                 | 1/32      |

Decoder của smp có năm khối với số kênh lần lượt 256, 128, 64, 32, 16. Mỗi khối gồm phóng to ×2 → ghép với đặc trưng encoder tương ứng → hai lớp Conv 3×3 + BN + ReLU. Cuối cùng là một lớp tích chập 3×3 đưa ra **1 kênh logit**. Tổng số tham số khoảng **24,4 triệu**.

![Hình 2.3. Kiến trúc U-Net với encoder ResNet34 dùng trong Notebook 02.](../images/chuong-2/hinh-2-3.png)

*Hình 2.3. Kiến trúc U-Net với encoder ResNet34 dùng trong Notebook 02.*

### 2.4.3. Ưu và nhược điểm

**Ưu điểm:** kiến trúc gọn nhẹ (\~24,4 triệu tham số), hội tụ nhanh ngay cả khi dữ liệu hạn chế và vận hành thuận lợi trên GPU tầm trung (như Tesla T4). Các kết nối tắt từ encoder sang decoder kết hợp dự đoán ở độ phân giải đầy đủ giúp giữ chi tiết đường bờ nước sắc nét trên ảnh 3 m.

**Nhược điểm:** trường tiếp nhận hiệu dụng của tích chập vẫn mang tính cục bộ, nên mô hình khó tận dụng ngữ cảnh toàn ảnh để phân biệt các vùng tối dễ nhầm như bóng mây, bóng nhà cao tầng hay mặt đường nhựa trong cảnh đô thị.

## 2.5. Mô hình ResNet34-UNet kết hợp Clay v1.5 (ClayV1.5 UNet Hybrid)

### 2.5.1. Clay v1.5 — mô hình nền tảng địa không gian

**Clay v1.5** là một mô hình nền tảng địa không gian (*Geospatial Foundation Model*) sử dụng kiến trúc Vision Transformer cỡ lớn (**ViT-Large**), được huấn luyện tự giám sát trên khoảng 70 triệu ảnh chip vệ tinh đa cảm biến và phát hành mã nguồn mở theo giấy phép Apache-2.0 (Clay Foundation).

Khác với ResNet34 được tiền huấn luyện trên ảnh RGB tự nhiên (ImageNet), Clay được huấn luyện trực tiếp trên ảnh viễn thám đa phổ nên sở hữu sẵn tri thức biểu diễn về đặc trưng phổ và cấu trúc không gian của bề mặt Trái Đất.

Trong dự án này, Clay v1.5 đóng vai trò là **nhánh trích xuất ngữ cảnh bổ sung**, tích hợp song song với ResNet34-UNet và được **đóng băng hoàn toàn** trong suốt quá trình huấn luyện (không tính và không cập nhật gradient).

*Bảng 2.2. Cấu hình encoder Clay v1.5 (ViT-Large).*

| Thành phần                  | Giá trị      |
|-----------------------------|--------------|
| Kiến trúc                   | ViT-Large    |
| Số chiều đặc trưng (dim)    | 1024         |
| Số khối Transformer (depth) | 24           |
| Số head attention           | 16           |
| Kích thước patch            | 8×8          |
| Số tham số encoder          | 311,44 triệu |

Để đưa ảnh kích thước 512×512 (4 kênh theo thứ tự **B, G, R, NIR**) vào Clay, dữ liệu được xử lý theo cơ chế:

-   Chia ô theo độ phân giải: cắt thành **4 ô con** kích thước 256×256 trước khi đưa vào encoder. Toàn bộ quá trình lan truyền thuận trên nhánh này luôn chạy trong ngữ cảnh `torch.no_grad()` nhằm tiết kiệm bộ nhớ GPU.

-   Nhúng patch thích ứng bước sóng: thay vì sử dụng ma trận trọng số đầu vào cố định, lớp patch embedding của Clay tự sinh trọng số động dựa trên bước sóng từng kênh đầu vào (Blue: 0,490 µm, Green: 0,565 µm, Red: 0,665 µm, NIR: 0,865 µm).

#### 2.5.1.1. Cấu trúc bên trong encoder Clay v1.5

Encoder Clay v1.5 gồm bốn thành phần nối tiếp nhau:

**(1) Nhúng patch động theo bước sóng (Dynamic Embedding, kế thừa từ DOFA).** ViT thông thường có ma trận chiếu patch cố định, gắn chặt với số kênh và thứ tự kênh lúc pretrain. Clay thay ma trận đó bằng một mạng nhỏ **tự sinh trọng số tích chập từ bước sóng của từng kênh**:

1.  Mỗi bước sóng $\lambda_c$ (µm) được mã hoá sin–cos 1 chiều thành vector 128 chiều, sau đó đi qua một khối FC có kết nối dư (2 lớp Linear + GELU).
2.  Bốn vector bước sóng được ghép với 128 *token trọng số* học được và 1 *token bias*, rồi đưa qua một lớp Transformer nhỏ ($d = 128$, 4 head).
3.  Đầu ra ứng với mỗi kênh được chiếu `Linear(128 → 8·8·1024)` thành một nhân tích chập $8\times 8$ cho 1024 kênh ra. Token bias được chiếu `Linear(128 → 1024)` thành bias.
4.  Ảnh đầu vào được tích chập với nhân vừa sinh (stride 8), cho ra $32\times 32 = 1024$ token 1024 chiều cho mỗi ô 256×256.

Nhờ cơ chế này, cùng một encoder dùng được cho Sentinel-2, Landsat, NAIP hay PlanetScope mà không phải sửa lớp đầu. Đồ án chỉ cần khai báo bước sóng PlanetScope: B 0,490 · G 0,565 · R 0,665 · NIR 0,865 µm. Nhánh CNN thì ngược lại, phải khởi tạo kênh NIR bằng trung bình trọng số ba kênh RGB (mục 2.7).

**(2) Mã hoá vị trí có xét độ phân giải mặt đất (GSD).** Mỗi token được cộng một vector vị trí sin–cos 2D (1016 chiều), có tần số nhân với GSD. Đồ án đặt GSD = 3,0 m cho PlanetScope. Nhờ đó, cùng một khoảng cách tính bằng pixel được hiểu là các khoảng cách thực địa khác nhau với các cảm biến khác nhau. 8 chiều còn lại dành cho siêu dữ liệu thời gian (4) và toạ độ (4). **Đồ án truyền giá trị 0 cho cả 8 chiều này**: mô hình không biết ảnh chụp ở đâu, khi nào. Điều này tránh việc mô hình "học thuộc" vị trí địa lý của các sự kiện train, đồng thời ảnh từ VM gửi lên GPU node cũng không kèm siêu dữ liệu đồng nhất.

**(3) 24 khối Transformer kiểu pre-norm.** Một token CLS được thêm vào đầu chuỗi, nên mỗi ô có $N = 1025$ token. Mỗi khối thực hiện:

$$
x \leftarrow x + \mathrm{MHSA}\big(\mathrm{LN}(x)\big), \qquad x \leftarrow x + \mathrm{FFN}\big(\mathrm{LN}(x)\big)
$$

trong đó MHSA có 16 head × 64 chiều (Q, K, V không bias), còn FFN là $1024 \to 4096 \to 1024$ với GELU. Mỗi head tạo một ma trận attention $1025\times 1025$.

**(4) Chuẩn hoá đầu ra.** Đặc trưng lấy ra ở lớp nào cũng đi qua LayerNorm cuối của encoder. Sau đó token CLS bị bỏ, chỉ giữ 1024 token không gian.

*Bảng 2.3. Phân bổ tham số của encoder Clay v1.5 (đo trực tiếp).*

| Thành phần                            | Số tham số   |
|---------------------------------------|--------------|
| Nhúng patch động (mạng sinh trọng số) | 9,23 triệu   |
| 1 khối Transformer (attention + FFN)  | 12,59 triệu  |
| 24 khối Transformer                   | 302,21 triệu |
| Token CLS + LayerNorm cuối            | ~3 nghìn     |
| **Tổng encoder Clay**                 | **311,44 triệu** |

### 2.5.2. Ghép ngữ cảnh Clay vào ResNet34-UNet

Thay vì thay thế hoàn toàn encoder CNN, kiến trúc lai (ClayV1.5 UNet Hybrid) giữ nguyên khung ResNet34-UNet làm xương sống để bảo toàn khả năng bắt biên sắc nét, đồng thời bổ sung ngữ cảnh rộng từ Clay v1.5 (toàn cục trong phạm vi mỗi ô $256\times 256$ px $\approx 768\text{ m} \times 768\text{ m}$ ở GSD 3 m) tại ba mức độ phân giải sâu của encoder ($1/8$, $1/16$ và $1/32$).

![Kiến trúc mô hình lai ClayV1.5 UNet Hybrid (ResNet34-UNet + Clay v1.5)](../images/chuong-2/kien-truc-clay-unet-hybrid.png)

#### 2.5.2.1. Luồng biến đổi kích thước tensor

Đầu vào là một batch $B\times 4\times 512\times 512$ đã chuẩn hoá z-score theo nguồn dữ liệu. **Cả hai nhánh nhận cùng một tensor**, nên Clay không dùng bộ chuẩn hoá riêng lúc pretrain.

*Bảng 2.4. Luồng tensor qua nhánh Clay (chạy trong `torch.no_grad()`).*

| Bước | Phép toán                                                                                  | Kích thước đầu ra                            |
|------|--------------------------------------------------------------------------------------------|----------------------------------------------|
| 0    | Ảnh đầu vào                                                                                | $B\times 4\times 512\times 512$              |
| 1    | Chia lưới 2×2 ô 256×256 (`rearrange`); ảnh không chia hết 256 thì đệm phản xạ trước        | $4B\times 4\times 256\times 256$             |
| 2    | Nhúng patch động 8×8, stride 8                                                             | $4B\times 1024\times 1024$ (token × chiều)   |
| 3    | + vị trí GSD + siêu dữ liệu (=0), thêm CLS                                                 | $4B\times 1025\times 1024$                   |
| 4    | Qua 24 khối; lấy đầu ra khối **8, 16, 24** (chỉ số 7, 15, 23) → LN → bỏ CLS                | $3 \times [4B\times 1024\times 1024]$        |
| 5    | Reshape mỗi tầng về lưới 32×32 và **ghép 4 ô về đúng vị trí**                              | $3 \times [B\times 1024\times 64\times 64]$  |
| 6    | Nối kênh 3 tầng                                                                            | $B\times 3072\times 64\times 64$             |
| 7    | Nén: Conv1×1 → BN → GELU (mục 2.5.2.2)                                                     | $B\times 256\times 64\times 64$ = **ctx** (tỉ lệ 1/8) |
| 8    | Khi train: Dropout2d 0,1 rồi context dropout 0,3 (mục 2.5.2.4)                             | $B\times 256\times 64\times 64$              |

*Bảng 2.5. Đặc trưng của encoder ResNet34 (đo với ảnh 512×512).*

| Chỉ số tầng | Tỉ lệ | Kích thước                                      | Có ghép Clay?  |
|-------------|-------|-------------------------------------------------|----------------|
| 0           | 1/1   | $B\times 4\times 512\times 512$ (ảnh gốc, decoder không dùng) | —              |
| 1           | 1/2   | $B\times 64\times 256\times 256$                | Không          |
| 2           | 1/4   | $B\times 64\times 128\times 128$                | Không          |
| 3           | 1/8   | $B\times 128\times 64\times 64$                 | **FuseBlock**  |
| 4           | 1/16  | $B\times 256\times 32\times 32$                 | **FuseBlock**  |
| 5           | 1/32  | $B\times 512\times 16\times 16$                 | **FuseBlock**  |

#### 2.5.2.2. Trích xuất và nén bản đồ ngữ cảnh đa tầng

Đặc trưng trung gian từ nhánh Clay được trích xuất đồng thời tại ba lớp Transformer thứ **8, 16 và 24** (chỉ số 7, 15, 23). Các khối nông của ViT còn giữ nhiều thông tin phổ và vị trí cục bộ (gần với "pixel này có phải nước không"), trong khi các khối sâu mang ngữ nghĩa cảnh (sông, đô thị, đồng ruộng ngập). Bài toán phân đoạn cần cả hai, nên đồ án lấy một khối ở mỗi phần ba độ sâu — tương tự cách UPerNet/ViTDet trích xuất đặc trưng đa tầng từ ViT (Li và cộng sự, 2022).

Sau khi ghép 4 ô con về lưới $64\times 64$ và nối ba tầng theo chiều kênh thành **3072 kênh** ($3\times 1024$), bản đồ đặc trưng được đưa qua **khối nén ngữ cảnh** (`clay_proj`) gồm **Conv1×1 (3072→256, không bias) → BatchNorm2d(256) → GELU**:

$$
\mathrm{ctx} = \mathrm{GELU}\Big(\mathrm{BN}\big(W_{p} * [z_{8};\, z_{16};\, z_{24}]\big)\Big), \qquad W_p \in \mathbb{R}^{256\times 3072\times 1\times 1}
$$

-   **Conv1×1, 3072 → 256, không bias** (bias thừa vì BN ngay sau đã có tham số dịch). Số tham số: 786 432 (~0,79 triệu).
-   **BatchNorm2d(256):** ba tầng ViT có thang đo khác nhau, và phân phối đặc trưng ViT khác hẳn phân phối đặc trưng CNN mà `ctx` sẽ được ghép vào. BN đưa `ctx` về thang đo ổn định trước khi ghép.
-   **GELU:** tạo phi tuyến, cùng loại hàm kích hoạt với bên trong Clay.
-   **Vì sao 256 kênh?** Ghép trực tiếp 3072 kênh vào tầng 1/8 (chỉ 128 kênh CNN) thì ngữ cảnh lấn át đặc trưng CNN, và FuseBlock tầng 1/8 sẽ có ~3,5 triệu tham số chỉ riêng tích chập 3×3. Với 256 kênh, `ctx` có số kênh cùng cỡ với các tầng 1/8 đến 1/32 của ResNet34 (128/256/512).

Một bản đồ `ctx` duy nhất được **dùng chung cho cả ba điểm ghép**. Ở tầng 1/16 và 1/32, `ctx` được nội suy song tuyến xuống 32×32 và 16×16. Ở tầng 1/8, phép nội suy vẫn được gọi nhưng kích thước giữ nguyên 64×64.

#### 2.5.2.3. Khối ghép ngữ cảnh có điều kiện (FuseBlock)

Tại ba tỉ lệ 1/8, 1/16, 1/32 của encoder ResNet34, bản đồ ngữ cảnh $\mathrm{ctx}\in\mathbb{R}^{B\times 256\times 64\times 64}$ được nội suy về đúng kích thước không gian của đặc trưng CNN $f\in\mathbb{R}^{B\times C_f\times h\times w}$ và hòa trộn thông qua khối ghép **FuseBlock**:

$$
f' = f + \operatorname{Conv}_{1\times 1}^{\text{zero}}\left(\operatorname{ReLU}\left(\operatorname{BN}\left(\operatorname{Conv}_{3\times 3}([f \,;\, \tilde{c}])\right)\right)\right)
$$

Cụ thể, cấu trúc tuần tự gồm 5 bước:

1.  $\tilde{c} = \mathrm{Interp}_{\text{bilinear}}(\mathrm{ctx};\, h\times w)$: đồng bộ kích thước không gian của bản đồ ngữ cảnh với $f$.
2.  $u = [f;\, \tilde{c}]$: nối kênh giữa đặc trưng cục bộ CNN và ngữ cảnh từ Clay, được $C_f + 256$ kênh.
3.  $h = \mathrm{ReLU}\big(\mathrm{BN}(W_3 * u)\big)$ với $W_3$ là Conv3×3, padding 1, không bias, $C_f + 256 \to C_f$. Nhân 3×3 trộn đặc trưng cục bộ (biên, kết cấu mặt nước) với ngữ cảnh trong vùng lân cận 3×3 điểm đặc trưng.
4.  $\Delta f = W_o * h + b_o$ với $W_o$ là Conv1×1, $C_f \to C_f$, toàn bộ trọng số $W_o$ và độ lệch $b_o$ **khởi tạo bằng 0** ($\operatorname{Conv}_{1\times 1}^{\text{zero}}$).
5.  $f' = f + \Delta f$: kết nối dư.

*Bảng 2.6. FuseBlock tại ba tỉ lệ (số tham số đo trực tiếp).*

| Tầng               | $f$                      | $\tilde{c}$              | $[f;\tilde{c}]$          | $f'$                     | Tham số FuseBlock |
|--------------------|--------------------------|--------------------------|--------------------------|--------------------------|-------------------|
| 1/8 (layer2)       | $B\times 128\times 64^2$ | $B\times 256\times 64^2$ | $B\times 384\times 64^2$ | $B\times 128\times 64^2$ | 0,46 triệu        |
| 1/16 (layer3)      | $B\times 256\times 32^2$ | $B\times 256\times 32^2$ | $B\times 512\times 32^2$ | $B\times 256\times 32^2$ | 1,25 triệu        |
| 1/32 (layer4)      | $B\times 512\times 16^2$ | $B\times 256\times 16^2$ | $B\times 768\times 16^2$ | $B\times 512\times 16^2$ | 3,80 triệu        |
| **Tổng 3 FuseBlock** |                        |                          |                          |                          | **5,51 triệu**    |

Phần lớn tham số nằm ở tầng 1/32, vì tích chập 3×3 có $768\times 512\times 9 \approx 3{,}54$ triệu trọng số.

**Phân tích khởi tạo zero (Zero-Init):** ở bước 0, $W_o = 0$ và $b_o = 0$, nên $\Delta f = 0$ và $f' = f$ tại mọi tầng. **Đầu ra của mô hình lai trùng khớp với ResNet34-UNet** có cùng trọng số, đảm bảo Clay chưa thể làm hỏng các đặc trưng ImageNet đã học. Mô hình vẫn học được vì với $g = \partial L / \partial f'$:

$$
\frac{\partial L}{\partial W_o} = g\, h^{\top} \neq 0, \qquad \frac{\partial L}{\partial h} = W_o^{\top} g = 0 \ \text{(chỉ ở bước 0)}
$$

-   Ở bước đầu, chỉ $W_o, b_o$ nhận gradient vì $h \neq 0$ (đầu ra ReLU của dữ liệu thật).
-   Từ bước thứ hai, $W_o \neq 0$ nên gradient chảy ngược vào $W_3$, BN và khối nén `clay_proj`.
-   Mức đóng góp của Clay tăng dần từ 0, **chỉ khi quá trình tối ưu thấy ngữ cảnh giúp giảm mất mát**. Kỹ thuật này tương tự "zero convolution" trong ControlNet (Zhang và cộng sự, 2023).

**Tại sao nối kênh rồi tích chập, thay vì cộng thẳng `ctx` vào `f`?** Phép cộng $f + \mathrm{proj}(\mathrm{ctx})$ buộc ngữ cảnh tác động như nhau ở mọi vị trí bất kể đặc trưng CNN tại đó là gì. Nối kênh rồi tích chập 3×3 cho phép **lượng điều chỉnh $\Delta f$ phụ thuộc vào cả $f$ lẫn `ctx`** (tính "có điều kiện"): cùng một pixel tối, nếu ngữ cảnh là "đô thị" thì có thể là bóng nhà, còn nếu ngữ cảnh là "đồng bằng ngập" thì nhiều khả năng là nước.

**Tại sao chỉ ghép ở 1/8, 1/16, 1/32?** Patch của Clay là 8×8 nên **độ phân giải gốc cao nhất của `ctx` là 1/8**. Phóng `ctx` lên 1/4 hay 1/2 không thêm chi tiết biên mà chỉ tốn thêm VRAM. Đồng thời, các tầng 1/2 và 1/4 của ResNet34 chuyên bắt cạnh và chi tiết nhỏ (sông hẹp, mép nước); giữ nguyên chúng giúp các skip connection tầng nông của U-Net không bị nhiễu bởi ngữ cảnh thô.

#### 2.5.2.4. Điều chuẩn nhánh ngữ cảnh

Hai dạng dropout được áp **liên tiếp** lên `ctx` (chỉ khi huấn luyện):

1.  **Dropout theo kênh (`Dropout2d`, $p_c = 0{,}1$):** mỗi kênh trong 256 kênh của mỗi mẫu bị tắt toàn bộ bản đồ với xác suất 0,1; các kênh còn lại được nhân $1/(1-p_c)$. Mô hình không thể dựa vào một vài kênh ngữ cảnh riêng lẻ.
2.  **Context dropout theo mẫu ($p_s = 0{,}3$):** với mỗi mẫu $i$ trong batch, rút $m_i \sim \mathrm{Bernoulli}(1-p_s)$:

$$
\mathrm{ctx}_i \leftarrow \frac{m_i}{1-p_s}\,\mathrm{ctx}_i
$$

Khoảng 30% mẫu train **không có ngữ cảnh Clay**: khi đó $\tilde{c} = 0$, FuseBlock chỉ còn nhìn thấy $f$. Hệ số $1/(1-p_s)$ (inverted dropout) giữ kỳ vọng của `ctx` không đổi, nên lúc suy luận chỉ cần tắt dropout mà không phải chỉnh thang đo. Mục đích là buộc nhánh ResNet34 học tốt đặc trưng độc lập, không "lười" phụ thuộc hoàn toàn vào Clay — điều quan trọng vì Clay đóng băng và chưa từng thấy ảnh 8-bit đã giãn màu của FloodPlanet.

#### 2.5.2.5. Decoder U-Net và đường đi của ngữ cảnh

Decoder giữ nguyên kiến trúc U-Net của `segmentation-models-pytorch` với số kênh (256, 128, 64, 32, 16). Mỗi khối decoder thực hiện phóng ×2 (nearest), nối với skip cùng tỉ lệ, rồi 2 lần Conv3×3–BN–ReLU.

*Bảng 2.7. Các khối decoder (ảnh 512×512).*

| Khối | Đầu vào                       | Skip ghép vào                         | Đầu ra                       |
|------|-------------------------------|---------------------------------------|------------------------------|
| D1   | $f'_5$ (512 kênh, 16×16) → ×2 | $f'_4$ (256, 32×32) — **đã ghép Clay** | 256 × 32×32                  |
| D2   | ×2                            | $f'_3$ (128, 64×64) — **đã ghép Clay** | 128 × 64×64                  |
| D3   | ×2                            | $f_2$ (64, 128×128)                   | 64 × 128×128                 |
| D4   | ×2                            | $f_1$ (64, 256×256)                   | 32 × 256×256                 |
| D5   | ×2                            | —                                     | 16 × 512×512                 |
| Head | Conv3×3, 16 → 1               | —                                     | logit $B\times 1\times 512\times 512$ |

Như vậy, ngữ cảnh Clay đi vào decoder qua **ba đường**: bottleneck $f'_5$ và hai skip $f'_4$, $f'_3$. Hai skip tầng nông $f_1$, $f_2$ giữ nguyên đặc trưng CNN để khôi phục biên. Decoder và head có 3,15 triệu tham số.

#### 2.5.2.6. Quy mô tham số và chi phí tính toán

*Bảng 2.8. Phân bổ tham số của ClayV1.5 UNet Hybrid (đo trực tiếp).*

| Khối                     | Tham số          | Trạng thái                                                |
|--------------------------|------------------|-----------------------------------------------------------|
| Encoder ResNet34 (4 kênh) | 21,29 triệu     | Huấn luyện (LR ×0,2; đóng băng epoch 1 của giai đoạn 1)   |
| Decoder U-Net + head     | 3,15 triệu       | Huấn luyện                                                |
| Khối nén `clay_proj`     | 0,79 triệu       | Huấn luyện                                                |
| 3 FuseBlock              | 5,51 triệu       | Huấn luyện                                                |
| **Phần huấn luyện được** | **30,73 triệu**  |                                                           |
| Encoder Clay v1.5        | 311,44 triệu     | **Đóng băng** (không lưu vào checkpoint)                  |
| **Tổng**                 | **342,18 triệu** |                                                           |

So với ResNet34-UNet thuần (24,44 triệu), mô hình lai **chỉ thêm 6,29 triệu tham số học được** (`clay_proj` + FuseBlock). Lợi ích còn lại đến từ tri thức đóng băng của Clay.

*Bảng 2.9. Chi phí tính toán một lượt forward trên một tile 512×512 (FLOPs đo bằng `torch.utils.flop_counter`).*

| Nhánh                                | FLOPs/tile   | Tỉ lệ |
|--------------------------------------|--------------|-------|
| ResNet34-UNet                        | ~63 GFLOP    | 1×    |
| Encoder Clay (4 ô 256×256, 24 khối)  | ~2 892 GFLOP | ~46×  |
| **ClayV1.5 UNet Hybrid**             | **~2,96 TFLOP** | **~47×** |

Gần như toàn bộ chi phí tính toán nằm ở nhánh Clay dù Clay không được huấn luyện. Vì vậy, quá trình huấn luyện cần GPU L4 (`bfloat16`) thay vì T4; checkpoint chỉ lưu ~31 triệu tham số học được còn Clay được nạp lại từ tệp `clay-v1.5-encoder.pt` (~1,25 GB); và trên GPU node (T4, `float16`), suy luận chậm hơn ResNet34-UNet nhiều lần — đây cũng là lý do hệ thống giữ ResNet34-UNet làm mô hình dự phòng.

#### 2.5.2.7. Mã giả lượt lan truyền thuận (forward)

```text
Input: x ∈ R^{B×4×512×512}  (đã chuẩn hoá z-score theo nguồn)

# Nhánh CNN
f1..f5 ← ResNet34Encoder(x)                 # 1/2 … 1/32

# Nhánh Clay (no_grad, đóng băng)
chips  ← split_2x2(x)                       # 4B×4×256×256
z7,z15,z23 ← ClayEncoder(chips, waves=BGRN, gsd=3.0, meta=0)
Z      ← concat(merge_2x2(z7), merge_2x2(z15), merge_2x2(z23))   # B×3072×64×64
ctx    ← GELU(BN(Conv1x1(Z)))               # B×256×64×64
if training:
    ctx ← Dropout2d(ctx, 0.1)
    ctx ← SampleDrop(ctx, 0.3)              # nhân m_i/(1-0.3)

# Ghép
for k in {3,4,5}:
    c   ← bilinear(ctx, size(f_k))
    f_k ← f_k + Conv1x1_zero(ReLU(BN(Conv3x3([f_k; c]))))

# Decoder
logit ← SegHead(UNetDecoder(f1, f2, f3, f4, f5))   # B×1×512×512
```

### 2.5.3. Ưu và nhược điểm của mô hình ClayV1.5 UNet Hybrid

| Ưu điểm | Nhược điểm |
|---|---|
| **Bảo toàn chi tiết đường biên:** Giữ nguyên cấu trúc skip connection tầng nông (1/2, 1/4) của U-Net nên ranh giới vùng nước vẫn sắc nét. | **Chi phí suy luận và huấn luyện cao:** Dù đóng băng, encoder 311,44 triệu tham số vẫn phải chạy lan truyền thuận đầy đủ (~2,96 TFLOP/tile, gấp ~47× ResNet34-UNet), làm tăng đáng kể VRAM và thời gian suy luận. |
| **Khởi tạo an toàn:** Cơ chế $\operatorname{Conv}_{1\times 1}^{\text{zero}}$ đảm bảo mô hình khởi đầu tương đương ResNet34-UNet thuần, chỉ tiếp nhận ngữ cảnh Clay khi giúp giảm mất mát. | **Ngữ cảnh bị giới hạn trong từng ô 256×256 px:** Self-attention chỉ chạy độc lập trong mỗi ô (~768 m × 768 m ở GSD 3 m) khi cắt tile 512×512 thành 4 ô con; bốn ô không trao đổi thông tin trong Clay mà chỉ trộn lại ở FuseBlock/decoder, dễ tạo bất liên tục tại đường nối giữa các ô. |
| **Khái quát hóa tốt hơn:** Tri thức tiền huấn luyện từ ~70 triệu ảnh vệ tinh giúp cải thiện khả năng nhận diện trên các sự kiện ngập lụt hoặc khu vực địa lý mới (đặc biệt vùng đô thị). | **Không dùng siêu dữ liệu thời gian và vị trí:** Truyền 0 cho 8 chiều thời gian/toạ độ để tránh học thuộc địa điểm sự kiện, nhưng bỏ qua một phần thông tin mà Clay được pretrain để khai thác. |
| **Ít tham số học thêm:** Chỉ thêm 6,29 triệu tham số huấn luyện so với ResNet34-UNet, dễ lưu checkpoint nhỏ gọn (~31 triệu tham số). | **Khác biệt chuẩn hoá và đóng băng hoàn toàn:** Clay nhận cùng tensor z-score theo nguồn với CNN (khác chuẩn hoá lúc pretrain và khác ảnh 8-bit giãn màu của FloodPlanet). Việc đóng băng toàn bộ Clay (do mở 2 khối cuối ở v1 gây overfit nhanh) khiến phần thích nghi miền dồn hết vào `clay_proj` và FuseBlock. Ngoài ra, thu nhỏ `ctx` từ 64×64 xuống 16×16 bằng nội suy song tuyến không chống răng cưa có thể làm mất một phần thông tin ở tầng 1/32, đồng thời phát sinh thêm siêu tham số cần tinh chỉnh. |

## 2.6. So sánh hai kiến trúc

*Bảng 2.10. So sánh đặc điểm của hai mô hình.*

| **Tiêu chí**         | **ResNet34-UNet**         | **ClayV1.5 UNet Hybrid**                                                |
|----------------------|---------------------------|-------------------------------------------------------------------------|
| Loại encoder         | CNN                       | CNN (ResNet34) + ngữ cảnh Clay v1.5                                     |
| Pretrain             | ImageNet-1k               | ImageNet-1k (nhánh CNN) + Clay v1.5 (~70 triệu ảnh vệ tinh)             |
| Số tham số           | ~24,44M                   | 342,18M (~30,73M huấn luyện; 311,44M Clay đóng băng)                    |
| Decoder              | U-Net (skip connection)   | U-Net (skip connection)                                                 |
| Độ phân giải dự đoán | 1/1 (đầy đủ)              | 1/1 (đầy đủ, qua decoder U-Net không đổi)                               |
| Ngữ cảnh             | Cục bộ (hạn chế)          | Rộng trong phạm vi ô 256×256 px (~768 m × 768 m, từ Clay)               |
| Chi tiết đường biên  | Tốt nhất                  | Tốt                                                                     |
| Nhu cầu dữ liệu      | Thấp                      | Thấp – trung bình                                                       |
| Chi phí tính toán    | Thấp (~63 GFLOP/tile)     | **Cao (~2,96 TFLOP/tile, gấp ~47×)**                                    |
| Vai trò trong đồ án  | Đại diện CNN cổ điển, nhẹ | Đại diện kết hợp Transformer nền tảng địa không gian cho ảnh vệ tinh    |

Hai mô hình được chọn để trả lời một câu hỏi thực tế: với lượng dữ liệu PlanetScope có nhãn hiện có, **các kiến trúc Transformer cho địa không gian và quy mô lớn có vượt trội hơn không**, hay một kiến trúc CNN gọn nhẹ vẫn đáp ứng hiệu quả yêu cầu bài toán?

## 2.7. Học chuyển giao và thích nghi đầu vào 4 kênh

### 2.7.1. Học chuyển giao

**Học chuyển giao (transfer learning)** là dùng lại trọng số của một mô hình đã học trên tập dữ liệu lớn làm điểm khởi đầu, rồi **tinh chỉnh (fine-tune)** trên dữ liệu của bài toán mới. Các lớp đầu của mạng học những đặc trưng chung như cạnh, góc, kết cấu, có ích cho hầu hết mọi loại ảnh. Nhờ vậy mô hình hội tụ nhanh hơn và cần ít dữ liệu hơn nhiều so với huấn luyện từ đầu (from scratch). Điều này đặc biệt quan trọng khi dữ liệu nhãn ngập lụt hạn chế.

### 2.7.2. Chuyển lớp đầu tiên từ 3 kênh sang 4 kênh

Mô hình huấn luyện trước nhận ảnh RGB 3 kênh, còn ảnh PlanetScope có 4 kênh theo thứ tự **B, G, R, NIR**. Lớp đầu tiên (lớp conv1 của nhánh ResNet34) được thay bằng lớp mới 4 kênh đầu vào, khởi tạo từ trọng số cũ $W^{\mathrm{RGB}}$ như sau:

$$
W_{:,B}^{\mathrm{new}}\ =W_{:,B}^{\mathrm{RGB}}, W_{:,G}^{\mathrm{new}}=W_{:,G}^{\mathrm{RGB}},\ W_{:,R}^{\mathrm{new}}\ =W_{:,R}^{\mathrm{RGB}}, W_{:,\mathrm{NIR}}^{\mathrm{new}}=\frac{1}{3}\sum_{c\in\{R,G,B\}} W_{:,c}^{\mathrm{RGB}}
$$

Ba kênh khả kiến giữ đúng trọng số pretrain, chỉ đảo thứ tự từ RGB sang BGR. Kênh NIR được khởi tạo bằng trung bình của ba kênh, nhờ đó ở giai đoạn đầu kênh này đóng vai trò tương đương kênh cường độ sáng trung bình trước khi tự thích nghi với đặc trưng phổ cận hồng ngoại trong quá trình tinh chỉnh. Cách thích nghi này chỉ áp dụng cho nhánh CNN; nhánh Clay không cần vì tự sinh patch embedding theo bước sóng khai báo.

## 2.9. Hàm mất mát

### 2.9.1. Binary Cross-Entropy

Với pixel $i$ có nhãn $y_{i}\in\{0,1\}$ và xác suất dự đoán $p_{i}=\mathrm{sigmoid}(z_{i})$:

Trong công thức BCE, $N$ là số pixel được tính trung bình.

$$
L_{\mathrm{BCE}}=-\frac{1}{N}\sum_{i=1}^{N} \left[ y_{i}\log(p_{i})+(1-y_{i})\log(1-p_{i}) \right]
$$

BCE phạt nặng các dự đoán sai có độ tin cậy cao và cung cấp gradient ổn định. Trong thực tế, mô hình tính trực tiếp trên logit (**binary_cross_entropy_with_logits**) để tránh lỗi số học khi $p_{i}$ quá gần 0 hoặc 1. Nhược điểm của BCE là mỗi pixel có trọng số như nhau. Khi lớp nước chỉ chiếm tỉ lệ nhỏ trong ảnh, lớp nền không nước có thể chi phối giá trị hàm mất mát.

### 2.9.2. Dice loss

$$
L_{\mathrm{Dice}}=1-\frac{2\sum_{i} p_{i}y_{i}+\epsilon}{\sum_{i} p_{i}+\sum_{i} y_{i}+\epsilon}
$$

Trong biểu thức Dice, $\epsilon=10^{-6}$ ổn định phép chia. Chỉ số tổng chạy qua các pixel trong batch.

Dice tập trung đánh giá trực tiếp **vùng nước** thông qua tỉ lệ giữa phần giao và tổng diện tích hai vùng dự đoán — nhãn thật, nên ít bị ảnh hưởng bởi số lượng lớn pixel nền. Hàm này cũng gần với độ đo IoU dùng để đánh giá. Nhược điểm là gradient có thể dao động mạnh khi vùng nước rất nhỏ.

### 2.9.3. Hàm mất mát kết hợp có mặt nạ

Đồ án kết hợp hai hàm với trọng số bằng nhau để tận dụng ưu điểm của cả hai: BCE cho gradient ổn định ở từng pixel, Dice xử lý mất cân bằng lớp. Điểm quan trọng là hàm mất mát **chỉ tính trên pixel hợp lệ**. Gọi $v_{i}\in\{0,1\}$ là mặt nạ hợp lệ, bằng 0 ở các pixel có nhãn bỏ qua (mã 255: mây, NoData, phần đệm):

$$
L_{\mathrm{BCE}}^{\mathrm{mask}}=\frac{\sum_{i} v_{i}\cdot{\ell}_{\mathrm{BCE}}(z_{i},y_{i})}{\max\left( \sum_{i} v_{i},1 \right)}
$$

$$
L_{\mathrm{Dice}}^{\mathrm{mask}}=1-\frac{2\sum_{i} v_{i}p_{i}y_{i}+\epsilon}{\sum_{i} v_{i}p_{i}+\sum_{i} v_{i}y_{i}+\epsilon}
$$

$$
L=0{,}5\cdot L_{\mathrm{BCE}}^{\mathrm{mask}}+0{,}5\cdot L_{\mathrm{Dice}}^{\mathrm{mask}}
$$

Nhờ mặt nạ $v$, các vị trí không có nhãn xác định được loại trừ hoàn toàn khỏi quá trình tính hàm mất mát và lan truyền ngược; chẳng hạn, mô hình không bị tính sai số trên các vùng bị mây che phủ.

## 2.10. Thuật toán tối ưu

### 2.10.1. Gradient descent và mini-batch

Ý tưởng cơ bản của **gradient descent** là cập nhật trọng số $\theta$ theo hướng ngược với gradient của hàm mất mát, với **learning rate** $\eta$ quyết định độ dài mỗi bước:

$$
{\theta}_{t}={\theta}_{t-1}-\eta\,{\nabla}_{\theta}L({\theta}_{t-1})
$$

Do việc tính gradient trên toàn bộ tập dữ liệu đòi hỏi chi phí tính toán rất lớn, thực tế thường sử dụng **mini-batch stochastic gradient descent**: mỗi bước chỉ tính gradient trên một nhóm nhỏ mẫu (batch). Trong đồ án, batch hiệu dụng là 16 tile với **ResNet34-UNet** và 8 tile với **ClayV1.5 UNet Hybrid**. Gradient được tính tự động bằng thuật toán lan truyền ngược (backpropagation), dựa trên quy tắc đạo hàm hàm hợp (chain rule).

Gradient descent thuần có hai vấn đề. Nó dao động khi bề mặt hàm mất mát có dạng "khe hẹp". Và nó dùng cùng một learning rate cho mọi tham số, trong khi mỗi tham số có thể cần tốc độ học khác nhau. Các thuật toán sau đây cải tiến hai điểm này.

### 2.10.2. Momentum và RMSProp

Momentum lấy trung bình trượt của gradient $g_{t}$ tại bước $t$.

$$
m_{t}={\beta}_{1}m_{t-1}+(1-{\beta}_{1})g_{t}
$$

RMSProp lấy trung bình trượt của bình phương gradient.

$$
v_{t}={\beta}_{2}v_{t-1}+(1-{\beta}_{2})g_t^{2}
$$

### 2.10.3. Adam

Adam dùng cả moment bậc nhất và bậc hai, rồi hiệu chỉnh độ lệch trước khi cập nhật trọng số.

$$
m_{t}={\beta}_{1}m_{t-1}+(1-{\beta}_{1})g_{t},v_{t}={\beta}_{2}v_{t-1}+(1-{\beta}_{2})g_t^{2},{\widehat{m}}_{t}=\frac{m_{t}}{1-{\beta}_1^{t}},{\widehat{v}}_{t}=\frac{v_{t}}{1-{\beta}_2^{t}},{\theta}_{t}={\theta}_{t-1}-\eta\frac{{\widehat{m}}_{t}}{\sqrt{{\widehat{v}}_{t}}+\epsilon}
$$

Các giá trị mặc định thường dùng (và được dùng trong đồ án) là ${\beta}_{1}=0{,}9$, ${\beta}_{2}=0{,}999$, $\epsilon=10^{-8}$. Bước hiệu chỉnh độ lệch (bias correction) cần thiết vì $m_{0}=v_{0}=0$: ở những bước đầu, $m_{t}$ và $v_{t}$ bị kéo về 0, và phép chia cho $1-{\beta}_1^{t}$ và $1-{\beta}_{2}^{t}$ tương ứng giúp hiệu chỉnh độ lệch.

### 2.10.4. AdamW

Cả hai mô hình trong đồ án dùng **AdamW** (Loshchilov và Hutter, 2019) thay vì Adam nguyên bản. Sự khác biệt nằm ở **weight decay**, một kỹ thuật chống quá khớp bằng cách kéo trọng số về gần 0.

Với Adam thông thường, weight decay được cài như một phần của gradient ($g_{t}\leftarrow g_{t}+\lambda\theta$). Khi đó nó cũng bị chia cho $\sqrt{{\widehat{v}}_{t}}$, nên tham số có gradient lớn lại bị phạt ít hơn, và hiệu quả điều chuẩn không đồng đều. AdamW **tách rời (decouple)** weight decay khỏi gradient và áp dụng trực tiếp lên trọng số:

$$
{\theta}_{t}={\theta}_{t-1}-\eta\left( \frac{{\widehat{m}}_{t}}{\sqrt{{\widehat{v}}_{t}}+\epsilon}+\lambda\,{\theta}_{t-1} \right)
$$

Với các kiến trúc kết hợp Transformer và khối ghép ngữ cảnh, AdamW là lựa chọn tiêu chuẩn. Trong đồ án, cả ResNet34-UNet và ClayV1.5 UNet Hybrid đều sử dụng AdamW với weight decay nhằm kiểm soát độ lớn trọng số trong quá trình tinh chỉnh.

![Hình 2.7. Một vòng lặp huấn luyện (training step).](../images/chuong-2/hinh-2-7.png)

*Hình 2.7. Một vòng lặp huấn luyện (training step).*

### 2.10.5. Lịch learning rate

Tốc độ học (learning rate) là siêu tham số có ảnh hưởng lớn đến quá trình tối ưu: giá trị quá lớn dễ gây dao động hoặc phân kỳ, trong khi giá trị quá nhỏ làm tốc độ hội tụ chậm và dễ dừng tại cực tiểu cục bộ kém. Thay vì giữ cố định, các mô hình sử dụng **lịch learning rate (learning rate schedule)**. Đồ án dùng hai loại:

Với ResNet34-UNet, ReduceLROnPlateau giảm learning rate khi độ đo trên tập xác thực không cải thiện qua nhiều epoch.

Với ClayV1.5 UNet Hybrid, $s$ là chỉ số bước cập nhật, $S_{w}$ là số bước warmup và $S$ là tổng số bước. Learning rate tại bước đó là $\eta(s)={\eta}_{\max}f(s)$, với ${\eta}_{\min}=0{,}01\,{\eta}_{\max}$.

$$
f(s)=\begin{cases} \dfrac{s+1}{S_{w}}, & s<S_{w} \\[4pt] 0{,}01+\dfrac{0{,}99}{2}\left[ 1+\cos\left( \pi\dfrac{s-S_{w}}{S-S_{w}} \right) \right], & S_{w}\leq s\leq S \end{cases}
$$

Giai đoạn **warmup** tăng dần learning rate từ gần 0. Nguyên nhân là ở các bước cập nhật đầu tiên, decoder được khởi tạo ngẫu nhiên nên tạo ra gradient có biên độ lớn và biến thiên mạnh; nếu sử dụng tốc độ học lớn ngay từ đầu, các trọng số tiền huấn luyện của encoder dễ bị sai lệch. Transformer đặc biệt nhạy cảm với vấn đề này. Sau giai đoạn warmup, tốc độ học suy giảm mượt theo hàm cosine, giúp quá trình tối ưu hội tụ tinh dần quanh điểm tối ưu ở giai đoạn cuối.

![Hình 2.8. Dạng lịch warmup + cosine annealing.](../images/chuong-2/hinh-2-8.png)

*Hình 2.8. Dạng lịch warmup + cosine annealing.*

### 2.10.6. Learning rate phân tầng và đóng băng encoder

Encoder đã có trọng số pretrain tốt, còn decoder khởi tạo ngẫu nhiên. Nếu dùng chung một learning rate, hoặc decoder học quá chậm, hoặc trọng số encoder bị cập nhật quá mạnh làm suy giảm các biểu diễn đã học trong giai đoạn tiền huấn luyện. Với ClayV1.5 UNet Hybrid, đồ án dùng hai kỹ thuật:

-   **Learning rate phân tầng (discriminative learning rate):** encoder dùng learning rate bằng 0,2 lần của decoder.

-   **Đóng băng encoder (freeze)** ở epoch đầu tiên: chỉ huấn luyện decoder, nhằm giúp decoder thích nghi bước đầu với không gian đặc trưng của encoder trước khi cả mạng cùng được tinh chỉnh.

## 2.11. Các kỹ thuật điều chuẩn và tăng hiệu quả huấn luyện

### 2.11.1. Chống quá khớp

-   **Tăng cường dữ liệu (data augmentation):** biến đổi ngẫu nhiên ảnh huấn luyện bằng lật, xoay, thay đổi độ sáng, nhằm tăng tính đa dạng dữ liệu huấn luyện và cải thiện khả năng tổng quát hóa. Chi tiết ở Chương 3.

-   **Weight decay** trong AdamW (mục 2.10.4).

-   **Dropout:** tắt ngẫu nhiên một phần nơ-ron khi huấn luyện. Trong đồ án, ClayV1.5 UNet Hybrid áp dụng context dropout 0,3 và Dropout2d 0,1 trên nhánh ngữ cảnh Clay để tránh phụ thuộc quá mức vào một nhánh.

-   **Stochastic depth (drop path)** (Huang và cộng sự, 2016): bỏ qua ngẫu nhiên toàn bộ một khối Transformer, chỉ giữ đường residual. Mạng buộc phải học sao cho không phụ thuộc vào bất kỳ khối đơn lẻ nào. Kỹ thuật này thường dùng trong các mạng Transformer sâu để tăng khả năng tổng quát hóa.

-   **Dừng sớm (early stopping):** theo dõi độ đo trên validation sau mỗi epoch, lưu lại checkpoint tốt nhất, và dừng nếu sau một số epoch (patience) không có cải thiện.

### 2.11.2. Ổn định và tăng tốc huấn luyện

-   **Gradient clipping:** nếu chuẩn (norm) của vector gradient vượt quá ngưỡng (1,0), gradient được thu nhỏ lại theo tỉ lệ. Kỹ thuật này tránh các bước cập nhật quá lớn làm mô hình mất ổn định, thường gặp ở Transformer.

-   **Mixed precision (AMP — Automatic Mixed Precision)** (Micikevicius và cộng sự, 2018): thực hiện phần lớn phép tính ở độ chính xác 16 bit thay vì 32 bit, giúp giảm khoảng một nửa bộ nhớ và tăng tốc đáng kể trên GPU có Tensor Core. GPU T4 dùng **float16**, cần thêm **GradScaler** để nhân loss lên trước khi lan truyền ngược, tránh gradient nhỏ bị làm tròn về 0. GPU L4 hỗ trợ **bfloat16**, có dải giá trị rộng như float32 nên không cần scaler.

-   **Gradient accumulation:** khi bộ nhớ chỉ đủ cho batch nhỏ, cộng dồn gradient qua nhiều batch rồi mới cập nhật trọng số. Trong đồ án, ResNet34-UNet (batch 16 trên T4) và ClayV1.5 UNet Hybrid (batch 8 trên L4) đều vừa bộ nhớ GPU nên không cần tích lũy gradient.

-   **Gradient checkpointing** (Chen và cộng sự, 2016): không lưu toàn bộ kết quả trung gian của lượt forward, mà tính lại khi cần trong lượt backward. Kỹ thuật này đổi thêm khoảng 30% thời gian tính toán lấy lượng bộ nhớ giảm đáng kể, đặc biệt hữu ích với các mạng kích thước lớn; trong đồ án, nhánh Clay v1.5 được đóng băng hoàn toàn (torch.no_grad()) nên không cần kích hoạt kỹ thuật này.

## 2.12. Các độ đo đánh giá

### 2.12.1. Confusion Matrix

Mọi độ đo đều xuất phát từ việc đếm bốn loại pixel. Chỉ các pixel hợp lệ được tính; pixel có nhãn 255 bị loại.

*Bảng 2.11. Ma trận nhầm lẫn (confusion matrix) cho bài toán nước / không nước.*

|                         | **Thực tế: nước**            | **Thực tế: không nước**        |
|------------------------|------------------------|------------------------|
| **Dự đoán: nước**       | TP (True Positive)           | FP (False Positive) — báo nhầm |
| **Dự đoán: không nước** | FN (False Negative) — bỏ sót | TN (True Negative)             |

### 2.12.2. Precision, Recall, F1 và IoU

$$
\mathrm{Precision}=\frac{TP}{TP+FP}, \mathrm{Recall}=\frac{TP}{TP+FN}
$$

$$
F1=\frac{2\cdot\mathrm{Precision}\cdot\mathrm{Recall}}{\mathrm{Precision}+\mathrm{Recall}}=\frac{2TP}{2TP+FP+FN}
$$

$$
\mathrm{IoU}=\frac{\mid\widehat{Y}\cap Y\mid}{\mid\widehat{Y}\cup Y\mid}=\frac{TP}{TP+FP+FN}
$$

Ý nghĩa thực tế của từng độ đo:

-   **Precision** đo tỉ lệ pixel thực sự là nước trong tổng số pixel được mô hình dự đoán là nước. Precision thấp phản ánh tỉ lệ dương tính giả cao, dẫn tới ước tính vượt mức số công trình bị ngập trong khâu phân tích tác động.

-   **Recall** đo tỉ lệ pixel nước được mô hình phát hiện đúng trên tổng số pixel nước thực tế. Recall thấp phản ánh tỉ lệ bỏ sót vùng ngập cao.

-   **F1** là trung bình điều hòa của hai độ đo trên, chỉ cao khi cả hai cùng cao. F1 bằng đúng hệ số Dice.

-   **IoU (Intersection over Union)**, hay chỉ số Jaccard, là tỉ lệ giữa phần giao và phần hợp của vùng dự đoán với vùng thật. Đây là **độ đo chính** của đồ án và của hầu hết nghiên cứu phân đoạn, vì nó phạt cả bỏ sót lẫn báo nhầm. Giữa IoU và F1 có quan hệ $\mathrm{IoU}=\frac{F1}{2-F1}$, nên IoU luôn thấp hơn F1.

Đồ án **không dùng accuracy** (tỉ lệ pixel đúng). Khi nước chỉ chiếm 20% ảnh, một mô hình suy biến dự đoán toàn bộ là không nước vẫn đạt accuracy 80% nhưng không mang lại giá trị ứng dụng.

### 2.12.3. Global IoU và event-mean IoU

Có hai cách gộp kết quả trên nhiều ảnh, và chúng trả lời hai câu hỏi khác nhau:

-   **Global IoU (IoU toàn cục):** cộng dồn TP, FP, FN của **mọi pixel** trong tập kiểm tra rồi mới tính IoU. Cảnh có nhiều nước đóng góp nhiều hơn. Độ đo này phản ánh chất lượng tổng thể trên toàn bộ diện tích.

-   **Event-mean IoU (IoU trung bình theo sự kiện):** tính IoU riêng cho từng sự kiện lũ (hoặc từng đoạn sông), rồi lấy trung bình cộng, mỗi sự kiện có trọng số như nhau. Độ đo này phản ánh mô hình có làm tốt **đều** trên các tình huống khác nhau hay không. Một sự kiện khó sẽ kéo giá trị xuống rõ rệt. Sự kiện không có nước và mô hình cũng không dự đoán nước có IoU không xác định ($0/0$) và được loại khỏi phép trung bình, thay vì tính là 0.

Khi so sánh các nguồn dữ liệu, đồ án còn dùng **trung bình đều giữa các nguồn** (source-mean IoU): lấy global IoU của từng nguồn rồi trung bình cộng, để nguồn có nhiều tile không lấn át nguồn ít tile.

### 2.12.4. Boundary F1

Nước lũ thường có diện tích lớn, nên một mô hình có thể đạt IoU cao chỉ nhờ phân loại đúng phần lõi vùng nước, dù đường biên sai lệch. Để đánh giá riêng chất lượng **đường bờ nước**, đồ án tính thêm **boundary F1**: chỉ xét các pixel nằm trong dải 2 pixel quanh đường biên của nhãn thật hoặc của dự đoán. Dải biên được tìm bằng phép giãn nở trừ phép co (dilation − erosion), cài đặt bằng max-pooling.

### 2.12.5. Chọn ngưỡng quyết định

Mô hình xuất ra xác suất, và mặc định ngưỡng là 0,5. Tuy nhiên ngưỡng tối ưu có thể khác 0,5 tùy độ cân bằng của dữ liệu. Ngưỡng thấp hơn tăng recall nhưng giảm precision, và ngược lại. Việc quét ngưỡng được thực hiện **chỉ trên tập validation**, rồi áp dụng ngưỡng đã chọn cho tập test:

-   **ResNet34-UNet:** quét $\tau$ từ 0,30 đến 0,90 với bước 0,05, chọn theo `val_event_iou` (giai đoạn 1) hoặc `val_source_event_iou` (giai đoạn 2) kèm vùng ổn định $\pm 0{,}005$ ưu tiên giữ 0,50 khi sai khác nhỏ.
-   **ClayV1.5 UNet Hybrid:** quét $\tau$ từ 0,20 đến 0,80 với bước 0,05, chọn theo IoU trung bình đều giữa các nguồn trên tập validation (ở giai đoạn 1 chỉ có FloodPlanet nên trùng với global IoU FloodPlanet).

Tuyệt đối không chọn ngưỡng trên tập test; làm vậy sẽ khiến kết quả lạc quan hơn thực tế.

## 2.13. Phương pháp baseline: ngưỡng chỉ số NDWI

Nhằm định lượng mức cải thiện của các mô hình học sâu, cần một **baseline** (mô hình cơ sở) không học từ dữ liệu. Đồ án dùng chỉ số **NDWI** (McFeeters, 1996), tính được trực tiếp từ hai kênh Green và NIR của PlanetScope:

$$
\mathrm{NDWI}=\frac{{\rho}_{\mathrm{Green}}-{\rho}_{\mathrm{NIR}}}{{\rho}_{\mathrm{Green}}+{\rho}_{\mathrm{NIR}}}\in [-1,1]
$$

Hai cách chọn ngưỡng được thử:

1.  **Ngưỡng cố định** $\mathrm{NDWI}>0$, theo đúng đề xuất gốc.

2.  **Ngưỡng Otsu** (Otsu, 1979): tự động tìm ngưỡng $t$ chia histogram NDWI thành hai lớp, sao cho phương sai giữa hai lớp lớn nhất:

$$
t^{\ast}=\arg\max_{t}\, {\omega}_{0}(t)\,{\omega}_{1}(t)\,{\left[ {\mu}_{0}(t)-{\mu}_{1}(t) \right]}^{2}
$$

với ${\omega}_{0},{\omega}_{1}$ là tỉ lệ pixel và ${\mu}_{0},{\mu}_{1}$ là giá trị trung bình của hai lớp.

Baseline được đánh giá trên **cùng các tile test**, cùng mặt nạ hợp lệ và cùng hàm tính độ đo như hai mô hình học sâu. Nhờ vậy phép so sánh là công bằng.

### Tài liệu tham khảo bổ sung của chương

1.  Xiong, Z., và cộng sự (2024). *Neural Plasticity-Inspired Foundation Model for Observing the Earth Crossing Modalities* (DOFA) — cơ chế nhúng patch động theo bước sóng.
2.  Zhang, L., Rao, A., & Agrawala, M. (2023). *Adding Conditional Control to Text-to-Image Diffusion Models* (ControlNet) — kỹ thuật khởi tạo zero convolution.
3.  Li, Y., và cộng sự (2022). *Exploring Plain Vision Transformer Backbones for Object Detection* (ViTDet) — trích xuất đặc trưng đa tầng từ ViT cho bài toán dự đoán dày đặc.
