# CHƯƠNG 2: CƠ SỞ LÝ THUYẾT

Chương này trình bày các kiến thức nền tảng mà đồ án sử dụng. Phần đầu nhắc lại các thành phần cơ bản của mạng nơ-ron tích chập và cơ chế self-attention của Transformer. Tiếp theo là hai kiến trúc phân đoạn được huấn luyện trong đồ án: U-Net với encoder ResNet34 và ClayV1.5 UNet Hybrid (ghép thêm ngữ cảnh từ mô hình nền tảng Clay v1.5). Phần sau của chương trình bày hàm mất mát, thuật toán tối ưu (Adam, AdamW), lịch learning rate, các kỹ thuật huấn luyện, các độ đo đánh giá, và cuối cùng là phương pháp baseline NDWI dùng để so sánh.

## 2.1. Các thành phần cơ bản của mạng nơ-ron tích chập

### 2.1.1. Nơ-ron, lớp và hàm kích hoạt

Một **nơ-ron nhân tạo (artificial neuron)** nhận vào vector $x$, tính tổng có trọng số rồi đưa qua một **hàm kích hoạt (activation function)** $\sigma$:

$y = \sigma\left( w^{\top}x + b \right)$

trong đó $w$ là trọng số (weight) và $b$ là độ lệch (bias). Hàm kích hoạt tạo ra tính phi tuyến. Không có nó, chồng bao nhiêu lớp tuyến tính cũng chỉ tương đương một lớp tuyến tính.

Ba hàm kích hoạt xuất hiện trong các mô hình của đồ án:

-   **ReLU (Rectified Linear Unit):** $ReLU(x) = max(0,x)$. Đơn giản, tính nhanh, giảm hiện tượng triệt tiêu gradient (vanishing gradient). Được dùng trong ResNet34 và decoder U-Net.

-   **GELU (Gaussian Error Linear Unit):** $GELU(x) = x \cdot \Phi(x)$, với $\Phi$ là hàm phân phối tích lũy của phân phối chuẩn. Đây là một phiên bản "mềm" của ReLU, được dùng trong các khối Transformer của Clay v1.5 (Mục 2.5.1).

-   **Sigmoid:** $sigmoid(z) = \frac{1}{1 + e^{- z}}$. Hàm này đưa một số thực bất kỳ về khoảng $(0,1)$, nên được dùng ở đầu ra để biến **logit** $z$ thành xác suất pixel là nước.

### 2.1.2. Lớp tích chập

Với ảnh, nếu nối mỗi pixel với mọi nơ-ron (lớp kết nối đầy đủ, fully connected) thì số tham số sẽ khổng lồ, và mô hình bỏ qua cấu trúc không gian của ảnh. **Lớp tích chập (convolutional layer)** giải quyết vấn đề này bằng một **bộ lọc (kernel)** nhỏ, ví dụ 3×3, trượt trên toàn ảnh. Tại mỗi vị trí, bộ lọc tính tổng có trọng số của vùng lân cận:

$Y_{c^{\prime},i,j} = b_{c^{\prime}} + W_{c^{\prime},c,u,v} \cdot X_{c,is + u,js + v}$

với $k$ là kích thước kernel và $s$ là bước trượt (stride). Hai tính chất quan trọng là **chia sẻ trọng số (weight sharing)**, tức cùng một bộ lọc dùng cho mọi vị trí, và **tính cục bộ (locality)**, tức mỗi đầu ra chỉ phụ thuộc vào một vùng nhỏ. Nhờ hai tính chất này, CNN học hiệu quả các đặc trưng như cạnh, góc, kết cấu, bất kể chúng nằm ở đâu trên ảnh.

Kích thước đầu ra theo một chiều được tính như sau, với $p$ là phần đệm (padding):

$H_{out} = \left\lfloor\frac{H_{in} + 2p - k}{s}\right\rfloor + 1$

Kết quả của một lớp tích chập gọi là **bản đồ đặc trưng (feature map)**. Vùng ảnh đầu vào ảnh hưởng tới một pixel đầu ra gọi là **trường tiếp nhận (receptive field)**. Càng đi sâu và càng giảm kích thước (downsampling), trường tiếp nhận càng lớn, và mô hình càng "nhìn" được ngữ cảnh rộng hơn.

### 2.1.3. Giảm và tăng kích thước

-   **Giảm kích thước (downsampling)** bằng tích chập stride 2 hoặc **max pooling**, tức lấy giá trị lớn nhất trong mỗi cửa sổ. Thao tác này giảm chi phí tính toán và mở rộng trường tiếp nhận, nhưng làm mất chi tiết vị trí.

-   **Tăng kích thước (upsampling)** để đưa bản đồ đặc trưng về lại độ phân giải ảnh gốc. Cách làm có thể là **nội suy (interpolation)** song tuyến tính (bilinear) hoặc láng giềng gần nhất (nearest), hoặc **tích chập chuyển vị (transposed convolution)** có tham số học được. Các mô hình trong đồ án dùng nội suy rồi tích chập 3×3 phía sau.

### 2.1.4. Chuẩn hóa

Các lớp chuẩn hóa giúp quá trình huấn luyện ổn định và hội tụ nhanh hơn:

-   **Batch Normalization (BN)** chuẩn hóa mỗi kênh theo trung bình và phương sai của cả **batch**, rồi co giãn bằng hai tham số học được $\gamma$, $\beta$:

$\widehat{x} = \frac{x - \mu_{B}}{\sqrt{\sigma_B^2 + \epsilon}},\quad y = \gamma\widehat{x} + \beta$

-   **Group Normalization (GN)** chia các kênh thành nhóm và chuẩn hóa trong từng nhóm của **từng ảnh**, nên không phụ thuộc kích thước batch. Trong đồ án, GN không được dùng trực tiếp ở hai mô hình chính; BN vẫn phù hợp vì cả ResNet34-UNet và ClayV1.5 UNet Hybrid đều chạy với batch đủ lớn.

-   **Layer Normalization (LN)** chuẩn hóa theo toàn bộ vector đặc trưng của mỗi token. Đây là lựa chọn chuẩn trong các khối Transformer.

### 2.1.5. Kết nối dư (residual connection)

Khi mạng quá sâu, gradient có thể suy giảm qua từng lớp, khiến các lớp đầu gần như không học được. **ResNet** (He và cộng sự, 2016) đưa ra **kết nối dư (residual connection)**: thay vì học trực tiếp ánh xạ $H(x)$, khối mạng chỉ học phần dư $F(x) = H(x) - x$:

$y = F(x) + x$

Đường tắt $+ x$ giúp gradient truyền thẳng về các lớp đầu. Nhờ đó có thể huấn luyện mạng rất sâu. Kết nối dư cũng có mặt trong mọi khối Transformer.

![Hình 2.1. Khối BasicBlock của ResNet34.](images/image25.png)

## 2.2. Bài toán phân đoạn ngữ nghĩa và kiến trúc encoder--decoder

Phân đoạn ngữ nghĩa đòi hỏi hai thứ có phần mâu thuẫn. Thứ nhất là **ngữ cảnh rộng**, để hiểu một vùng tối là sông chứ không phải bóng nhà. Thứ hai là **chi tiết vị trí chính xác**, để vẽ đúng đường bờ nước. Muốn có ngữ cảnh rộng thì phải giảm kích thước nhiều lần, nhưng làm vậy lại mất chi tiết.

Kiến trúc **encoder--decoder** dung hòa hai yêu cầu này:

-   **Encoder (bộ mã hóa)**, còn gọi là **backbone**, giảm dần kích thước không gian và tăng số kênh để trích xuất đặc trưng ngữ nghĩa ở nhiều tỉ lệ (multi-scale). Thường dùng một mạng phân loại ảnh đã được **huấn luyện trước (pretrained)** trên ImageNet.

-   **Decoder (bộ giải mã)** khôi phục dần độ phân giải, kết hợp đặc trưng sâu (ngữ nghĩa) với đặc trưng nông (chi tiết) để tạo ra bản đồ dự đoán cùng kích thước với ảnh đầu vào.

Hai mô hình của đồ án đều theo khung chung này. Chúng khác nhau ở **loại encoder** (CNN hay Transformer) và **cách decoder kết hợp các tỉ lệ**.

![Hình 2.2. Khung encoder--decoder chung của ba mô hình. Đường nét đứt là các đặc trưng đa tỉ lệ được đưa sang decoder.](images/image38.png)

*Hình 2.2. Khung encoder--decoder chung của hai mô hình. Đường nét đứt là các đặc trưng đa tỉ lệ được đưa sang decoder.*

## 2.3. Transformer và cơ chế self-attention

### 2.3.1. Self-attention

Transformer (Vaswani và cộng sự, 2017) ban đầu được thiết kế cho xử lý ngôn ngữ. Thành phần cốt lõi là **self-attention**. Đầu vào là một chuỗi $N$ **token** (vector đặc trưng) $X \in R^{N \times C}$. Mỗi token được chiếu thành ba vector: **query** $Q$, **key** $K$, **value** $V$:

$Q = XW_{Q},\quad K = XW_{K},\quad V = XW_{V}$

Trong công thức attention, $d_{k}$ là số chiều của vector key trong mỗi đầu chú ý.

$Attention(Q,K,V) = softmax\left( \frac{QK^{\top}}{\sqrt{d_k}} \right)V$

Hiểu đơn giản: mỗi token đặt câu hỏi (query), so với "nhãn" (key) của mọi token khác để xem token nào liên quan đến mình. Sau đó nó tổng hợp thông tin (value) của các token đó theo mức độ liên quan. Hệ số $$ giữ cho giá trị tích vô hướng không quá lớn. **Multi-head attention** chạy nhiều phép attention song song với các phép chiếu khác nhau, cho phép mô hình chú ý tới nhiều kiểu quan hệ cùng lúc.

Một khối Transformer chuẩn gồm self-attention và một mạng truyền thẳng (Feed-Forward Network, FFN), mỗi phần đều có LayerNorm và kết nối dư:

$X^{\prime} = X + MSA(LN(X)),\quad X^{\prime\prime} = X^{\prime} + FFN(LN(X^{\prime}))$

### 2.3.2. Áp dụng cho ảnh và hạn chế

Tuy nhiên ViT nguyên bản có hai hạn chế với bài toán phân đoạn. Thứ nhất, chi phí attention tăng theo **bình phương số token** ($O(N^{2})$). Một ảnh 512×512 chia thành các mảnh (patch) 16×16, cho $N = 1\,024$ token, khiến ma trận attention quá lớn. Thứ hai, ViT chỉ tạo đặc trưng ở **một tỉ lệ duy nhất**, trong khi phân đoạn cần đặc trưng đa tỉ lệ. Trong đồ án, vấn đề này được né bằng cách giữ Clay như một nhánh ngữ cảnh bổ sung tách biệt (Mục 2.5), còn phân đoạn chi tiết vẫn do decoder U-Net của nhánh CNN đảm nhiệm.

## 2.4. Mô hình 1 --- U-Net với encoder ResNet34

### 2.4.1. Kiến trúc U-Net

-   **Nhánh co (contracting path)**, tức encoder, giảm kích thước qua nhiều tầng.

-   **Nhánh mở rộng (expanding path)**, tức decoder. Ở mỗi tầng, decoder phóng to bản đồ đặc trưng lên gấp đôi rồi **ghép nối (concatenate)** với bản đồ đặc trưng cùng kích thước từ encoder qua **skip connection**, sau đó cho qua hai lớp tích chập 3×3.

Skip connection là chìa khóa của U-Net. Đặc trưng nông từ encoder mang thông tin chính xác về cạnh và đường biên, thứ bị mất khi đi xuống sâu. Ghép chúng vào decoder giúp mặt nạ đầu ra có đường bờ nước sắc nét, ngay cả với các đối tượng nhỏ chỉ vài pixel như kênh rạch.

### 2.4.2. Encoder ResNet34

Đồ án dùng U-Net trong thư viện segmentation-models-pytorch (smp), với encoder là **ResNet34** đã huấn luyện trước trên ImageNet. ResNet34 gồm một lớp tích chập 7×7 stride 2, một max pooling, và bốn tầng (stage) BasicBlock:

*Bảng 2.1. Cấu trúc encoder ResNet34 với đầu vào 512×512.*

| Tầng | Thành phần | Số khối | Số kênh | Kích thước đầu ra | Tỉ lệ |
|---|---|---|---|---|---|
| Stem | Conv 7×7, stride 2 | — | 64 | 256×256 | 1/2 |
| Layer 1 | MaxPool + BasicBlock | 3 | 64 | 128×128 | 1/4 |
| Layer 2 | BasicBlock | 4 | 128 | 64×64 | 1/8 |
| Layer 3 | BasicBlock | 6 | 256 | 32×32 | 1/16 |
| Layer 4 | BasicBlock | 3 | 512 | 16×16 | 1/32 |

Decoder của smp có năm khối với số kênh lần lượt 256, 128, 64, 32, 16. Mỗi khối gồm phóng to ×2 → ghép với đặc trưng encoder tương ứng → hai lớp Conv 3×3 + BN + ReLU. Cuối cùng là một lớp tích chập 3×3 đưa ra **1 kênh logit**. Tổng số tham số khoảng **24,4 triệu**.

![Hình 2.3. Kiến trúc U-Net với encoder ResNet34 dùng trong Notebook 02.](images/image31.png)

### 2.4.3. Ưu và nhược điểm

**Ưu điểm:** kiến trúc gọn nhẹ (\~24,4 triệu tham số), hội tụ nhanh ngay cả khi dữ liệu hạn chế và vận hành thuận lợi trên GPU tầm trung (như Tesla T4). Các kết nối tắt từ encoder sang decoder kết hợp dự đoán ở độ phân giải đầy đủ giúp giữ chi tiết đường bờ nước sắc nét trên ảnh 3 m.

**Nhược điểm:** trường tiếp nhận hiệu dụng của tích chập vẫn mang tính cục bộ, nên mô hình khó tận dụng ngữ cảnh toàn ảnh để phân biệt các vùng tối dễ nhầm như bóng mây, bóng nhà cao tầng hay mặt đường nhựa trong cảnh đô thị.

## 2.5. Mô hình 2 --- ResNet34-UNet kết hợp Clay v1.5 (ClayV1.5 UNet Hybrid)

### 2.5.1. Clay v1.5 --- mô hình nền tảng địa không gian

Clay v1.5 là một Vision Transformer cỡ lớn (ViT-Large), huấn luyện tự giám sát trên khoảng 70 triệu ảnh chip vệ tinh đa cảm biến, mã nguồn mở theo giấy phép Apache-2.0 (Clay Foundation). Khác với ResNet34 pretrain trên ảnh RGB tự nhiên (ImageNet), Clay được huấn luyện trực tiếp trên ảnh viễn thám đa phổ nên có sẵn hiểu biết về đặc điểm phổ và không gian của loại ảnh này. Trong đồ án, Clay v1.5 được dùng như một nhánh ngữ cảnh bổ sung, ghép thêm vào ResNet34-UNet (Mục 2.4), và được giữ đóng băng hoàn toàn trong suốt quá trình huấn luyện --- không cập nhật gradient.

Bảng 2.2. Cấu hình encoder Clay v1.5 (ViT-Large).

| Thành phần | Giá trị |
|---|---|
| Số chiều đặc trưng (dim) | 1024 |
| Số khối Transformer (depth) | 24 |
| Số head attention | 16 |
| Kích thước patch | 8 × 8 |
| Số tham số encoder (đóng băng hoàn toàn) | 311,4 triệu |

Vì Clay được huấn luyện trước ở độ phân giải 256×256, mỗi tile 512×512 được cắt thành 4 ô 256×256 trước khi đưa qua Clay --- luôn chạy trong ngữ cảnh torch.no_grad() vì nhánh này đóng băng. Lớp patch embedding của Clay không cố định mà tự sinh trọng số theo bước sóng của từng kênh đầu vào (B, G, R, NIR: 0,490 / 0,565 / 0,665 / 0,865 µm), nên không cần chuyển đổi trọng số thủ công như nhánh CNN ở Mục 2.8.2.

Tại ba lớp Transformer thứ 8, 16 và 24, đặc trưng trung gian được trích ra, nối kênh (thành 3072 kênh) rồi chiếu qua một lớp tích chập 1×1 về còn 256 kênh. Bản đồ ngữ cảnh này được ghép vào ba tỉ lệ của encoder ResNet34 --- 1/8, 1/16 và 1/32 --- bằng một khối ghép (FuseBlock):

f\' = f + Conv_1x1\^zero( ReLU( BN( Conv_3x3(\[f ; ctx\]) ) ) )

trong đó f là đặc trưng CNN tại tỉ lệ đó, ctx là ngữ cảnh Clay đã nội suy về cùng kích thước, và \[·;·\] là phép ghép kênh. Lớp tích chập 1×1 cuối cùng được khởi tạo bằng 0, nên tại thời điểm bắt đầu huấn luyện, toàn bộ mô hình lai tương đương chính xác với ResNet34-UNet thuần (f\' = f); nhánh Clay chỉ dần có đóng góp khi huấn luyện "nhận ra" nó giúp giảm hàm mất mát --- một cách an toàn để ghép một mô hình nền tảng lớn vào kiến trúc CNN đã hoạt động tốt. Trong lúc huấn luyện, ngữ cảnh Clay còn bị dropout toàn phần với xác suất 0,3 và Dropout2d theo kênh 0,1, để tránh mô hình phụ thuộc quá mức vào nhánh này (Mục 2.10.1). Decoder giữ nguyên decoder U-Net của Mô hình 1 (Mục 2.4), không thay đổi.

Tổng số tham số của mô hình lai là 342,2 triệu, trong đó 311,4 triệu thuộc encoder Clay đóng băng và khoảng 30,7 triệu có thể huấn luyện (ResNet34 + decoder U-Net + khối ghép) --- chỉ nhỉnh hơn một chút so với 24,4 triệu của ResNet34-UNet thuần, dù lúc suy luận vẫn phải chạy forward qua toàn bộ 342,2 triệu tham số.

### 2.5.2. Ghép ngữ cảnh Clay vào ResNet34-UNet

### 2.5.3. Ưu và nhược điểm

Ưu điểm: giữ nguyên toàn bộ ưu điểm về chi tiết đường biên của U-Net (skip connection không đổi); khối ghép khởi tạo bằng 0 đảm bảo mô hình không thể tệ hơn ResNet34-UNet thuần ngay từ điểm khởi tạo; ngữ cảnh từ Clay có thể cải thiện khái quát hóa sang sự kiện mới nhờ được huấn luyện trước trên quy mô ảnh vệ tinh rất lớn.

Nhược điểm: kiến trúc phức tạp hơn, nhiều siêu tham số mới cần tinh chỉnh; dù không huấn luyện, encoder Clay 311 triệu tham số vẫn phải chạy forward đầy đủ, làm tăng đáng kể bộ nhớ và thời gian suy luận so với ResNet34-UNet thuần; việc cắt tile thành 4 ô riêng rẽ trước khi vào Clay cũng có thể khiến ngữ cảnh kém mượt hơn ở gần ranh giới giữa các ô.

## 2.7. So sánh hai kiến trúc

*Bảng 2.4. So sánh đặc điểm của hai mô hình.*

| Tiêu chí | ResNet34-UNet | ClayV1.5 UNet Hybrid |
|---|---|---|
| Loại encoder | CNN | CNN (ResNet34) + ngữ cảnh Clay v1.5 (ViT đóng băng) |
| Pretrain | ImageNet-1k | ImageNet-1k (nhánh CNN) + Clay v1.5, ~70 triệu ảnh vệ tinh (nhánh ngữ cảnh, đóng băng) |
| Số tham số | ~24,4M | ~342,2M (~30,7M có thể huấn luyện) |
| Decoder | U-Net (skip connection) | U-Net (skip connection) — không đổi so với Mô hình 1 |
| Độ phân giải dự đoán | 1/1 (đầy đủ) | 1/1 (đầy đủ, qua decoder U-Net không đổi) |
| Ngữ cảnh toàn cục | Hạn chế | Tốt (bổ sung từ nhánh Clay) |
| Chi tiết đường biên | Tốt nhất | Tốt (decoder U-Net không đổi) |
| Nhu cầu dữ liệu | Thấp | Thấp–trung bình (phần có thể huấn luyện nhỏ) |
| Chi phí tính toán | Thấp | Cao (phải chạy đủ encoder Clay 311M tham số đóng băng lúc suy luận) |
| Vai trò trong đồ án | Đại diện CNN cổ điển, nhẹ | Ghép thêm mô hình nền tảng địa không gian vào baseline CNN |

Hai mô hình được chọn để trả lời một câu hỏi thực tế: với lượng dữ liệu PlanetScope có nhãn hiện có, việc ghép thêm ngữ cảnh từ một mô hình nền tảng địa không gian lớn có thực sự cải thiện một CNN gọn nhẹ đã hoạt động tốt hay không? Câu trả lời được trình bày ở Chương 4.

## 2.8. Học chuyển giao và thích nghi đầu vào 4 kênh

### 2.8.1. Học chuyển giao

### 2.8.2. Chuyển lớp đầu tiên từ 3 kênh sang 4 kênh

Mô hình huấn luyện trước nhận ảnh RGB 3 kênh, còn ảnh PlanetScope có 4 kênh theo thứ tự **B, G, R, NIR**. Với nhánh CNN, lớp đầu tiên (conv1 của ResNet34) được thay bằng lớp mới 4 kênh đầu vào, khởi tạo từ trọng số cũ $W^{RGB}$ như sau:

$W_{:,B}^{new}\  = W_{:,B}^{RGB},\quad W_{:,G}^{new} = W_{:,G}^{RGB},\ W_{:,R}^{new}\  = W_{:,R}^{RGB},\quad W_{:,NIR}^{new} = \frac{1}{3}W_{:,c}^{RGB}\ $

Ba kênh khả kiến giữ đúng trọng số pretrain, chỉ đảo thứ tự từ RGB sang BGR. Kênh NIR được khởi tạo bằng trung bình của ba kênh, nên ban đầu nó hoạt động như một kênh "độ sáng" rồi sẽ học đặc trưng riêng trong quá trình tinh chỉnh. Cách thích nghi này chỉ áp dụng cho nhánh CNN; nhánh Clay không cần vì tự sinh patch embedding theo bước sóng khai báo (Mục 2.5.2).

## 2.9. Hàm mất mát

### 2.9.1. Binary Cross-Entropy

Với pixel $i$ có nhãn $y_{i} \in \{ 0,1\}$ và xác suất dự đoán $p_{i} = sigmoid(z_{i})$:

Trong công thức BCE, $N$ là số pixel được tính trung bình.

$L_{BCE} = - \frac{1}{N}\sum_{i=1}^{N}\left\lbrack y_{i}\log(p_{i}) + (1 - y_{i})\log(1 - p_{i}) \right\rbrack$

BCE phạt mạnh các dự đoán sai mà tự tin, và cho gradient ổn định. Trong thực tế, mô hình tính trực tiếp trên logit (binary_cross_entropy_with_logits) để tránh lỗi số học khi $p_{i}$ quá gần 0 hoặc 1. Nhược điểm của BCE là mỗi pixel có trọng số như nhau. Khi nước chỉ chiếm phần nhỏ của ảnh, lớp "không nước" lấn át quá trình học.

### 2.9.2. Dice loss

$L_{Dice} = 1 - \frac{2\sum_{i}p_{i}y_{i} + \epsilon}{\sum_{i}p_{i} + \sum_{i}y_{i} + \epsilon}$

Trong biểu thức Dice, $\epsilon = 10^{-6}$ ổn định phép chia. Chỉ số tổng chạy qua các pixel trong batch.

Dice chỉ quan tâm đến **vùng nước**: nó so phần giao với tổng hai vùng, nên không bị ảnh hưởng bởi số lượng lớn pixel nền. Hàm này cũng gần với độ đo IoU dùng để đánh giá. Nhược điểm là gradient có thể dao động mạnh khi vùng nước rất nhỏ.

### 2.9.3. Hàm mất mát kết hợp có mặt nạ

Đồ án kết hợp hai hàm với trọng số bằng nhau để tận dụng ưu điểm của cả hai: BCE cho gradient ổn định ở từng pixel, Dice xử lý mất cân bằng lớp. Điểm quan trọng là hàm mất mát **chỉ tính trên pixel hợp lệ**. Gọi $v_{i} \in \{ 0,1\}$ là mặt nạ hợp lệ, bằng 0 ở các pixel có nhãn bỏ qua (mã 255: mây, NoData, phần đệm):

$L_{BCE}^{mask} = \frac{\sum_{i}v_{i} \cdot \ell_{BCE}(z_{i},y_{i})}{\max\left( \sum_{i}v_{i},1 \right)}$

$L_{Dice}^{mask} = 1 - \frac{2\sum_{i}v_{i}p_{i}y_{i} + \epsilon}{\sum_{i}v_{i}p_{i} + \sum_{i}v_{i}y_{i} + \epsilon}$

$L = 0,5 \cdot L_{BCE}^{mask} + 0,5 \cdot L_{Dice}^{mask}$

Nhờ mặt nạ $v$, mô hình không bị "dạy" điều gì ở những chỗ mà chính nhãn cũng không biết đáp án. Ví dụ, mô hình không bị phạt khi dự đoán vùng bị mây che.

## 2.10. Thuật toán tối ưu

### 2.10.1. Gradient descent và mini-batch

Ý tưởng cơ bản của **gradient descent** là cập nhật trọng số $\theta$ theo hướng ngược với gradient của hàm mất mát, với **learning rate** $\eta$ quyết định độ dài mỗi bước:

$\theta_{t} = \theta_{t - 1} - \eta\,\nabla_{\theta}L(\theta_{t - 1})$

Tính gradient trên toàn bộ dữ liệu thì quá tốn kém, nên thực tế dùng **mini-batch stochastic gradient descent**: mỗi bước chỉ tính gradient trên một nhóm nhỏ mẫu (batch). Trong đồ án, batch hiệu dụng là 16 tile với ResNet34-UNet và 8 tile với ClayV1.5 UNet Hybrid. Gradient được tính tự động bằng thuật toán **lan truyền ngược (backpropagation)**, dựa trên quy tắc đạo hàm hàm hợp (chain rule).

Gradient descent thuần có hai vấn đề. Nó dao động khi bề mặt hàm mất mát có dạng "khe hẹp". Và nó dùng cùng một learning rate cho mọi tham số, trong khi mỗi tham số có thể cần tốc độ học khác nhau. Các thuật toán sau đây cải tiến hai điểm này.

### 2.10.2. Momentum và RMSProp

Momentum lấy trung bình trượt của gradient $g_{t}$ tại bước $t$.

$m_{t} = \beta_{1}m_{t - 1} + (1 - \beta_{1})g_{t}$

RMSProp lấy trung bình trượt của bình phương gradient.

$v_{t} = \beta_{2}v_{t - 1} + (1 - \beta_{2})g_{t}^{2}$

### 2.10.3. Adam

Adam dùng cả moment bậc nhất và bậc hai, rồi hiệu chỉnh độ lệch trước khi cập nhật trọng số.

$m_{t} = \beta_{1}m_{t - 1} + (1 - \beta_{1})g_{t},\quad v_{t} = \beta_{2}v_{t - 1} + (1 - \beta_{2})g_{t}^{2},\quad {\widehat{m}}_{t} = \frac{m_{t}}{1 - \beta_{1}^{t}},\quad{\widehat{v}}_{t} = \frac{v_{t}}{1 - \beta_{2}^{t}},\quad \theta_{t} = \theta_{t - 1} - \eta\frac{{\widehat{m}}_{t}}{\sqrt{\widehat{v}_{t}}+ \epsilon}$

Các giá trị mặc định thường dùng (và được dùng trong đồ án) là $\beta_{1} = 0,9$, $\beta_{2} = 0,999$, $\epsilon = 10^{-8}$. Bước hiệu chỉnh độ lệch (bias correction) cần thiết vì $m_{0} = v_{0} = 0$: ở những bước đầu, $m_{t}$ và $v_{t}$ bị kéo về 0, và phép chia cho $1 - \beta_{1}^{t}$ và $1 - \beta_{2}^{t}$ tương ứng giúp hiệu chỉnh độ lệch.

### 2.10.4. AdamW

Cả hai mô hình trong đồ án dùng **AdamW** (Loshchilov và Hutter, 2019) chứ không dùng Adam nguyên bản. Sự khác biệt nằm ở **weight decay**, một kỹ thuật chống quá khớp bằng cách kéo trọng số về gần 0.

Với Adam thông thường, weight decay được cài như một phần của gradient ($g_{t} \leftarrow g_{t} + \lambda\theta$). Khi đó nó cũng bị chia cho $$, nên tham số có gradient lớn lại bị phạt ít hơn, và hiệu quả điều chuẩn không đồng đều. AdamW **tách rời (decouple)** weight decay khỏi gradient và áp dụng trực tiếp lên trọng số:

$\theta_{t} = \theta_{t - 1} - \eta\left( \frac{{\widehat{m}}_{t}}{\sqrt{\widehat{v}_{t}}+ \epsilon} + \lambda\,\theta_{t - 1} \right)$

Với Transformer, AdamW gần như là lựa chọn mặc định. Trong đồ án, với phần có thể huấn luyện của ClayV1.5 UNet Hybrid, weight decay không áp dụng cho bias và tham số của các lớp chuẩn hóa (BN, LN, GN) trong nhánh ghép. Đây là các tham số không nên bị kéo về 0; còn ResNet34-UNet áp dụng weight decay đồng nhất qua AdamW chuẩn của PyTorch.

![Hình 2.7. Một vòng lặp huấn luyện (training step).](images/image33.png)

### 2.10.5. Lịch learning rate

Learning rate là siêu tham số quan trọng nhất. Lớn quá thì mô hình dao động hoặc phân kỳ; nhỏ quá thì học chậm và dễ kẹt. Thay vì giữ cố định, người ta dùng **lịch learning rate (learning rate schedule)**. Đồ án dùng hai loại:

Với ResNet34-UNet, ReduceLROnPlateau giảm learning rate khi độ đo trên tập xác thực không cải thiện qua nhiều epoch.

Với ClayV1.5 UNet Hybrid, $s$ là chỉ số bước cập nhật, $S_{w}$ là số bước warmup và $S$ là tổng số bước. Learning rate tại bước đó là $\eta(s) = \eta_{\max}f(s)$, với $\eta_{\min} = 0,01\,\eta_{\max}$.

$$f(s) = \begin{cases} \dfrac{s + 1}{S_{w}}, & s < S_{w} \\[6pt] 0{,}01 + \dfrac{0{,}99}{2}\left[ 1 + \cos\!\left( \pi\dfrac{s - S_{w}}{S - S_{w}} \right) \right], & S_{w} \leq s \leq S \end{cases}$$

Giai đoạn **warmup** tăng dần learning rate từ gần 0. Lý do là ở những bước đầu, decoder còn khởi tạo ngẫu nhiên nên gradient rất lớn và hỗn loạn; một learning rate lớn ngay lúc đó có thể phá hỏng trọng số pretrain của encoder. Transformer đặc biệt nhạy cảm với vấn đề này. Sau warmup, learning rate giảm mượt theo hình cosine, cho phép mô hình "dò" nhỏ dần quanh điểm tối ưu ở cuối quá trình.

![Hình 2.8. Dạng lịch warmup + cosine annealing.](images/image37.png)

### 2.10.6. Learning rate phân tầng và đóng băng encoder

Encoder đã có trọng số pretrain tốt, còn decoder khởi tạo ngẫu nhiên. Nếu dùng chung một learning rate, hoặc decoder học quá chậm, hoặc encoder bị thay đổi quá mạnh và "quên" kiến thức pretrain. Với ClayV1.5 UNet Hybrid, đồ án dùng hai kỹ thuật:

-   **Learning rate phân tầng (discriminative learning rate): với ClayV1.5 UNet Hybrid, nhánh CNN dùng learning rate bằng 0,2 lần của decoder/khối ghép, còn các lớp Clay nếu được mở dùng 0,02 lần (trong cấu hình cuối, không có lớp Clay nào được mở).**

-   **Đóng băng encoder (freeze)** ở epoch đầu tiên: chỉ huấn luyện decoder, để decoder "bắt nhịp" với đặc trưng của encoder trước khi cả mạng cùng được tinh chỉnh.

## 2.11. Các kỹ thuật điều chuẩn và tăng hiệu quả huấn luyện

### 2.11.1. Chống quá khớp

-   **Tăng cường dữ liệu (data augmentation):** biến đổi ngẫu nhiên ảnh huấn luyện bằng lật, xoay, thay đổi độ sáng, để mô hình thấy nhiều biến thể hơn. Chi tiết ở Chương 3.

-   **Weight decay** trong AdamW (mục 2.10.4).

-   **Dropout: tắt ngẫu nhiên một phần nơ-ron khi huấn luyện. ClayV1.5 UNet Hybrid dùng dropout ngữ cảnh 0,3 (đặt toàn bộ ngữ cảnh Clay của một mẫu về 0) và Dropout2d 0,1 theo kênh ngữ cảnh (Mục 2.5.2).**

-   **EMA (Exponential Moving Average, có warmup): ClayV1.5 UNet Hybrid còn duy trì một bản sao trọng số là trung bình trượt mũ của trọng số đang huấn luyện (hệ số d = 0,998, có warmup ở các bước đầu), dùng để đánh giá validation và suy luận. Trọng số EMA mượt hơn, ít bị ảnh hưởng bởi một epoch "may mắn" ngẫu nhiên, nên cho điểm validation đáng tin cậy hơn như một ước lượng cho kết quả trên test (Chương 4).**

-   **Dừng sớm (early stopping):** theo dõi độ đo trên validation sau mỗi epoch, lưu lại checkpoint tốt nhất, và dừng nếu sau một số epoch (patience) không có cải thiện.

### 2.11.2. Ổn định và tăng tốc huấn luyện

-   **Gradient clipping:** nếu chuẩn (norm) của vector gradient vượt quá ngưỡng (1,0), gradient được thu nhỏ lại theo tỉ lệ. Kỹ thuật này tránh các bước cập nhật quá lớn làm mô hình mất ổn định, thường gặp ở Transformer.

-   **Mixed precision (AMP --- Automatic Mixed Precision)** (Micikevicius và cộng sự, 2018): thực hiện phần lớn phép tính ở độ chính xác 16 bit thay vì 32 bit, giúp giảm khoảng một nửa bộ nhớ và tăng tốc đáng kể trên GPU có Tensor Core. GPU T4 dùng **float16**, cần thêm **GradScaler** để nhân loss lên trước khi lan truyền ngược, tránh gradient nhỏ bị làm tròn về 0. GPU L4 hỗ trợ **bfloat16**, có dải giá trị rộng như float32 nên không cần scaler.

-   **Gradient accumulation: khi bộ nhớ chỉ đủ cho batch nhỏ, cộng dồn gradient qua nhiều batch rồi mới cập nhật trọng số. ClayV1.5 UNet Hybrid chạy vừa batch thực 8 trên GPU L4, nên không cần tích lũy (hệ số tích lũy bằng 1); kỹ thuật này được giữ lại trong mã huấn luyện để dùng khi cần, ví dụ trên GPU có ít bộ nhớ hơn.**

-   **Gradient checkpointing (Chen và cộng sự, 2016): không lưu toàn bộ kết quả trung gian của lượt forward, mà tính lại khi cần trong lượt backward, đổi thêm thời gian tính toán lấy bộ nhớ. Kỹ thuật này không được dùng cho ClayV1.5 UNet Hybrid; tiết kiệm bộ nhớ đạt được theo cách khác --- chạy toàn bộ nhánh Clay đóng băng trong torch.no_grad() (Mục 2.5.2), nên không cần lưu đồ thị tính toán của 311 triệu tham số này.**

## 2.12. Các độ đo đánh giá

### 2.12.1. Ma trận nhầm lẫn

Mọi độ đo đều xuất phát từ việc đếm bốn loại pixel. Chỉ các pixel hợp lệ được tính; pixel có nhãn 255 bị loại.

*Bảng 2.5. Ma trận nhầm lẫn (confusion matrix) cho bài toán nước / không nước.*

|  | Thực tế: nước | Thực tế: không nước |
|---|---|---|
| Dự đoán: nước | TP (True Positive) | FP (False Positive) — báo nhầm |
| Dự đoán: không nước | FN (False Negative) — bỏ sót | TN (True Negative) |

### 2.12.2. Precision, Recall, F1 và IoU

$Precision = \frac{TP}{TP + FP},\quad Recall = \frac{TP}{TP + FN}$

$F1 = \frac{2 \cdot Precision \cdot Recall}{Precision + Recall} = \frac{2TP}{2TP + FP + FN}$

$IoU = \frac{\mid \widehat{Y} \cap Y \mid}{\mid \widehat{Y} \cup Y \mid} = \frac{TP}{TP + FP + FN}$

Ý nghĩa thực tế của từng độ đo:

-   **Precision** trả lời: trong những pixel mô hình bảo là nước, bao nhiêu phần đúng là nước? Precision thấp nghĩa là báo động giả nhiều. Với phân tích tác động, điều đó dẫn đến đếm thừa công trình bị ngập.

-   **Recall** trả lời: trong toàn bộ vùng nước thật, mô hình tìm được bao nhiêu phần? Recall thấp nghĩa là bỏ sót vùng ngập.

-   **F1** là trung bình điều hòa của hai độ đo trên, chỉ cao khi cả hai cùng cao. F1 bằng đúng hệ số Dice.

-   **IoU (Intersection over Union)**, hay chỉ số Jaccard, là tỉ lệ giữa phần giao và phần hợp của vùng dự đoán với vùng thật. Đây là **độ đo chính** của đồ án và của hầu hết nghiên cứu phân đoạn, vì nó phạt cả bỏ sót lẫn báo nhầm. Giữa IoU và F1 có quan hệ $IoU = \frac{F1}{2 - F1}$, nên IoU luôn thấp hơn F1.

Đồ án **không dùng accuracy** (tỉ lệ pixel đúng). Khi nước chỉ chiếm 20% ảnh, một mô hình dự đoán toàn bộ "không nước" vẫn đạt accuracy 80% mà không có giá trị gì.

### 2.12.3. Global IoU và event-mean IoU

Có hai cách gộp kết quả trên nhiều ảnh, và chúng trả lời hai câu hỏi khác nhau:

-   **Global IoU (IoU toàn cục):** cộng dồn TP, FP, FN của **mọi pixel** trong tập kiểm tra rồi mới tính IoU. Cảnh có nhiều nước đóng góp nhiều hơn. Độ đo này phản ánh chất lượng tổng thể trên toàn bộ diện tích.

-   **Event-mean IoU (IoU trung bình theo sự kiện):** tính IoU riêng cho từng sự kiện lũ (hoặc từng đoạn sông), rồi lấy trung bình cộng, mỗi sự kiện có trọng số như nhau. Độ đo này phản ánh mô hình có làm tốt **đều** trên các tình huống khác nhau hay không. Một sự kiện khó sẽ kéo giá trị xuống rõ rệt. Sự kiện không có nước và mô hình cũng không dự đoán nước có IoU không xác định ($0/0$) và được loại khỏi phép trung bình, thay vì tính là 0.

Khi so sánh các nguồn dữ liệu, đồ án còn dùng **trung bình đều giữa các nguồn** (source-mean IoU): lấy global IoU của từng nguồn rồi trung bình cộng, để nguồn có nhiều tile không lấn át nguồn ít tile.

### 2.12.4. Boundary F1

Nước lũ thường có diện tích lớn, nên một mô hình có thể đạt IoU cao chỉ nhờ đoán đúng phần lõi vùng nước, dù đường biên sai lệch. Để đánh giá riêng chất lượng **đường bờ nước**, đồ án tính thêm **boundary F1**: chỉ xét các pixel nằm trong dải 2 pixel quanh đường biên của nhãn thật hoặc của dự đoán. Dải biên được tìm bằng phép giãn nở trừ phép co (dilation − erosion), cài đặt bằng max-pooling.

### 2.12.5. Chọn ngưỡng quyết định

Mô hình xuất ra xác suất, và mặc định ngưỡng là $\tau = 0,5$. Tuy nhiên ngưỡng tối ưu có thể khác 0,5 tùy độ cân bằng của dữ liệu. Ngưỡng thấp hơn tăng recall nhưng giảm precision, và ngược lại. Đồ án quét $\tau$ từ 0,30 đến 0,90 với bước 0,05, **chỉ trên tập validation**, chọn ngưỡng tối ưu theo độ đo mục tiêu (global IoU với ClayV1.5 UNet Hybrid; hoặc val_event_iou / val_source_event_iou kèm vùng ổn định ±0,005 quanh 0,50 với ResNet34-UNet V2), rồi áp dụng ngưỡng đó cho tập test. Tuyệt đối không chọn ngưỡng trên tập test; làm vậy sẽ khiến kết quả lạc quan hơn thực tế.

## 2.13. Phương pháp baseline: ngưỡng chỉ số NDWI

Để đánh giá học sâu mang lại cải thiện bao nhiêu, cần một **baseline** (mô hình cơ sở) không học từ dữ liệu. Đồ án dùng chỉ số **NDWI** (McFeeters, 1996), tính được trực tiếp từ hai kênh Green và NIR của PlanetScope:

$NDWI = \frac{\rho_{Green} - \rho_{NIR}}{\rho_{Green} + \rho_{NIR}} \in \lbrack - 1,1\rbrack$

Hai cách chọn ngưỡng được thử:

1.  **Ngưỡng cố định** $NDWI > 0$, theo đúng đề xuất gốc.

2.  **Ngưỡng Otsu** (Otsu, 1979): tự động tìm ngưỡng $t$ chia histogram NDWI thành hai lớp, sao cho phương sai giữa hai lớp lớn nhất:

$t^{\ast} = \arg\max_{t}\ \omega_{0}(t)\,\omega_{1}(t)\,\left[ \mu_{0}(t) - \mu_{1}(t) \right]^{2}$

với $\omega_{0},\omega_{1}$ là tỉ lệ pixel và $\mu_{0},\mu_{1}$ là giá trị trung bình của hai lớp.

Baseline được đánh giá trên **cùng các tile test**, cùng mặt nạ hợp lệ và cùng hàm tính độ đo như hai mô hình học sâu. Nhờ vậy phép so sánh là công bằng.

## 2.14. Kết luận chương 2

Chương 2 đã trình bày nền tảng lý thuyết cho đồ án. Từ các thành phần cơ bản của CNN và Transformer, chương giới thiệu hai kiến trúc phân đoạn: ResNet34-UNet (CNN gọn nhẹ với skip connection) và ClayV1.5 UNet Hybrid --- ResNet34-UNet được ghép thêm ngữ cảnh từ mô hình nền tảng địa không gian Clay v1.5, thông qua cơ chế nhúng patch động theo bước sóng và các khối ghép khởi tạo bằng 0 để đảm bảo an toàn khi bắt đầu huấn luyện. Quá trình huấn luyện dùng hàm mất mát BCE + Dice có mặt nạ, thuật toán tối ưu AdamW cùng các lịch learning rate và kỹ thuật điều chuẩn phù hợp với từng kiến trúc, trong đó ClayV1.5 UNet Hybrid còn dùng thêm kỹ thuật EMA có warmup. Kết quả được đánh giá bằng IoU là độ đo chính, cùng F1, precision, recall và boundary F1, và được so sánh với baseline NDWI.

Chương tiếp theo trình bày dữ liệu và quy trình tiền xử lý để đưa dữ liệu vào các mô hình này.

### Tài liệu tham khảo của chương

1.  He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR 2016*.

2.  Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *MICCAI 2015*.

3.  Vaswani, A., et al. (2017). Attention is all you need. *NeurIPS 2017*.

4.  Dosovitskiy, A., et al. (2021). An image is worth 16x16 words: Transformers for image recognition at scale. *ICLR 2021*.

5.  Ioffe, S., & Szegedy, C. (2015). Batch normalization. *ICML 2015*.

6.  Wu, Y., & He, K. (2018). Group normalization. *ECCV 2018*.

7.  Milletari, F., Navab, N., & Ahmadi, S.-A. (2016). V-Net: Fully convolutional neural networks for volumetric medical image segmentation. *3DV 2016*.

8.  Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR 2015*.

9.  Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *ICLR 2019*.

10. Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic gradient descent with warm restarts. *ICLR 2017*.

11. Micikevicius, P., et al. (2018). Mixed precision training. *ICLR 2018*.

12. Chen, T., Xu, B., Zhang, C., & Guestrin, C. (2016). Training deep nets with sublinear memory cost. *arXiv:1604.06174*.

13. McFeeters, S. K. (1996). The use of the Normalized Difference Water Index (NDWI) in the delineation of open water features. *International Journal of Remote Sensing*, 17(7).

14. Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Trans. SMC*, 9(1).

15. Deng, J., et al. (2009). ImageNet: A large-scale hierarchical image database. *CVPR 2009*.

16. Clay Foundation (2024). Clay Foundation Model v1.5 --- mô hình nền tảng địa không gian (ViT-Large, huấn luyện tự giám sát trên ảnh vệ tinh đa cảm biến). https://github.com/Clay-foundation/model (giấy phép Apache-2.0).
