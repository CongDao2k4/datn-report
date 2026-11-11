# CHƯƠNG 1: TỔNG QUAN VỀ BÀI TOÁN XÁC ĐỊNH VÙNG NƯỚC NGẬP TỪ ẢNH VỆ TINH

Chương này trình bày bối cảnh của đề tài: vì sao cần xác định vùng nước ngập một cách nhanh và chính xác, ảnh vệ tinh đóng vai trò gì, và bài toán được phát biểu như thế nào dưới góc nhìn thị giác máy tính. Phần tiếp theo điểm qua các hướng tiếp cận, từ phương pháp chỉ số phổ truyền thống đến các mô hình học sâu hiện đại. Cuối chương nêu mục tiêu, phạm vi và bố cục của đồ án.

---

## 1.1. Đặt vấn đề

Lũ lụt là loại thiên tai xảy ra thường xuyên nhất và gây thiệt hại trên diện rộng nhất trên thế giới. Một trận lũ có thể làm ngập hàng nghìn km² chỉ trong vài ngày. Nó cắt đứt giao thông, phá hủy nhà cửa, mùa màng và cơ sở hạ tầng. Việt Nam có địa hình dốc từ tây sang đông, mạng lưới sông dày đặc và chịu ảnh hưởng mạnh của bão và áp thấp nhiệt đới, nên thuộc nhóm quốc gia chịu tác động nặng nề nhất. Cơn bão Yagi tháng 9/2024 là một ví dụ gần đây: mưa lớn kéo dài gây lũ quét và ngập lụt trên diện rộng ở nhiều tỉnh miền Bắc.

Khi lũ xảy ra, câu hỏi đầu tiên mà cơ quan ứng phó cần trả lời là **nước đang ngập ở đâu và ngập rộng đến mức nào**. Có câu trả lời này thì mới ước tính được số dân bị ảnh hưởng, những tuyến đường còn đi được, những công trình cần ưu tiên cứu hộ. Khảo sát thực địa thường không làm được vào lúc này. Vùng ngập rộng, đường bị chia cắt, và việc đi vào khu vực nguy hiểm tốn thời gian và có rủi ro.

Ảnh vệ tinh cung cấp cái nhìn từ trên cao cho cả một khu vực lớn tại cùng một thời điểm. Vì vậy nó trở thành nguồn dữ liệu chủ đạo để lập **bản đồ ngập lụt (flood mapping)**. Các chương trình quốc tế như Copernicus Emergency Management Service (EMS) của Liên minh châu Âu hay International Charter "Space and Major Disasters" đều dựa trên ảnh vệ tinh để cung cấp bản đồ ngập khẩn cấp. Tuy nhiên, phần lớn quy trình này vẫn cần chuyên gia giải đoán bằng mắt hoặc chỉnh tay. Việc đó mất nhiều giờ đến vài ngày cho mỗi sự kiện.

Câu hỏi đặt ra cho đồ án là: **có thể dùng mô hình học sâu (deep learning) để tự động khoanh vùng nước ngập trên ảnh vệ tinh độ phân giải cao, đủ chính xác và đủ nhanh để phục vụ phân tích tác động hay không?** Nếu được, bản đồ ngập có thể kết hợp ngay với dữ liệu địa hình và dữ liệu công trình để trả lời câu hỏi thực tế hơn: những ngôi nhà, con đường nào đang nằm trong vùng ngập.

## 1.2. Viễn thám và ảnh vệ tinh

### 1.2.1. Khái niệm viễn thám

**Viễn thám (remote sensing)** là khoa học thu nhận thông tin về bề mặt Trái Đất mà không cần tiếp xúc trực tiếp với đối tượng, thông qua việc đo năng lượng điện từ phản xạ hoặc phát ra từ bề mặt. Vệ tinh viễn thám mang các cảm biến ghi lại năng lượng này ở những dải bước sóng khác nhau. Mỗi dải gọi là một **kênh phổ (spectral band)**.

Mỗi loại bề mặt phản xạ ánh sáng theo một cách riêng, gọi là **đặc trưng phổ (spectral signature)**. Nước là trường hợp điển hình. Nước trong phản xạ tương đối ở dải xanh lam và xanh lục, nhưng hấp thụ gần như hoàn toàn ánh sáng ở dải **cận hồng ngoại (Near-Infrared, NIR)**. Ngược lại, thực vật khỏe mạnh phản xạ rất mạnh ở dải NIR. Sự tương phản này là nền tảng của hầu hết các phương pháp phát hiện nước bằng ảnh quang học.

```mermaid
flowchart LR
    SUN["Mặt Trời<br/>(nguồn năng lượng)"] --> SURF["Bề mặt Trái Đất<br/>nước · đất · thực vật · đô thị"]
    SURF -->|"năng lượng phản xạ<br/>theo từng bước sóng"| SAT["Cảm biến vệ tinh<br/>Blue · Green · Red · NIR"]
    SAT --> IMG["Ảnh đa phổ<br/>(multispectral image)"]
    IMG --> ANA["Phân tích:<br/>chỉ số phổ / học máy / học sâu"]
    ANA --> MAP["Bản đồ vùng nước ngập"]
```

*Hình 1.1. Nguyên lý thu nhận ảnh viễn thám quang học và quá trình tạo bản đồ ngập.*

### 1.2.2. Các đặc tính của ảnh vệ tinh

Khi chọn nguồn ảnh cho một bài toán, người ta thường xét bốn loại độ phân giải:

- **Độ phân giải không gian (spatial resolution)**, hay kích thước mặt đất của một pixel (Ground Sample Distance, GSD). Pixel 3 m nhìn được con kênh nhỏ hay dãy nhà ven sông. Pixel 30 m thì chỉ thấy các khối nước lớn.
- **Độ phân giải phổ (spectral resolution)**, tức số kênh phổ và độ rộng của mỗi kênh. Càng nhiều kênh, đặc biệt các kênh hồng ngoại sóng ngắn (Short-Wave Infrared, SWIR), thì càng dễ phân biệt các loại bề mặt.
- **Độ phân giải thời gian (temporal resolution)**, tức khoảng thời gian giữa hai lần vệ tinh chụp lại cùng một khu vực (revisit time). Với lũ lụt, yếu tố này đặc biệt quan trọng vì đỉnh lũ có thể chỉ kéo dài vài ngày.
- **Độ phân giải bức xạ (radiometric resolution)**, tức số bit dùng để lưu giá trị mỗi pixel (8 bit, 12 bit, 16 bit), quyết định mức độ chi tiết về cường độ sáng.

### 1.2.3. Ảnh quang học và ảnh radar

Có hai nhóm cảm biến chính được dùng trong lập bản đồ ngập:

**Ảnh quang học (optical imagery)** ghi lại ánh sáng Mặt Trời phản xạ, ví dụ PlanetScope, Sentinel-2, Landsat. Ảnh dễ hiểu với con người, có nhiều kênh phổ và độ phân giải cao. Hạn chế lớn nhất là **không nhìn xuyên qua mây**. Trong khi đó, lũ thường đi kèm mưa và mây dày.

**Ảnh radar khẩu độ tổng hợp (Synthetic Aperture Radar, SAR)** như Sentinel-1 chủ động phát sóng vi ba và thu tín hiệu phản hồi. Nó hoạt động được cả ngày lẫn đêm và xuyên qua mây. Mặt nước phẳng phản xạ sóng radar ra xa khỏi cảm biến nên hiện lên rất tối trên ảnh SAR. Đổi lại, ảnh SAR có nhiễu hạt (speckle), khó giải đoán và gặp khó khăn ở vùng đô thị do hiện tượng phản xạ kép.

Đồ án này tập trung vào **ảnh quang học PlanetScope** vì ba lý do. Độ phân giải 3 m đủ chi tiết cho phân tích tác động đến từng công trình. Tần suất chụp gần như hằng ngày giúp tăng khả năng có ảnh không mây sau lũ. Và tác giả có quyền truy cập dữ liệu PlanetScope qua chương trình dành cho sinh viên.

### 1.2.4. So sánh một số nguồn ảnh vệ tinh phổ biến

*Bảng 1.1. So sánh các nguồn ảnh vệ tinh thường dùng trong lập bản đồ ngập.*

| Tiêu chí | PlanetScope | Sentinel-2 | Landsat 8/9 | Sentinel-1 |
|---|---|---|---|---|
| Loại cảm biến | Quang học | Quang học | Quang học | Radar (SAR, băng C) |
| Độ phân giải không gian | ~3 m | 10 m / 20 m / 60 m | 30 m (toàn sắc 15 m) | ~10 m (chế độ IW) |
| Số kênh phổ | 4 (B, G, R, NIR); thế hệ SuperDove có 8 | 13 (có SWIR) | 11 (có SWIR) | 2 phân cực (VV, VH) |
| Chu kỳ chụp lặp | Gần như hằng ngày | ~5 ngày | ~8 ngày (kết hợp 2 vệ tinh) | ~6–12 ngày |
| Xuyên mây | Không | Không | Không | Có |
| Truy cập | Thương mại (có chương trình cho giáo dục, nghiên cứu) | Miễn phí | Miễn phí | Miễn phí |

Có thể thấy PlanetScope có lợi thế rõ rệt về độ phân giải không gian và thời gian. Bù lại, nó chỉ có 4 kênh và không có SWIR. Như sẽ phân tích ở mục 1.4, việc thiếu SWIR khiến các chỉ số phổ truyền thống kém hiệu quả hơn. Đây là một lý do quan trọng để dùng học sâu.

## 1.3. Bài toán xác định vùng nước ngập

### 1.3.1. Phát biểu bài toán

Dưới góc nhìn thị giác máy tính, xác định vùng nước ngập là bài toán **phân đoạn ngữ nghĩa nhị phân (binary semantic segmentation)**. Mô hình không chỉ trả lời "ảnh này có nước hay không" như bài toán phân loại ảnh (image classification). Nó phải gán nhãn cho **từng pixel**.

- **Đầu vào (input):** một ảnh đa phổ $X \in \mathbb{R}^{C \times H \times W}$. Trong đồ án, $C = 4$ kênh theo thứ tự Blue, Green, Red, NIR; $H$ và $W$ là chiều cao và chiều rộng (pixel).
- **Đầu ra (output):** một mặt nạ (mask) $Y \in \{0, 1\}^{H \times W}$. Giá trị $1$ là pixel nước, $0$ là không phải nước.

Trên thực tế mô hình xuất ra một bản đồ xác suất $P \in [0,1]^{H \times W}$, trong đó $P_{ij}$ là xác suất pixel $(i,j)$ là nước. Mặt nạ cuối cùng có được bằng cách so với một ngưỡng (threshold) $\tau$:

$$
\hat{Y}_{ij} = \begin{cases} 1 & \text{nếu } P_{ij} \geq \tau \\ 0 & \text{ngược lại} \end{cases}
$$

```mermaid
flowchart LR
    A["Ảnh PlanetScope<br/>4 × H × W<br/>(B, G, R, NIR)"] --> B["Mô hình phân đoạn<br/>(deep learning)"]
    B --> C["Bản đồ xác suất<br/>1 × H × W, giá trị 0–1"]
    C -->|"so ngưỡng τ"| D["Mặt nạ nước<br/>0 = không nước · 1 = nước"]
```

*Hình 1.2. Phát biểu bài toán phân đoạn vùng nước ở mức pixel.*

Đồ án xét **toàn bộ nước bề mặt (surface water)** có trên ảnh tại thời điểm chụp, bao gồm cả nước thường xuyên như sông, hồ và nước ngập do lũ. Lý do là trên một ảnh đơn lẻ, về mặt phổ, nước lũ và nước sông không khác nhau. Muốn tách riêng phần "ngập" cần thêm ảnh trước lũ hoặc bản đồ nước thường xuyên. Bước này thuộc về khâu phân tích tác động phía sau.

### 1.3.2. Những khó khăn của bài toán

Nghe có vẻ đơn giản vì nước "tối trên NIR", nhưng thực tế có nhiều yếu tố gây nhầm lẫn:

1. **Mây và bóng mây (cloud and cloud shadow).** Mây che khuất mặt đất. Bóng mây lại tối giống nước, dễ làm mô hình dự đoán nhầm thành nước.
2. **Bóng địa hình và bóng công trình.** Sườn núi khuất nắng hay bóng của nhà cao tầng cũng có giá trị phản xạ thấp.
3. **Nước đục.** Nước lũ thường mang nhiều phù sa nên phản xạ mạnh hơn nước trong ở dải đỏ và cả NIR. Lúc đó nước trông gần giống đất ướt.
4. **Thực vật ngập và nước dưới tán cây.** Khi ruộng lúa hay rừng bị ngập, cảm biến quang học chủ yếu nhìn thấy lá cây chứ không thấy nước bên dưới.
5. **Ngập đô thị (urban flooding).** Nước len lỏi giữa các dãy nhà, chiếm vài pixel, xen lẫn mái nhà, đường nhựa và bóng đổ. Đây là trường hợp khó nhất và cũng quan trọng nhất cho đánh giá thiệt hại.
6. **Mất cân bằng dữ liệu (class imbalance).** Ở nhiều ảnh, pixel nước chỉ chiếm phần nhỏ. Mô hình dễ "lười", dự đoán toàn bộ là không nước mà độ chính xác (accuracy) vẫn cao.
7. **Khan hiếm nhãn.** Gán nhãn từng pixel cho ảnh vệ tinh rất tốn công và cần chuyên gia, nên các bộ dữ liệu có nhãn chất lượng cao đều nhỏ so với các bộ dữ liệu ảnh thông thường.
8. **Khác biệt giữa các nguồn dữ liệu (domain shift).** Ảnh từ các vùng địa lý, mùa, thế hệ vệ tinh hay mức xử lý khác nhau có phân bố giá trị khác nhau. Mô hình học tốt ở vùng này chưa chắc làm tốt ở vùng khác.

## 1.4. Các hướng tiếp cận

```mermaid
flowchart TB
    ROOT["Phương pháp xác định<br/>vùng nước từ ảnh vệ tinh"]
    ROOT --> T1["Ngưỡng chỉ số phổ<br/>(spectral index thresholding)"]
    ROOT --> T2["Học máy truyền thống<br/>(traditional machine learning)"]
    ROOT --> T3["Học sâu<br/>(deep learning)"]
    T1 --> I1["NDWI, MNDWI, AWEI<br/>+ ngưỡng cố định / Otsu"]
    T2 --> I2["Random Forest, SVM<br/>trên đặc trưng từng pixel"]
    T3 --> I3["CNN encoder–decoder<br/>U-Net, DeepLab"]
    T3 --> I4["Vision Transformer<br/>SegFormer, Swin Transformer"]
```

*Hình 1.3. Phân loại các hướng tiếp cận chính.*

### 1.4.1. Phương pháp ngưỡng chỉ số phổ

Cách tiếp cận lâu đời và phổ biến nhất là tính một **chỉ số phổ (spectral index)** làm nổi bật nước rồi so với một ngưỡng. Chỉ số kinh điển là **Normalized Difference Water Index (NDWI)** do McFeeters đề xuất năm 1996:

$$
\text{NDWI} = \frac{\rho_{\text{Green}} - \rho_{\text{NIR}}}{\rho_{\text{Green}} + \rho_{\text{NIR}}}
$$

trong đó $\rho$ là giá trị phản xạ (reflectance) của từng kênh. Nước có NDWI dương, còn đất và thực vật thường có NDWI âm. Ngưỡng có thể chọn cố định (thường là $0$) hoặc tự động bằng phương pháp **Otsu**, phương pháp tìm ngưỡng chia histogram thành hai nhóm sao cho phương sai giữa hai nhóm lớn nhất.

Ưu điểm của cách này là đơn giản, nhanh, không cần dữ liệu huấn luyện và dễ giải thích. Nhược điểm cũng rõ ràng. Ngưỡng tối ưu thay đổi theo từng ảnh. Chỉ số chỉ nhìn vào từng pixel riêng lẻ, không dùng thông tin hình dạng hay ngữ cảnh xung quanh, nên dễ nhầm với bóng mây, bóng nhà và mái tôn tối. Các chỉ số cải tiến như **MNDWI** (Xu, 2006) thay kênh NIR bằng kênh SWIR để giảm nhầm lẫn với vùng đô thị. Tuy nhiên PlanetScope 4 kênh **không có SWIR**, nên không dùng được các chỉ số này.

### 1.4.2. Học máy truyền thống

Các phương pháp như **Random Forest** hay **Support Vector Machine (SVM)** học ranh giới phân loại từ dữ liệu có nhãn. Đầu vào là các đặc trưng của từng pixel: giá trị các kênh, các chỉ số phổ, đôi khi thêm đặc trưng kết cấu (texture). So với ngưỡng cố định, chúng linh hoạt hơn. Nhưng chúng vẫn phụ thuộc vào đặc trưng do con người thiết kế (hand-crafted features) và vẫn khó tận dụng ngữ cảnh không gian rộng.

### 1.4.3. Học sâu

**Học sâu (deep learning)** thay đổi cách tiếp cận. Thay vì con người thiết kế đặc trưng, mạng nơ-ron tự học đặc trưng từ dữ liệu, từ các cạnh và kết cấu đơn giản ở lớp đầu đến các khái niệm phức tạp như "dòng sông", "khu dân cư bị ngập" ở lớp sâu. Với bài toán phân đoạn, có hai họ kiến trúc chính:

- **Mạng nơ-ron tích chập (Convolutional Neural Network, CNN)** theo kiểu **encoder–decoder**, tiêu biểu là **U-Net** (Ronneberger và cộng sự, 2015). Encoder thu nhỏ ảnh để nắm ngữ cảnh, decoder phóng to trở lại để khôi phục chi tiết. Các **kết nối tắt (skip connection)** giữa hai nhánh giữ lại thông tin đường biên.
- **Vision Transformer**, dựa trên cơ chế **tự chú ý (self-attention)**. Cơ chế này cho phép mỗi vùng ảnh "nhìn" được các vùng khác trên toàn ảnh, nhờ đó nắm được quan hệ xa tốt hơn CNN. Các kiến trúc như **SegFormer** (Xie và cộng sự, 2021) và **Swin Transformer** (Liu và cộng sự, 2021) đã đạt kết quả hàng đầu trên nhiều bộ dữ liệu phân đoạn.

Trong lĩnh vực ngập lụt, nhiều bộ dữ liệu có nhãn đã được công bố để huấn luyện và đánh giá mô hình học sâu. Có thể kể Sen1Floods11 (Sentinel-1/2), WorldFloods (Sentinel-2), và gần đây là các bộ dữ liệu trên ảnh PlanetScope độ phân giải cao như FloodPlanet, RiverScope và UrbanFlood. Ba bộ dữ liệu PlanetScope này là nguồn dữ liệu chính của đồ án và được trình bày chi tiết ở Chương 3.

*Bảng 1.2. So sánh tóm tắt các hướng tiếp cận.*

| Tiêu chí | Ngưỡng chỉ số phổ | Học máy truyền thống | Học sâu |
|---|---|---|---|
| Cần dữ liệu có nhãn | Không | Ít đến vừa | Nhiều |
| Đặc trưng | Công thức cố định | Do người thiết kế | Tự học từ dữ liệu |
| Dùng ngữ cảnh không gian | Không | Hạn chế | Có, ở nhiều tỉ lệ |
| Chi phí tính toán | Rất thấp | Thấp | Cao (cần GPU) |
| Khả năng xử lý trường hợp khó (đô thị, bóng, nước đục) | Yếu | Trung bình | Tốt nhất |
| Khả năng giải thích | Cao | Trung bình | Thấp |

Đồ án chọn hướng học sâu làm phương pháp chính, đồng thời dùng NDWI làm **mô hình cơ sở (baseline)** để đo xem học sâu mang lại cải thiện bao nhiêu so với cách làm truyền thống.

## 1.5. Ứng dụng của bản đồ vùng nước ngập

Bản đồ ngập tự động có giá trị trong nhiều tình huống:

- **Ứng phó khẩn cấp.** Xác định khu dân cư bị cô lập, tuyến đường còn đi được, điểm cần ưu tiên cứu hộ và tiếp tế.
- **Đánh giá thiệt hại.** Khi chồng lớp bản đồ ngập lên dữ liệu nhà cửa, đường sá, đất nông nghiệp, có thể ước tính số công trình và diện tích bị ảnh hưởng.
- **Quy hoạch và giảm thiểu rủi ro.** Tích lũy bản đồ ngập qua nhiều sự kiện giúp nhận diện vùng thường xuyên ngập, làm căn cứ cho quy hoạch đô thị và xây dựng công trình phòng lũ.
- **Bảo hiểm và tài chính.** Cung cấp bằng chứng khách quan về phạm vi ngập để định giá rủi ro và xử lý bồi thường.
- **Kiểm chứng mô hình thủy văn.** Bản đồ ngập quan sát được dùng để hiệu chỉnh và kiểm tra các mô hình mô phỏng lũ.

Đồ án hướng đến ứng dụng thứ hai. Bản đồ nước do mô hình tạo ra được kết hợp với **mô hình số độ cao (Digital Elevation Model, DEM)** và dữ liệu công trình từ **Overture Maps** và **OpenStreetMap (OSM)** để xác định các hạ tầng nằm trong vùng ngập.

## 1.6. Mục tiêu, phạm vi và đóng góp của đề tài

### 1.6.1. Mục tiêu

Đề tài đặt ra ba mục tiêu:

1. **Xây dựng quy trình tiền xử lý** thống nhất cho nhiều bộ dữ liệu ảnh PlanetScope có nhãn nước. Quy trình gồm chuẩn hóa nhãn, chia tập theo sự kiện và cắt ảnh thành các ô (tile) 512×512 pixel, sẵn sàng cho huấn luyện.
2. **Huấn luyện và so sánh ba kiến trúc học sâu** đại diện cho ba hướng thiết kế khác nhau: U-Net với encoder ResNet34 (CNN), SegFormer-B2 (Transformer nhẹ) và UPerNet với backbone Swin-L (Transformer lớn). Từ đó chọn mô hình phù hợp nhất và so sánh với baseline NDWI.
3. **Xây dựng ứng dụng web phân tích tác động ngập**. Ứng dụng dùng mô hình đã chọn để tạo bản đồ nước, rồi kết hợp DEM và dữ liệu công trình để xác định hạ tầng bị ảnh hưởng.

### 1.6.2. Phạm vi

- **Dữ liệu:** chỉ dùng ảnh quang học **PlanetScope 4 kênh (B, G, R, NIR), độ phân giải ~3 m** từ ba bộ dữ liệu FloodPlanet, RiverScope và UrbanFlood. Ảnh Sentinel-2 (WorldFloodsv2, RiverScope phiên bản Sentinel-2) đã được thử trong giai đoạn đầu nhưng không dùng cho kết quả cuối. Lý do là chúng có độ phân giải 10 m, khác biệt với ảnh PlanetScope mà ứng dụng sẽ xử lý.
- **Bài toán:** phân đoạn nhị phân nước / không nước trên từng ảnh đơn. Không phân biệt nước lũ với nước thường xuyên ở bước mô hình.
- **Hạ tầng tính toán:** huấn luyện trên Google Colab với GPU NVIDIA T4 và L4. Suy luận triển khai trên GPU T4 (Kaggle, Colab hoặc máy ảo thuê).
- **Không bao gồm:** ảnh radar SAR, dự báo lũ, và mô phỏng thủy lực.

### 1.6.3. Đóng góp

- Một pipeline dữ liệu có thể chạy lại (reproducible) và tiếp tục khi bị ngắt giữa chừng. Pipeline đưa ba bộ dữ liệu có quy ước nhãn khác nhau về một định dạng chung, với tập kiểm tra tách theo sự kiện để tránh rò rỉ dữ liệu.
- Một so sánh có kiểm soát giữa ba kiến trúc trên cùng dữ liệu, cùng hàm mất mát và cùng cách đánh giá, có báo cáo riêng cho từng nguồn và từng sự kiện.
- Một hệ thống hoàn chỉnh từ mô hình đến ứng dụng phân tích tác động, triển khai được trên tài nguyên miễn phí hoặc chi phí thấp.

## 1.7. Tổng quan giải pháp

```mermaid
flowchart LR
    subgraph D["Dữ liệu (Chương 3)"]
        D1["FloodPlanet"] --> P["Notebook 01<br/>tiền xử lý · cắt tile 512"]
        D2["RiverScope"] --> P
        D3["UrbanFlood"] --> P
    end
    subgraph M["Mô hình (Chương 2, 4)"]
        P --> M1["ResNet34-UNet"]
        P --> M2["SegFormer-B2"]
        P --> M3["UPerNet Swin-L"]
        M1 --> S["So sánh với baseline NDWI<br/>→ chọn mô hình"]
        M2 --> S
        M3 --> S
    end
    subgraph A["Ứng dụng (Chương 5)"]
        S --> G["GPU node<br/>(suy luận)"]
        G --> W["Web app<br/>phân tích tác động"]
        DEM["DEM"] --> W
        OV["Overture / OSM<br/>công trình"] --> W
    end
```

*Hình 1.4. Tổng quan giải pháp của đồ án và vị trí của từng chương.*

## 1.8. Bố cục của đồ án

Ngoài phần mở đầu và kết luận, đồ án gồm năm chương:

- **Chương 1 — Tổng quan:** bối cảnh, bài toán, các hướng tiếp cận, mục tiêu và phạm vi của đề tài.
- **Chương 2 — Cơ sở lý thuyết:** các kiến thức nền về học sâu, ba kiến trúc mô hình được sử dụng, hàm mất mát, thuật toán tối ưu, các kỹ thuật huấn luyện và độ đo đánh giá.
- **Chương 3 — Dữ liệu và tiền xử lý:** ba bộ dữ liệu PlanetScope và toàn bộ quy trình tiền xử lý trong Notebook 01, cùng cách dữ liệu được nạp vào mô hình.
- **Chương 4 — Huấn luyện và thực nghiệm:** cấu hình huấn luyện, kết quả của ba mô hình, so sánh với baseline và lựa chọn mô hình.
- **Chương 5 — Ứng dụng phân tích tác động ngập:** kiến trúc hệ thống, tích hợp mô hình và kết quả thử nghiệm ứng dụng.

## 1.9. Kết luận chương 1

Chương 1 đã trình bày tầm quan trọng của việc xác định vùng nước ngập nhanh và chính xác, đồng thời giới thiệu ảnh vệ tinh, đặc biệt là ảnh PlanetScope độ phân giải cao, như nguồn dữ liệu phù hợp. Bài toán được phát biểu là phân đoạn ngữ nghĩa nhị phân ở mức pixel, với nhiều khó khăn thực tế: mây, bóng, nước đục, ngập đô thị và mất cân bằng dữ liệu. So với phương pháp chỉ số phổ và học máy truyền thống, học sâu có khả năng xử lý các trường hợp khó tốt hơn nhờ tự học đặc trưng và tận dụng ngữ cảnh không gian.

Chương tiếp theo trình bày cơ sở lý thuyết của các mô hình học sâu được sử dụng trong đồ án.

---

### Tài liệu tham khảo của chương

1. McFeeters, S. K. (1996). The use of the Normalized Difference Water Index (NDWI) in the delineation of open water features. *International Journal of Remote Sensing*, 17(7), 1425–1432.
2. Xu, H. (2006). Modification of normalised difference water index (NDWI) to enhance open water features in remotely sensed imagery. *International Journal of Remote Sensing*, 27(14), 3025–3033.
3. Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Transactions on Systems, Man, and Cybernetics*, 9(1), 62–66.
4. Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *MICCAI 2015*.
5. Xie, E., et al. (2021). SegFormer: Simple and efficient design for semantic segmentation with Transformers. *NeurIPS 2021*.
6. Liu, Z., et al. (2021). Swin Transformer: Hierarchical Vision Transformer using shifted windows. *ICCV 2021*.
7. Bonafilia, D., et al. (2020). Sen1Floods11: A georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1. *CVPR Workshops 2020*.
8. Mateo-Garcia, G., et al. (2021). Towards global flood mapping onboard low cost satellites with machine learning. *Scientific Reports*, 11, 7249.
9. Copernicus Emergency Management Service — https://emergency.copernicus.eu
10. Planet Labs — PlanetScope product specifications — https://www.planet.com

> *Ghi chú khi hoàn thiện:* bổ sung trích dẫn bài báo gốc của FloodPlanet, RiverScope và UrbanFlood (đối chiếu với trang Zenodo / CyVerse của từng bộ dữ liệu), và số liệu thiệt hại cụ thể của bão Yagi nếu muốn đưa vào mục 1.1.
