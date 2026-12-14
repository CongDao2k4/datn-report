# CHƯƠNG 1: TỔNG QUAN

## 1.1. Đặt vấn đề

Lũ lụt là loại thiên tai xảy ra thường xuyên nhất và gây thiệt hại trên diện rộng nhất trên thế giới. Một trận lũ có thể làm ngập hàng trăm đến km² chỉ trong vài ngày, gây chia cắt giao thông và tàn phá nhà cửa, mùa màng cùng cơ sở hạ tầng. Việt Nam có địa hình dốc từ tây sang đông, mạng lưới sông dày đặc và chịu ảnh hưởng mạnh của bão và áp thấp nhiệt đới, nên thuộc nhóm quốc gia chịu tác động nặng nề nhất.

Khi lũ xảy ra, câu hỏi đầu tiên mà cơ quan ứng phó cần trả lời là **nước đang ngập ở đâu và ngập rộng đến mức nào**. Thông tin này là cơ sở để ước tính số dân bị ảnh hưởng, xác định các tuyến đường còn khả năng lưu thông và ưu tiên công tác cứu hộ.

Ảnh vệ tinh cung cấp góc quan sát bao quát trên diện rộng tại cùng một thời điểm, do đó trở thành nguồn dữ liệu chủ đạo để lập **bản đồ ngập lụt (flood mapping)**.

Câu hỏi đặt ra cho đồ án là: **có thể dùng mô hình học sâu (deep learning) để tự động khoanh vùng nước ngập trên ảnh vệ tinh độ phân giải cao, đủ chính xác và đủ nhanh để phục vụ phân tích tác động hay không?** Khi đó, bản đồ ngập có thể được kết hợp trực tiếp với dữ liệu các khu dân cư, công trình và tuyến giao thông nằm trong phạm vi ngập.

## 1.2. Viễn thám và ảnh vệ tinh

### 1.2.1. Khái niệm viễn thám

Mỗi loại bề mặt phản xạ ánh sáng theo một cách riêng, gọi là **đặc trưng phổ (spectral signature)**. Nước là trường hợp điển hình. Nước trong phản xạ tương đối ở dải xanh lam và xanh lục, nhưng hấp thụ gần như hoàn toàn ánh sáng ở dải **cận hồng ngoại (Near-Infrared, NIR)**. Ngược lại, thực vật khỏe mạnh phản xạ rất mạnh ở dải NIR. Sự tương phản này là nền tảng của hầu hết các phương pháp phát hiện nước bằng ảnh quang học.

![Hình 1.1. Nguyên lý thu nhận ảnh viễn thám quang học và quá trình tạo bản đồ ngập.](../images/chuong-1/hinh-1-1.png)

*Hình 1.1. Nguyên lý thu nhận ảnh viễn thám quang học và quá trình tạo bản đồ ngập.*

### 1.2.2. Các đặc tính của ảnh vệ tinh

Khi lựa chọn nguồn ảnh cho bài toán viễn thám, cần xem xét bốn loại độ phân giải cơ bản:

-   **Độ phân giải không gian (spatial resolution)**, hay kích thước mặt đất của một pixel (Ground Sample Distance, GSD). Ở độ phân giải 3 m, ảnh có thể phân biệt được các kênh rạch nhỏ hoặc dãy công trình ven sông, trong khi ở độ phân giải 30 m chỉ nhận diện được các vùng nước có diện tích lớn.

-   **Độ phân giải phổ (spectral resolution)**, tức số kênh phổ và độ rộng của mỗi kênh. Càng nhiều kênh, đặc biệt các kênh hồng ngoại sóng ngắn (Short-Wave Infrared, SWIR), thì càng dễ phân biệt các loại bề mặt.

-   **Độ phân giải thời gian (temporal resolution)**, tức khoảng thời gian giữa hai lần vệ tinh chụp lại cùng một khu vực (revisit time). Với lũ lụt, yếu tố này đặc biệt quan trọng vì đỉnh lũ có thể chỉ kéo dài vài ngày.

-   **Độ phân giải bức xạ (radiometric resolution)**, tức số bit dùng để lưu giá trị mỗi pixel (8 bit, 12 bit, 16 bit), quyết định mức độ chi tiết về cường độ sáng.

### 1.2.3. Ảnh quang học và ảnh radar

Có hai nhóm cảm biến chính được dùng trong lập bản đồ ngập:

Đồ án này tập trung vào **ảnh quang học PlanetScope** vì ba lý do chính. Thứ nhất, độ phân giải 3 m đáp ứng yêu cầu phân tích tác động ở cấp độ công trình. Thứ hai, tần suất chụp lặp gần như hằng ngày giúp tăng xác suất thu được ảnh ít mây ngay sau sự kiện lũ. Thứ ba, nguồn dữ liệu PlanetScope có thể được tiếp cận hợp pháp thông qua chương trình cấp quyền nghiên cứu dành cho sinh viên.

### 1.2.4. So sánh một số nguồn ảnh vệ tinh phổ biến

*Bảng 1.1. So sánh các nguồn ảnh vệ tinh thường dùng trong lập bản đồ ngập.*

| **Tiêu chí**            | **PlanetScope**                         | **Sentinel-2**     | **Landsat 8/9**              | **Sentinel-1**      |
|---------------|---------------|---------------|---------------|---------------|
| Loại cảm biến           | Quang học                               | Quang học          | Quang học                    | Radar (SAR, băng C) |
| Độ phân giải không gian | \~3 m                                   | 10 m / 20 m / 60 m | 30 m (toàn sắc 15 m)         | \~10 m (chế độ IW)  |
| Số kênh phổ             | 4 (B, G, R, NIR); thế hệ SuperDove có 8 | 13 (có SWIR)       | 11 (có SWIR)                 | 2 phân cực (VV, VH) |
| Chu kỳ chụp lặp         | \~3 ngày để có 1 bức ảnh rõ.            | \~5-7 ngày         | \~8 ngày (kết hợp 2 vệ tinh) | \~6–12 ngày         |
| Xuyên mây               | Không                                   | Không              | Không                        | Có                  |
| Truy cập                | Thương mại                              | Miễn phí           | Miễn phí                     | Miễn phí            |

## 1.3. Bài toán xác định vùng nước ngập

### 1.3.1. Phát biểu bài toán

Dưới góc nhìn thị giác máy tính, xác định vùng nước ngập là bài toán **phân đoạn ngữ nghĩa nhị phân (binary semantic segmentation)**. Khác với bài toán phân loại ảnh (image classification) chỉ dự đoán một nhãn chung cho toàn ảnh, mô hình phân đoạn phải gán nhãn cho **từng pixel**.

-   **Đầu vào (input):** một ảnh đa phổ $X\in R^{C\times H\times W}$. Trong đồ án, $C=4$ kênh theo thứ tự Blue, Green, Red, NIR; $H$ và $W$ là chiều cao và chiều rộng (pixel).

-   **Đầu ra (output):** một mặt nạ (mask) $Y\in\{0,1{\}}^{H\times W}$. Giá trị $1$ là pixel nước, $0$ là không phải nước.

Trên thực tế mô hình xuất ra một bản đồ xác suất $P\in [0,1{]}^{H\times W}$, trong đó $P_{ij}$ là xác suất pixel $\left( j \right)$ là nước. Mặt nạ cuối cùng có được bằng cách so với một ngưỡng (threshold) $\tau$:

![Hình 1.2. Phát biểu bài toán phân đoạn vùng nước ở mức pixel.](../images/chuong-1/hinh-1-2.png)

*Hình 1.2. Phát biểu bài toán phân đoạn vùng nước ở mức pixel.*

Đồ án xét **toàn bộ nước bề mặt (surface water)** có trên ảnh tại thời điểm chụp, bao gồm cả nước thường xuyên như sông, hồ và nước ngập do lũ. Lý do là trên một ảnh đơn lẻ, về mặt phổ, nước lũ và nước sông không khác nhau. Để tách riêng phạm vi ngập mới phát sinh, cần đối chiếu bổ sung với ảnh trước lũ hoặc bản đồ mặt nước thường xuyên ở bước phân tích tác động phía sau.

### 1.3.2. Những khó khăn của bài toán

Mặc dù nước bề mặt có đặc trưng phản xạ thấp trên kênh cận hồng ngoại (NIR), bài toán phân đoạn vùng nước từ ảnh quang học thực tế vẫn đối mặt với nhiều yếu tố gây nhầm lẫn:

1.  **Mây và bóng mây (cloud and cloud shadow).** Mây che khuất hoàn toàn bề mặt đất, trong khi bóng mây có cường độ phản xạ thấp tương tự nước, dễ gây dự đoán dương tính giả (false positive).

2.  **Bóng địa hình và bóng công trình.** Các sườn núi khuất sáng hoặc vùng bóng đổ của nhà cao tầng cũng có giá trị phản xạ thấp, dễ bị nhầm lẫn với mặt nước.

3.  **Nước đục.** Nước lũ thường mang hàm lượng phù sa cao nên phản xạ mạnh hơn nước trong ở cả kênh đỏ (Red) và cận hồng ngoại (NIR), khiến đặc trưng phổ của nước tiệm cận với đất ẩm.

4.  **Ngập đô thị (urban flooding).** Vùng nước thường phân bố hẹp và phân mảnh (đôi khi chỉ rộng vài pixel), xen kẽ với mái nhà, mặt đường nhựa và bóng đổ. Đây là kịch bản phức tạp nhất nhưng cũng có ý nghĩa lớn nhất trong đánh giá thiệt hại.

5.  **Mất cân bằng dữ liệu (class imbalance).** Trên nhiều ảnh vệ tinh, lớp nước chỉ chiếm tỉ lệ nhỏ. Khi đó, mô hình dễ bị thiên lệch về lớp đa số (dự đoán toàn bộ là không nước) nhưng vẫn đạt độ chính xác tổng thể (accuracy) cao.

6.  **Khan hiếm nhãn.** Việc gán nhãn ở mức pixel cho ảnh vệ tinh đòi hỏi nhiều công sức và kiến thức chuyên môn, nên các bộ dữ liệu có nhãn chất lượng cao thường có quy mô hạn chế so với các bộ dữ liệu ảnh tự nhiên.

7.  **Khác biệt giữa các nguồn dữ liệu (domain shift).** Ảnh thu nhận từ các vùng địa lý, thời điểm, thế hệ vệ tinh hoặc mức xử lý khác nhau có phân bố giá trị phổ không đồng nhất, khiến mô hình đạt hiệu năng cao trên một khu vực chưa chắc tổng quát hóa tốt sang khu vực khác.

## 1.4. Các hướng tiếp cận

![Hình 1.3. Phân loại các hướng tiếp cận chính.](../images/chuong-1/hinh-1-3.png)

*Hình 1.3. Phân loại các hướng tiếp cận chính.*

### 1.4.1. Phương pháp ngưỡng chỉ số phổ

Cách tiếp cận lâu đời và phổ biến nhất là tính một **chỉ số phổ (spectral index)** làm nổi bật nước rồi so với một ngưỡng. Chỉ số kinh điển là **Normalized Difference Water Index (NDWI)** do McFeeters đề xuất năm 1996:

$$
\mathrm{NDWI}=\frac{{\rho}_{\mathrm{Green}}-{\rho}_{\mathrm{NIR}}}{{\rho}_{\mathrm{Green}}+{\rho}_{\mathrm{NIR}}}
$$

trong đó $\rho$ là giá trị phản xạ (reflectance) của từng kênh. Nước có NDWI dương, còn đất và thực vật thường có NDWI âm. Ngưỡng có thể chọn cố định (thường là $0$) hoặc tự động bằng phương pháp **Otsu**, phương pháp tìm ngưỡng chia histogram thành hai nhóm sao cho phương sai giữa hai nhóm lớn nhất.

Ưu điểm của cách này là đơn giản, nhanh, không cần dữ liệu huấn luyện và dễ giải thích. Nhược điểm cũng rõ ràng. Ngưỡng tối ưu thay đổi theo từng ảnh. Chỉ số phổ chỉ xét giá trị của từng pixel độc lập mà không khai thác thông tin hình học hay ngữ cảnh không gian lân cận, nên dễ nhầm lẫn với bóng mây, bóng công trình và mái kim loại tối màu. Các chỉ số cải tiến như **MNDWI** (Xu, 2006) thay kênh NIR bằng kênh SWIR để giảm nhầm lẫn với vùng đô thị. Tuy nhiên PlanetScope 4 kênh **không có SWIR**, nên không thể áp dụng các chỉ số này.

### 1.4.2. Học máy truyền thống

Các phương pháp như **Support Vector Machine (SVM) hay cây quyết định** học ranh giới phân loại từ dữ liệu có nhãn. Đầu vào là các đặc trưng của từng pixel: giá trị các kênh, các chỉ số phổ, đôi khi thêm đặc trưng kết cấu (texture). So với phương pháp ngưỡng cố định, các mô hình học máy truyền thống linh hoạt hơn, nhưng vẫn phụ thuộc vào bộ đặc trưng thủ công (hand-crafted features) và hạn chế trong việc khai thác ngữ cảnh không gian quy mô rộng.

### 1.4.3. Học sâu

-   **Mạng nơ-ron tích chập (Convolutional Neural Network, CNN)** theo kiểu **encoder–decoder**, tiêu biểu là **U-Net** (Ronneberger và cộng sự, 2015). Encoder thu nhỏ ảnh để nắm ngữ cảnh, decoder phóng to trở lại để khôi phục chi tiết. Các **kết nối tắt (skip connection)** giữa hai nhánh giữ lại thông tin đường biên.

-   **Vision Transformer**, dựa trên cơ chế **tự chú ý (self-attention)**. Cơ chế này cho phép mỗi vùng ảnh tương tác trực tiếp với mọi vùng khác trên toàn ảnh, nhờ đó nắm bắt quan hệ phụ thuộc tầm xa hiệu quả hơn so với CNN. Gần đây, các mô hình nền tảng địa không gian (Geospatial Foundation Model) dùng kiến trúc Vision Transformer như Clay v1.5 được tiền huấn luyện trên hàng chục triệu ảnh vệ tinh đa phổ giúp tăng cường ngữ cảnh toàn cục cho bài toán phân đoạn viễn thám.

Trong lĩnh vực ngập lụt, nhiều bộ dữ liệu có nhãn đã được công bố để huấn luyện và đánh giá mô hình học sâu. Có thể kể Sen1Floods11 (Sentinel-1/2), WorldFloods (Sentinel-2), và gần đây là các bộ dữ liệu trên ảnh PlanetScope độ phân giải cao như FloodPlanet, RiverScope và UrbanFlood. Ba bộ dữ liệu PlanetScope này là nguồn dữ liệu chính của đồ án và được trình bày chi tiết ở Chương 3.

*Bảng 1.2. So sánh tóm tắt các hướng tiếp cận.*

| **Tiêu chí**                                           | **Ngưỡng chỉ số phổ** | **Học máy truyền thống** | **Học sâu**       |
|------------------|------------------|------------------|------------------|
| Cần dữ liệu có nhãn                                    | Không                 | Ít đến vừa               | Nhiều             |
| Đặc trưng                                              | Công thức cố định     | Do người thiết kế        | Tự học từ dữ liệu |
| Dùng ngữ cảnh không gian                               | Không                 | Hạn chế                  | Có, ở nhiều tỉ lệ |
| Chi phí tính toán                                      | Rất thấp              | Thấp                     | Cao (cần GPU)     |
| Khả năng xử lý trường hợp khó (đô thị, bóng, nước đục) | Yếu                   | Trung bình               | Tốt nhất          |
| Khả năng giải thích                                    | Cao                   | Trung bình               | Thấp              |

Đồ án chọn hướng học sâu làm phương pháp chính, đồng thời dùng NDWI làm **mô hình cơ sở (baseline)** nhằm định lượng mức cải thiện của các mô hình học sâu so với phương pháp truyền thống.

## 1.5. Ứng dụng của bản đồ vùng nước ngập

Bản đồ ngập tự động có giá trị trong nhiều tình huống:

-   **Ứng phó khẩn cấp.** Xác định khu dân cư bị cô lập, tuyến đường còn đi được, điểm cần ưu tiên cứu hộ và tiếp tế.

-   **Đánh giá thiệt hại.** Khi chồng lớp bản đồ ngập lên dữ liệu nhà cửa, đường sá, đất nông nghiệp, có thể ước tính số công trình và diện tích bị ảnh hưởng.

-   **Kiểm chứng mô hình thủy văn.** Bản đồ ngập quan sát được dùng để hiệu chỉnh và kiểm tra các mô hình mô phỏng lũ.

Đồ án hướng đến ứng dụng thứ hai và phát triển thêm ứng dụng thứ nhất. Bản đồ nước do mô hình tạo ra được kết hợp dữ liệu công trình, từ **OpenStreetMap (OSM)** để xác định các hạ tầng nằm trong vùng ngập.

## 1.6. Mục tiêu, phạm vi và đóng góp của đề tài

### 1.6.1. Mục tiêu

Đề tài đặt ra ba mục tiêu:

1.  **Xây dựng quy trình tiền xử lý** thống nhất cho nhiều bộ dữ liệu ảnh PlanetScope có nhãn nước. Quy trình gồm chuẩn hóa nhãn, chia tập theo sự kiện và cắt ảnh thành các ô (tile) 512×512 pixel, sẵn sàng cho huấn luyện.

2.  **Huấn luyện và so sánh hai kiến trúc học sâu đại diện cho hai hướng thiết kế: U-Net với encoder ResNet34 (CNN thuần) và ClayV1.5 UNet Hybrid (kết hợp CNN với mô hình nền tảng địa không gian Clay v1.5). Từ đó chọn mô hình phù hợp nhất và đối chiếu với baseline NDWI.**

3.  **Xây dựng ứng dụng web phân tích tác động ngập**. Ứng dụng dùng mô hình đã chọn để tạo bản đồ nước, rồi kết hợp dữ liệu công trình và hạ tầng giao thông để xác định hạ tầng bị ảnh hưởng.

### 1.6.2. Phạm vi

-   **Dữ liệu:** chỉ dùng ảnh quang học **PlanetScope 4 kênh (B, G, R, NIR), độ phân giải \~3 m** từ ba bộ dữ liệu FloodPlanet, RiverScope và UrbanFlood. Ảnh Sentinel-2 (WorldFloodsv2, RiverScope phiên bản Sentinel-2) đã được thử trong giai đoạn đầu nhưng không dùng cho kết quả cuối. Lý do là chúng có độ phân giải 10 m, khác biệt với ảnh PlanetScope mà ứng dụng sẽ xử lý.

-   **Bài toán:** phân đoạn nhị phân nước / không nước trên từng ảnh đơn. Không phân biệt nước lũ với nước thường xuyên ở bước mô hình.

-   **Hạ tầng tính toán:** huấn luyện trên Google Colab với GPU NVIDIA T4 và L4. Suy luận triển khai trên GPU T4 (Kaggle, Colab hoặc máy ảo thuê).

-   **Không bao gồm:** ảnh radar SAR, dự báo lũ, và mô phỏng thủy lực.

### 1.6.3. Đóng góp

-   Một pipeline dữ liệu có thể chạy lại (reproducible) và tiếp tục khi bị ngắt giữa chừng. Pipeline đưa ba bộ dữ liệu có quy ước nhãn khác nhau về một định dạng chung, với tập kiểm tra tách theo sự kiện để tránh rò rỉ dữ liệu.

-   Một so sánh có kiểm soát giữa hai kiến trúc trên cùng dữ liệu, cùng hàm mất mát và cùng cách đánh giá, có báo cáo riêng cho từng nguồn và từng sự kiện.

-   Một hệ thống hoàn chỉnh từ mô hình đến ứng dụng phân tích tác động, triển khai được trên tài nguyên miễn phí hoặc chi phí thấp.

## 1.7. Tổng quan giải pháp

![Hình 1.4. Tổng quan giải pháp của đồ án và vị trí của từng chương.](../images/chuong-1/hinh-1-4.png)

*Hình 1.4. Tổng quan giải pháp của đồ án và vị trí của từng chương.*

## 1.8. Bố cục của đồ án

Ngoài phần mở đầu và kết luận, đồ án gồm năm chương:

-   **Chương 1 — Tổng quan:** bối cảnh, bài toán, các hướng tiếp cận, mục tiêu và phạm vi của đề tài.

-   **Chương 2 — Cơ sở lý thuyết:** các kiến thức nền về học sâu, hai kiến trúc mô hình được sử dụng, hàm mất mát, thuật toán tối ưu, các kỹ thuật huấn luyện và độ đo đánh giá.

-   **Chương 3 — Dữ liệu và tiền xử lý:** ba bộ dữ liệu PlanetScope và toàn bộ quy trình tiền xử lý trong Notebook 01, cùng cách dữ liệu được nạp vào mô hình.

-   **Chương 4 — Huấn luyện và thực nghiệm:** cấu hình huấn luyện, kết quả của hai mô hình, so sánh với baseline và lựa chọn mô hình.

-   **Chương 5 — Ứng dụng phân tích tác động ngập:** kiến trúc hệ thống, tích hợp mô hình và kết quả thử nghiệm ứng dụng.

## 1.9. Kết luận chương 1

Chương 1 đã trình bày tầm quan trọng của việc xác định vùng nước ngập nhanh và chính xác, đồng thời giới thiệu ảnh vệ tinh, đặc biệt là ảnh PlanetScope độ phân giải cao, như nguồn dữ liệu phù hợp. Bài toán được phát biểu là phân đoạn ngữ nghĩa nhị phân ở mức pixel, với nhiều khó khăn thực tế: mây, bóng, nước đục, ngập đô thị và mất cân bằng dữ liệu. So với phương pháp chỉ số phổ và học máy truyền thống, học sâu có khả năng xử lý các trường hợp khó tốt hơn nhờ tự học đặc trưng và tận dụng ngữ cảnh không gian.

Chương tiếp theo trình bày cơ sở lý thuyết của các mô hình học sâu được sử dụng trong đồ án.

### Tài liệu tham khảo của chương

1.  McFeeters, S. K. (1996). The use of the Normalized Difference Water Index (NDWI) in the delineation of open water features. *International Journal of Remote Sensing*, 17(7), 1425–1432.

2.  Xu, H. (2006). Modification of normalised difference water index (NDWI) to enhance open water features in remotely sensed imagery. *International Journal of Remote Sensing*, 27(14), 3025–3033.

3.  Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Transactions on Systems, Man, and Cybernetics*, 9(1), 62–66.

4.  Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *MICCAI 2015*.

5.  Clay Foundation (2024). Clay Foundation Model v1.5: An open-source geospatial foundation model for Earth observation. https://madewithclay.org

6.  Bonafilia, D., et al. (2020). Sen1Floods11: A georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1. *CVPR Workshops 2020*.

7.  Mateo-Garcia, G., et al. (2021). Towards global flood mapping onboard low cost satellites with machine learning. *Scientific Reports*, 11, 7249.

8.  Copernicus Emergency Management Service — https://emergency.copernicus.eu

9.  Planet Labs — PlanetScope product specifications — https://www.planet.com

10. Zhang, Z., và cộng sự (2025). FloodPlanet. Journal of Remote Sensing. https://doi.org/10.34133/remotesensing.0575

11. RiverScope: High-Resolution River Masking Dataset. Zenodo. https://doi.org/10.5281/zenodo.15376394

12. Mukherjee, R., và cộng sự (2024). Rohit_UrbanFloodObservation_2024. CyVerse Data Commons. https://doi.org/10.25739/g68g-5356
