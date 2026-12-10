# CHƯƠNG 3: DỮ LIỆU VÀ TIỀN XỬ LÝ

## 3.1. Tổng quan quy trình dữ liệu

Ba bộ dữ liệu được công bố bởi các nhóm nghiên cứu khác nhau. Mỗi bộ có định dạng ảnh, kiểu dữ liệu, quy ước nhãn và cách chia tập riêng. Nếu để mỗi notebook huấn luyện tự xử lý các khác biệt này, mã nguồn sẽ trùng lặp, khó kiểm soát và dễ sai lệch giữa các mô hình. Vì vậy, đồ án tách biệt toàn bộ bước tiền xử lý dữ liệu thành một giai đoạn độc lập, với nguyên tắc:

> ***Tiền xử lý chịu trách nhiệm toàn bộ việc xử lý dữ liệu.** Các model muốn huấn luyện chỉ đồng bộ thư mục prepared/ đã chuẩn bị sẵn về ổ đĩa cục bộ và đọc tile. Hai mô hình nhờ đó dùng **chính xác cùng một dữ liệu**, là điều kiện để so sánh công bằng.*

![Hình 3.1. Luồng dữ liệu từ nguồn thô đến mô hình.](../images/chuong-3/hinh-3-1.png)

*Hình 3.1. Luồng dữ liệu từ nguồn thô đến mô hình.*

## 3.2. Ảnh vệ tinh PlanetScope

-   **Độ phân giải không gian khoảng 3 m** (sản phẩm đã nắn chỉnh trực giao, orthorectified), đủ chi tiết để nhận diện kênh rạch nhỏ, tuyến đường và các dãy công trình.

-   **Bốn kênh phổ** được dùng trong đồ án: **Blue, Green, Red, NIR**. Thế hệ vệ tinh SuperDove mới có 8 kênh, nhưng bốn kênh này có mặt ở mọi thế hệ. Giới hạn ở bốn kênh giúp mô hình dùng được với cả ảnh cũ lẫn ảnh mới.

-   **Không có kênh SWIR.** Đây là điểm khác biệt quan trọng so với Sentinel-2 và Landsat, và là lý do các chỉ số như MNDWI không áp dụng được (xem Chương 1).

Trong toàn bộ đồ án, thứ tự kênh được cố định là **\[Blue, Green, Red, NIR\]** từ khâu đọc ảnh đến khâu suy luận trong ứng dụng.

### Lý do chỉ sử dụng dữ liệu PlanetScope

Ở giai đoạn đầu, pipeline có xử lý thêm hai nguồn ảnh **Sentinel-2**: bộ **WorldFloodsv2** và phiên bản Sentinel-2 của RiverScope. Notebook 01 vẫn giữ mã để xử lý hai nguồn này. Tuy nhiên kết quả cuối cùng **chỉ dùng ba nguồn PlanetScope**, vì các lý do sau:

1.  **Nhất quán với dữ liệu khi triển khai.** Ứng dụng web xử lý ảnh PlanetScope. Mô hình nên được huấn luyện trên đúng loại ảnh đó.

2.  **Khác biệt độ phân giải.** Sentinel-2 có độ phân giải 10 m. Dù được nội suy về lưới 3 m, chi tiết quang học thực vẫn là 10 m. Việc kết hợp hai nguồn ảnh buộc mô hình phải học đồng thời trên hai miền dữ liệu có mức độ chi tiết không tương đồng.

3.  **Khác biệt bức xạ.** Hai cảm biến có đáp ứng phổ và mức xử lý khác nhau. Trộn lẫn đòi hỏi các bước hiệu chỉnh phức tạp mà không chắc mang lại lợi ích.

## 3.3. Các bộ dữ liệu sử dụng

### 3.3.1. FloodPlanet

-   **366 ảnh**, mỗi ảnh 1024×1024 pixel, thuộc **19 sự kiện lũ**. Các sự kiện được tổ chức theo thư mục, ví dụ Bangladesh, Colombia, Somalia, Uzbekistan.

-   Ảnh lưu dạng **8-bit** (0–255, lưu ở kiểu uint16; phân vị 99,9% đạt 232–249; nhãn gốc lưu kiểu uint8 hoặc float32).

-   Nhãn có ba mã: **0, 1, 2**. Mã 2 là nước, mã 1 là không nước. Mã 0 không mang thông tin nước hay không nước nên được bỏ qua khi huấn luyện.

Đây là nguồn quan trọng nhất của đồ án vì nó đại diện trực tiếp cho bài toán: nước lũ trên nhiều dạng địa hình, nhiều vùng khí hậu khác nhau.

### 3.3.2. RiverScope

-   **1145 ảnh PlanetScope** thuộc 235 đoạn sông (reach_id), kích thước không đồng đều từ 19×166 đến 500×500 pixel (đều nhỏ hơn 512×512), độ phân giải 3 m.

-   Ảnh lưu dạng **số thực (float32)**, giá trị là hệ số phản xạ bề mặt (surface reflectance) trong khoảng \[0, 1\].

-   Nhãn có các mã 0, 1, 2, 3, 255, cùng giá trị NoData rất âm (khoảng $-3{,}4\times 10^{38}$). Mã 0 là không nước; mã 1 và 2 được gộp thành nước; mã 3, 255 và NoData được bỏ qua.

-   Tác giả cung cấp sẵn **cách chia chính thức** train.csv, valid.csv, test.csv, đã tách theo vị trí địa lý.

RiverScope bổ sung cho FloodPlanet các ví dụ về **sông nhỏ, kênh hẹp và đường bờ phức tạp**, những đối tượng chỉ rộng vài pixel và đòi hỏi mô hình có độ chính xác biên cao.

### 3.3.3. UrbanFlood (UrbanFloodObservation)

-   **231 cặp ảnh–nhãn PlanetScope** thuộc **14 sự kiện ngập đô thị**. Mỗi sự kiện được nhận diện bằng mã địa điểm (SiteID) gồm 3 chữ cái.

-   Mỗi ảnh có kích thước đồng nhất 1024×1024 pixel, lưu dạng số thực float32 (hệ số phản xạ bề mặt, thang unit).

-   Nhãn có ba mã: **0** (không nước), **1** (nước), **255** (bỏ qua).

Ngập đô thị là trường hợp khó nhất (Chương 1, mục 1.3.2): vùng nước phân bố hẹp giữa các công trình, xen kẽ với bóng đổ và mặt đường. Đây cũng là trường hợp quan trọng nhất cho phân tích tác động đến hạ tầng.

*Bảng 3.1. Tóm tắt ba bộ dữ liệu PlanetScope.*

| **Thuộc tính**           | **FloodPlanet**           | **RiverScope**           | **UrbanFlood**            |
|------------------|------------------|------------------|------------------|
| Chủ đề                   | Lũ lụt (nhiều quốc gia)   | Nước sông                | Ngập đô thị               |
| Số ảnh gốc               | 366                       | 1145                     | 231                       |
| Kích thước ảnh           | 1024×1024                 | 19×166 đến 500×500       | 1024×1024                 |
| Kiểu dữ liệu ảnh         | uint16 (miền 8-bit 0–255) | float32 (reflectance)    | float32 (reflectance)     |
| Thang quy đổi (scale)    | 8bit                      | unit                     | unit                      |
| Đơn vị nhóm khi chia tập | Sự kiện (19)              | Đoạn sông (235 reach_id) | Sự kiện (14, theo SiteID) |
| Nguồn công bố            | Zenodo 15238572           | Zenodo 15376394          | CyVerse (2024)            |

### 3.3.4. Khảo sát dữ liệu thô (EDA)

Trước khi xây dựng quy trình tiền xử lý, đồ án tiến hành khảo sát dữ liệu thô (Exploratory Data Analysis — EDA) trong Notebook 00 trên toàn bộ **1.742 cặp ảnh–nhãn PlanetScope** gốc (tổng dung lượng 11,43 GiB sau khi giải nén chọn lọc, loại bỏ dữ liệu Sentinel-2 của RiverScope). Kết quả kiểm tra xác nhận 100% ảnh và nhãn ghép cặp đầy đủ (0 tệp thiếu cặp) và toàn bộ 235 đoạn sông của RiverScope được phân tách độc lập giữa ba tập train, validation và test gốc. Các chỉ tiêu định lượng chính thu được từ bước khảo sát được tổng hợp trong Bảng 3.1a.

*Bảng 3.1a. Kết quả khảo sát dữ liệu thô (EDA) trên ba nguồn ảnh PlanetScope.*

| **Chỉ tiêu khảo sát**                  | **FloodPlanet**                             | **RiverScope**                         | **UrbanFlood**                 |
|--------------------|------------------|------------------|-----------------|
| Số ảnh / nhóm (min–median–max)         | 366 / 19 sự kiện (4–15–100)                 | 1.145 / 235 reach (1–3–78)             | 231 / 14 sự kiện (2–13–41)     |
| Kích thước & kiểu ảnh / nhãn gốc       | 1024×1024 · uint16 (8-bit) / float32, uint8 | 19×166 đến 500×500 · float32 / float32 | 1024×1024 · float32 / uint8    |
| Khớp không gian (shape / CRS / Affine) | 100% / 99,7% / 317 ảnh lệch ≤ 1,00 px       | 100% / 100% / 0 ảnh lệch               | 100% / 100% / 0 ảnh lệch       |
| Mã nhãn gốc (% pixel nhãn)             | 1: 54,6%; 2: 45,4%                          | 0: 76,6%; 1: 19,6%; 2: 3,9%; 3: \~0,0% | 0: 64,3%; 1: 35,7%             |
| Tỉ lệ Valid / Ignore / Nước trên Valid | 99,1% / 0,9% / 45,8%                        | 83,4% / 16,6% / 28,1%                  | 100,0% / 0,0% / 35,7%          |
| Trung vị NIR (Nước / Khô; ΔNIR)        | 0,1725 / 0,4745 (Δ = 0,3020)                | 0,1018 / 0,5484 (Δ = 0,4466)           | 0,1138 / 0,2881 (Δ = 0,1743)   |
| Trung vị NDWI (Nước / Khô; ΔNDWI)      | −0,1364 / −0,4545 (Δ = 0,3182)              | −0,1386 / −0,6366 (Δ = 0,4980)         | −0,1068 / −0,5175 (Δ = 0,4107) |

-   **Phân bố quy mô lệch mạnh theo sự kiện và đoạn sông (Hình 3.1a):** Riêng sự kiện Bolivia chiếm 100/366 ảnh của FloodPlanet (27,3%) trong khi US-Arkansas chỉ có 4 ảnh; tương tự, UrbanFlood dao động từ 2 đến 41 ảnh/sự kiện và RiverScope từ 1 đến 78 ảnh/đoạn sông. Đặc điểm này cho thấy cần chia tập theo nhóm sự kiện độc lập (mục 3.6), cân bằng xác suất lấy mẫu giữa ba nguồn (mục 3.12) và đánh giá theo trung bình từng sự kiện nhằm tránh hiện tượng một vài sự kiện lớn chi phối kết quả chung.

-   **Khác biệt định dạng, kích thước và sai lệch tọa độ gốc:** FloodPlanet lưu kiểu uint16 với miền giá trị 8-bit (0–255), còn RiverScope và UrbanFlood lưu phản xạ float32 (\[0, 1\]). Riêng RiverScope có kích thước không đồng đều (19×166 đến 500×500) và 16,6% diện tích viền không có dữ liệu (All-Zero), do đó cần đệm khung 512×512 kèm gán nhãn bỏ qua 255 thay vì co giãn làm sai lệch độ phân giải 3 m. Ngoài ra, 317/366 ảnh FloodPlanet có độ lệch gốc Affine nhỏ (tối đa 1,00 px) nhưng vẫn khớp lưới điểm ảnh 1–1, làm cơ sở cho chính sách căn chỉnh pixel_grid ở bước tiền xử lý.

-   **Không đồng nhất mã nhãn và mất cân bằng lớp nước:** Ba nguồn sử dụng ba quy ước mã nhãn khác nhau và tỉ lệ điểm ảnh nước chỉ chiếm 28,1%–45,8% diện tích hợp lệ (nhiều ảnh sông hẹp có tỉ lệ nước thấp), khẳng định sự cần thiết của bước ánh xạ nhãn thống nhất {0, 1, 255} (mục 3.5.2) và hàm mất mát kết hợp có mặt nạ Masked BCE + Soft Dice (Chương 2, mục 2.9.3).

-   **Vai trò phân tách của kênh NIR và giới hạn của ngưỡng phổ (Hình 3.1b):** Trên ba kênh khả kiến (Blue, Green, Red), phổ phản xạ của lớp nước và không nước chồng lấn mạnh (ở UrbanFlood nước lũ đục thậm chí sáng hơn nền đất), nhưng tách biệt rõ ở kênh cận hồng ngoại NIR (ΔNIR đạt 0,1743–0,4466). Dù vậy, phân bố chỉ số NDWI giữa hai lớp vẫn chồng lấn đáng kể do nước lũ đục, bóng đổ và mái công trình đô thị, chứng minh lý do cần mô hình học sâu bốn kênh \[B, G, R, NIR\] thay vì chỉ phân ngưỡng chỉ số phổ.

Các kết quả khảo sát dữ liệu thô trên trực tiếp định hướng các bước chuẩn hóa, chia tập, cắt tile ở các mục tiếp theo và thiết kế đầu vào bốn kênh cho mô hình phân đoạn ở Chương 4.

![Hình 3.1a. Phân bố số lượng ảnh thô theo sự kiện và đoạn sông trên ba nguồn PlanetScope.](../images/chuong-3/hinh-3-1a.png)

*Hình 3.1a. Phân bố số lượng ảnh thô theo sự kiện và đoạn sông trên ba nguồn PlanetScope.*

![Hình 3.1b. Chữ ký phổ bốn kênh (Blue, Green, Red, NIR) và phân bố chỉ số NDWI giữa lớp nước và không nước trên dữ liệu thô.](../images/chuong-3/hinh-3-1b.png)

*Hình 3.1b. Chữ ký phổ bốn kênh (Blue, Green, Red, NIR) và phân bố chỉ số NDWI giữa lớp nước và không nước trên dữ liệu thô.*

## 3.4. Đọc ảnh và chuẩn hóa nhãn

### 3.4.1. Đọc ảnh

Ảnh được đọc bằng thư viện **rasterio**. Từ mỗi ảnh chỉ lấy đúng **4 kênh B, G, R, NIR** và **giữ nguyên kiểu dữ liệu gốc** (uint16 với miền giá trị 8-bit cho FloodPlanet; float32 cho RiverScope và UrbanFlood). Việc quy đổi về cùng thang giá trị được hoãn đến lúc đọc tile khi huấn luyện (mục 3.10). Nhờ vậy tile lưu trên đĩa không mất thông tin, và nếu muốn đổi cách chuẩn hóa thì không cần cắt lại.

Song song với việc đọc ảnh, notebook xác định **pixel không hợp lệ**: pixel nằm trong vùng NoData của file, pixel có giá trị NaN, hoặc pixel có cả bốn kênh bằng 0 (thường là phần viền đen ngoài vùng chụp). Những pixel này sẽ nhận nhãn bỏ qua.

### 3.4.2. Quy ước nhãn chung

Ba bộ dữ liệu dùng ba quy ước nhãn khác nhau. Notebook 01 đưa tất cả về **một quy ước chung kiểu uint8**:

*Bảng 3.2a. Quy ước mã nhãn dùng trong huấn luyện.*

| **Mã** | **Ý nghĩa**                                                 | **Dùng khi huấn luyện**      |
|------------------------|------------------------|------------------------|
| 0      | Không phải nước                                             | Có                           |
| 1      | Nước                                                        | Có                           |
| 255    | Bỏ qua (ignore): mây, NoData, nhãn không xác định, phần đệm | Không tính vào loss và độ đo |

*Bảng 3.3. Ánh xạ nhãn gốc về quy ước chung.*

| **Nguồn**   | **Nhãn gốc**                             | **→ 0 (không nước)** | **→ 1 (nước)** | **→ 255 (bỏ qua)** |
|---------------|---------------|---------------|---------------|---------------|
| FloodPlanet | 0 / 1 / 2                                | 1                    | 2              | 0                  |
| RiverScope  | 0 / 1 / 2 / 3 / 255, NoData ≈ $-3{,}4\times 10^{38}$ | 0                    | 1, 2           | 3, 255, NoData     |
| UrbanFlood  | 0 / 1 / 255                              | 0                    | 1              | 255, NoData        |

Có hai nguyên tắc an toàn trong bước này. Thứ nhất, **mọi pixel ảnh không hợp lệ đều bị gán 255**, bất kể nhãn gốc là gì. Thứ hai, **dừng thực thi ngay khi gặp giá trị nhãn ngoài quy ước** thay vì tự suy diễn, nhằm tránh lỗi ngầm làm sai lệch dữ liệu huấn luyện.

![Hình 3.2. Quy trình đọc ảnh và chuẩn hóa nhãn.](../images/chuong-3/hinh-3-2.png)

*Hình 3.2. Quy trình đọc ảnh và chuẩn hóa nhãn.*

## 3.5. Chia tập train, validation và test

### 3.5.1. Vì sao phải chia theo sự kiện

Cách chia ngẫu nhiên theo từng ảnh tuy đơn giản nhưng gây ra vấn đề nghiêm trọng đối với dữ liệu vệ tinh. Các ảnh cùng một sự kiện lũ thường chụp những vùng kề nhau, cùng ngày, cùng điều kiện ánh sáng và cùng màu nước. Nếu ảnh của một sự kiện vừa có trong train vừa có trong test, mô hình có thể ghi nhớ đặc trưng cục bộ của sự kiện đó và đạt kết quả cao một cách giả tạo trên tập test. Đây là hiện tượng **rò rỉ dữ liệu (data leakage)**, khiến kết quả đánh giá lạc quan hơn nhiều so với khi mô hình gặp một trận lũ hoàn toàn mới.

Vì vậy đồ án chia tập **theo nhóm (group split)**: toàn bộ ảnh của cùng một sự kiện (hoặc cùng một đoạn sông) chỉ thuộc về **một** trong ba tập. Kết quả trên tập test do đó phản ánh khả năng **tổng quát hóa sang sự kiện chưa từng thấy**, đúng với tình huống sử dụng thực tế.

### 3.5.2. Chính sách chia của từng nguồn

*Bảng 3.4. Chính sách chia tập.*

| **Nguồn**   | **Đơn vị nhóm**          | **Cách chia**                                                                 |
|-------------|--------------------------|---------------------------------|
| FloodPlanet | Theo sự kiện             | Theo sự kiện, tỉ lệ 70 / 15 / 15; tối thiểu 2 sự kiện cho mỗi tập val và test |
| RiverScope  | Đoạn sông (235 reach_id) | Dùng **cách chia chính thức** của tác giả (đã tách theo vị trí)               |
| UrbanFlood  | SiteID (sự kiện)         | Theo sự kiện, tỉ lệ 70 / 15 / 15; tối thiểu 1 sự kiện cho mỗi tập val và test |

Thuật toán chia nhóm hoạt động như sau. Danh sách nhóm được sắp xếp, xáo trộn bằng bộ sinh số ngẫu nhiên với **seed cố định 42**, rồi cắt theo tỉ lệ: các nhóm cuối danh sách làm test, nhóm kế đó làm validation, phần còn lại làm train. Vì seed cố định, chạy lại bao nhiêu lần cũng cho đúng cùng một cách chia.

![Hình 3.3. Chia tập theo nhóm để tránh rò rỉ dữ liệu.](../images/chuong-3/hinh-3-3.png)

*Hình 3.3. Chia tập theo nhóm để tránh rò rỉ dữ liệu.*

Kết quả chia: FloodPlanet có **13 / 3 / 3** sự kiện cho train / val / test, UrbanFlood có **10 / 2 / 2** sự kiện. Với RiverScope, tập test gồm **48 đoạn sông**, tạo ra nhiều đơn vị đánh giá độc lập nhất trong ba nguồn.

## 3.6. Cắt ảnh thành tile 512×512

### 3.6.1. Vì sao cần cắt tile

Mô hình học sâu xử lý ảnh có kích thước cố định, và bộ nhớ GPU có hạn. Ảnh vệ tinh có thể lớn hàng nghìn pixel mỗi chiều. Vì vậy ảnh được cắt thành các ô vuông **512×512 pixel**, tương đương khoảng 1,5×1,5 km ngoài thực địa với ảnh 3 m.

Kích thước này đủ lớn để mô hình có ngữ cảnh và phù hợp với kích thước batch (8–16 tile).

### 3.6.2. Cắt có chồng lấn

Các tile được cắt **chồng lấn (overlapping)** bằng cửa sổ trượt (sliding window) với bước trượt (stride) nhỏ hơn kích thước tile:

*Bảng 3.5. Tham số cắt tile.*

| **Tham số**     | **Train**                      | **Validation / Test**          |
|------------------------|------------------------|------------------------|
| Kích thước tile | 512 × 512                      | 512 × 512                      |
| Stride          | 384                            | 256                            |
| Vùng chồng lấn  | 128 px                         | 256 px (một nửa tile)          |
| Xử lý mép ảnh   | Tile cuối đặt **sát mép** ảnh  | **Đệm (pad)** ảnh lên lưới đều |
| Lọc tile        | Bỏ tile có \< 10% pixel hợp lệ | Giữ toàn bộ để phủ kín ảnh     |

Lý do tham số khác nhau giữa các tập:

-   Với **train**, chồng lấn 128 px tạo thêm ngữ cảnh đa dạng: cùng một vùng xuất hiện ở các vị trí khác nhau trong tile, giống một dạng tăng cường dữ liệu. Tile cuối mỗi hàng và cột được dời sát vào mép ảnh, nhờ đó tránh phát sinh vùng đệm rỗng ở biên tile. Tile có dưới 10% pixel hợp lệ (gần như toàn mây hoặc NoData) bị loại vì gần như không mang thông tin học.

-   Với **validation và test**, lưới đều với chồng lấn một nửa tile đảm bảo **mọi pixel của ảnh đều được phủ**. Mỗi pixel nằm trong tối đa bốn tile, nên khi cần có thể ghép tile lại thành cả ảnh. Ảnh được đệm lên kích thước vừa với lưới. Phần đệm có giá trị ảnh bằng 0 và nhãn bằng 255, nên không ảnh hưởng tới độ đo.

Kích thước sau khi đệm theo một chiều được tính bằng:

Trong đó $H$ là kích thước ảnh gốc theo một chiều và $s$ là bước trượt.

$$
H_{\mathrm{pad}}=\begin{cases} 512, & H\leq 512 \\[4pt] 512+\left\lceil\dfrac{H-512}{s}\right\rceil\cdot s, & H>512 \end{cases}
$$

Ví dụ, ảnh FloodPlanet 1024×1024 cho **9 tile** ở cả train và val/test. Với train, vị trí tile theo mỗi chiều là 0, 384 và 512 (tile cuối sát mép). Với val/test, vị trí là 0, 256 và 512. Các ảnh RiverScope (từ 19×166 đến 500×500) đều nhỏ hơn 512×512 nên mỗi ảnh được đệm thành đúng 1 tile (riêng tập train loại bỏ 91 ảnh quá nhỏ có dưới 10% pixel hợp lệ, còn lại 696 tile).

![Hình 3.4. Quy trình cắt tile cho một scene.](../images/chuong-3/hinh-3-4.png)

*Hình 3.4. Quy trình cắt tile cho một scene.*

### 3.6.3. Dùng thư viện geoai-py

Việc cắt tile dùng hàm **export_geotiff_tiles** của thư viện **geoai-py**. Ưu điểm là mỗi tile được lưu dưới dạng **GeoTIFF giữ nguyên thông tin địa lý**: hệ tọa độ (CRS) và phép biến đổi tọa độ (affine transform). Nhờ đó, mỗi tile bảo toàn chính xác vị trí địa lý trên bề mặt Trái Đất, và có thể ghép lại hoặc chồng lớp với dữ liệu bản đồ khác.

## 3.7. Thống kê chuẩn hóa kênh phổ trên tập huấn luyện

**Thống kê mean và std chỉ trên tập train**

Trung bình (mean) và độ lệch chuẩn (std) của từng kênh dùng để chuẩn hóa z-score khi huấn luyện.

Ví dụ, thống kê của FloodPlanet (đã quy đổi về \[0,1\]) theo thứ tự B, G, R, NIR là:

*Bảng 3.5b. Trung bình và độ lệch chuẩn theo kênh của FloodPlanet.*

|      | **Blue** | **Green** | **Red** | **NIR** |
|------|----------|-----------|---------|---------|
| Mean | 0,1623   | 0,2124    | 0,1948  | 0,3390  |
| Std  | 0,1747   | 0,2103    | 0,2014  | 0,1954  |

Kênh NIR có giá trị trung bình cao nhất, phù hợp với việc ảnh chứa nhiều thực vật phản xạ mạnh ở dải cận hồng ngoại.

## 3.8. Thống kê dữ liệu sau tiền xử lý

*Bảng 3.6. Số lượng scene, nhóm và tile của từng nguồn.*

| **Nguồn**   | **Tập**            | **Scene** | **Nhóm** | **Tile**             | **Tile có nước (%)** | **Water frac TB** | **Valid frac TB** |
|-----------|--------|------|------|----------|----------|-----------|------------|
| FloodPlanet | train              | 269       | 13       | 2415                 | 96,1                 | 0,464             | 0,99              |
|             | val                | 50        | 3        | 450                  | 98,4                 | 0,579             | 1,00              |
|             | test               | 47        | 3        | 423                  | 85,8                 | 0,312             | 1,00              |
| RiverScope  | train              | 696       | 155      | 696                  | 95,8                 | 0,274             | 0,889             |
|             | val                | 123       | 23       | 123                  | 82,1                 | 0,333             | 0,699             |
|             | test               | 235       | 48       | 235                  | 92,3                 | 0,230             | 0,823             |
| UrbanFlood  | train              | 195       | 10       | 1755                 | 91,6                 | 0,373             | 1,00              |
|             | val                | 15        | 2        | 135                  | 95,6                 | 0,374             | 1,00              |
|             | test               | 21        | 2        | 189                  | 79,9                 | 0,214             | 1,00              |
| **Tổng**    | train / val / test |           |          | **4866 / 708 / 847** |                      |                   |                   |

![Hình 3.5. Số tile huấn luyện, xác thực và kiểm tra theo nguồn dữ liệu.](../images/chuong-3/hinh-3-5.png)

> *Hình 3.5. Số tile huấn luyện, xác thực và kiểm tra theo nguồn dữ liệu.*

## 3.9. Đọc tile khi training model

Phần đọc dữ liệu dùng chung cho ba notebook huấn luyện nằm trong lớp chính là **PreparedTiles** (kế thừa torch.utils.data.Dataset). Mỗi lần lấy một mẫu, lớp này thực hiện:

-   Đọc tile ảnh và tile nhãn bằng rasterio.

-   Quy đổi ảnh về thang chung.

$$
x_{\mathrm{unit}}=\begin{cases} \mathrm{clip}\left( \dfrac{x}{255};\,0;\,1 \right), & \text{FloodPlanet} \\[4pt] \mathrm{clip}(x;\,0;\,1{,}5), & \text{RiverScope, UrbanFlood} \end{cases}
$$

Ký hiệu $\mathrm{clip}(u;a;b)$ giới hạn giá trị đầu vào trong khoảng từ a đến b. FloodPlanet dùng thang 8 bit. RiverScope và UrbanFlood dùng thang hệ số phản xạ.

Giới hạn trên 1,5 thay vì 1 để giữ lại các pixel phản xạ rất mạnh (mái tôn, mây mỏng) mà không bị cắt cụt hoàn toàn.

1.  **Tạo mặt nạ:** mask = (nhãn == 1) là pixel nước; valid = (nhãn ≠ 255) là pixel được tính vào loss.

2.  **Tăng cường dữ liệu**, chỉ với tập train (mục 3.11).

3.  **Chuẩn hóa z-score** từng kênh $c$ bằng thống kê train của chính nguồn đó:

$$
x_c^{'}=\frac{x_{c}-{\mu}_{c}}{\max\,\left( {\sigma}_{c},\,10^{-6} \right)}
$$

Trong công thức, $x_{c}$ là giá trị của kênh c sau bước quy đổi về cùng thang. Hai thống kê ${\mu}_{c}$ và ${\sigma}_{c}$ lần lượt là trung bình và độ lệch chuẩn của kênh c trên tập huấn luyện. Mẫu số được chặn dưới ở $10^{-6}$ theo mã đọc tile.

4.  Trả về một dict gồm image (4×512×512), mask (1×512×512), valid (1×512×512), event (dạng nguồn:nhóm, dùng để tính độ đo theo sự kiện) và source.

![Hình 3.6. Quy trình đọc một tile trong lớp PreparedTiles.](../images/chuong-3/hinh-3-6.png)

*Hình 3.6. Quy trình đọc một tile trong lớp PreparedTiles.*

Mỗi nguồn được chuẩn hóa bằng **thống kê riêng của nguồn đó**, không dùng chung một bộ mean/std. Lý do là các nguồn có phân bố giá trị khác nhau (8-bit với reflectance float, các vùng địa lý khác nhau). Chuẩn hóa riêng giúp đưa chúng về phân bố gần nhau hơn trước khi vào mô hình, giảm một phần khác biệt miền dữ liệu.

## 3.10. Tăng cường dữ liệu

Tăng cường dữ liệu (data augmentation) tạo ra các biến thể ngẫu nhiên của tile huấn luyện mỗi lần nó được lấy ra. Nhờ đó, mô hình học được các đặc trưng bất biến tốt hơn và hạn chế hiện tượng quá khớp (ghi nhớ dữ liệu huấn luyện). Đồ án chọn các phép biến đổi **có ý nghĩa vật lý với ảnh vệ tinh**:

*Bảng 3.7. Các phép tăng cường dữ liệu.*

| **Phép biến đổi**                      | **Xác suất**    | **Tham số**                                                    | **Ý nghĩa**                                                            |
|------------------|------------------|------------------|------------------|
| Lật ngang (horizontal flip)            | 0,5             | —                                                              | Ảnh vệ tinh chụp thẳng đứng (nadir) có tính bất biến theo phương ngang |
| Lật dọc (vertical flip)                | 0,5             | —                                                              | Tương tự, bất biến theo phương dọc                                     |
| Xoay 90°                               | 1,0             | $k\in\{0,1,2,3\}$ lần                                                 | Dòng sông, con đường có thể chạy theo hướng bất kỳ                     |
| Hệ số sáng toàn ảnh                    | 0,7             | nhân với \[0,92; 1,08\] (NB04, NB05); \[0,80; 1,20\] (NB02 V2) | Mô phỏng khác biệt ánh sáng, góc Mặt Trời giữa các lần chụp            |
| Hệ số sáng từng kênh                   | (cùng lần trên) | nhân với \[0,98; 1,02\] (NB04, NB05); \[0,90; 1,10\] (NB02 V2) | Mô phỏng sai khác hiệu chuẩn nhỏ giữa các cảm biến                     |
| Độ lệch cộng thêm                      | (cùng lần trên) | cộng \[−0,01; 0,01\] (NB04, NB05); \[−0,02; 0,02\] (NB02 V2)   | Mô phỏng ảnh hưởng nhẹ của khí quyển                                   |
| Nhiễu độ phân giải (resolution jitter) | 0,22 (NB02 V2)  | hạ rồi phóng lại tỉ lệ \[0,35; 0,75\] (bilinear)               | Mô phỏng suy giảm độ sắc nét và sai khác độ phân giải giữa cảm biến    |

Lật và xoay được áp dụng **đồng thời cho ảnh, mask và valid** để giữ đúng tương ứng từng pixel. Biến đổi độ sáng và nhiễu độ phân giải chỉ áp dụng cho ảnh (giữ nguyên kích thước 512×512 và tương ứng pixel với nhãn), kết quả được giới hạn lại trong \[0; 1,5\]. Trong đó, Notebook 04 và 05 dùng biên độ độ sáng hẹp hơn, còn Notebook 02 V2 mở rộng dải độ sáng và bổ sung nhiễu độ phân giải (p = 0,22) nhằm tăng khả năng tổng quát hóa.

Đồ án **không dùng** các phép biến dạng hình học mạnh như co giãn, cắt xén ngẫu nhiên hay biến dạng đàn hồi. Lý do là kích thước vật thể trên ảnh vệ tinh gắn với độ phân giải mặt đất cố định (3 m/pixel), và việc co giãn sẽ tạo ra những tỉ lệ không tồn tại trong thực tế.

![Hình 3.7. Minh họa tăng cường ảnh từ một tile FloodPlanet không mây (khu vực Bangladesh).](../images/chuong-3/hinh-3-7.png)

*Hình 3.7. Minh họa tăng cường ảnh từ một tile FloodPlanet không mây (khu vực Bangladesh).*

## 3.11. Lấy mẫu cân bằng giữa các nguồn

Ở giai đoạn huấn luyện đa nguồn, ba tập train được gộp lại bằng **ConcatDataset**. Số tile không đều: FloodPlanet 2415, UrbanFlood 1755, RiverScope chỉ 696. Nếu lấy mẫu đều trên từng tile, RiverScope chỉ chiếm khoảng 14% mỗi epoch và mô hình sẽ học kém về sông nhỏ.

Đồ án dùng WeightedRandomSampler với trọng số của mỗi tile tỉ lệ nghịch với kích thước nguồn của nó:

$$
w_{i}=\frac{1}{\mid D_{s(i)}\mid}
$$

với

-   $s(i)$ là nguồn của tile $i$

-   $\mid D_{s}\mid$ là số tile train của nguồn $s$, do đó mỗi nguồn có xác suất chọn bằng nhau.

![Hình 3.8. Phân bố tile train theo nguồn. Sau khi dùng WeightedRandomSampler, mỗi nguồn chiếm khoảng 1/3 số mẫu của một epoch.](../images/chuong-3/hinh-3-8.png)

*Hình 3.8. Phân bố tile train theo nguồn. Sau khi dùng WeightedRandomSampler, mỗi nguồn chiếm khoảng 1/3 số mẫu của một epoch.*
