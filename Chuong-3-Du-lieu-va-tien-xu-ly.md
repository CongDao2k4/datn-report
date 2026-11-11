# CHƯƠNG 3: DỮ LIỆU VÀ TIỀN XỬ LÝ

Chương này trình bày nguồn dữ liệu và toàn bộ quy trình biến dữ liệu thô thành đầu vào cho mô hình. Phần đầu giới thiệu ảnh PlanetScope và ba bộ dữ liệu có nhãn: FloodPlanet, RiverScope và UrbanFlood. Phần chính mô tả từng bước của Notebook 01: tải dữ liệu, đọc ảnh, chuẩn hóa nhãn, chia tập theo sự kiện, cắt tile 512×512 bằng thư viện `geoai-py`, và ghi file điều khiển. Phần cuối trình bày cách dữ liệu được đọc vào khi huấn luyện, gồm chuẩn hóa giá trị, tăng cường dữ liệu và lấy mẫu cân bằng giữa các nguồn.

---

## 3.1. Tổng quan quy trình dữ liệu

Ba bộ dữ liệu được công bố bởi các nhóm nghiên cứu khác nhau. Mỗi bộ có định dạng ảnh, kiểu dữ liệu, quy ước nhãn và cách chia tập riêng. Nếu để mỗi notebook huấn luyện tự xử lý các khác biệt này, mã nguồn sẽ trùng lặp, khó kiểm soát và dễ sai lệch giữa các mô hình. Vì vậy đồ án tách hẳn phần dữ liệu ra một notebook riêng, **Notebook 01**, với nguyên tắc:

> **Notebook 01 chịu trách nhiệm toàn bộ việc xử lý dữ liệu.** Các notebook huấn luyện 02, 04, 05 chỉ đồng bộ thư mục `prepared/` đã chuẩn bị sẵn về ổ đĩa cục bộ và đọc tile. Ba mô hình nhờ đó dùng **chính xác cùng một dữ liệu**, là điều kiện để so sánh công bằng.

```mermaid
flowchart LR
    subgraph RAW["Dữ liệu thô"]
        R1["FloodPlanet<br/>(Zenodo)"]
        R2["RiverScope<br/>(Zenodo)"]
        R3["UrbanFlood<br/>(CyVerse)"]
    end
    subgraph NB01["Notebook 01 — tiền xử lý"]
        A["ensure_raw<br/>tải / đồng bộ"] --> B["Đọc 4 band B,G,R,NIR<br/>+ chuẩn hóa nhãn 0/1/255"]
        B --> C["Chia train/val/test<br/>theo sự kiện"]
        C --> D["Pad + cắt tile 512<br/>(geoai.export_geotiff_tiles)"]
        D --> E["Thống kê mean/std<br/>chỉ trên train"]
        E --> F["manifest.csv<br/>config.json"]
    end
    subgraph PREP["Google Drive: datasets/&lt;Nguồn&gt;/prepared/"]
        P1["train/ val/ test/<br/>images/ + labels/"]
    end
    subgraph TRAIN["Notebook 02 / 04 / 05"]
        T1["Đồng bộ Drive → SSD"] --> T2["PreparedTiles<br/>scale · z-score · augment"]
        T2 --> T3["DataLoader<br/>+ lấy mẫu cân bằng"]
    end
    R1 --> A
    R2 --> A
    R3 --> A
    F --> P1
    P1 --> T1
```

*Hình 3.1. Luồng dữ liệu từ nguồn thô đến mô hình.*

## 3.2. Ảnh vệ tinh PlanetScope

**PlanetScope** là chòm vệ tinh nhỏ (CubeSat) của công ty Planet Labs, gồm hàng trăm vệ tinh "Dove" chụp ảnh gần như toàn bộ bề mặt đất liền Trái Đất mỗi ngày. Các đặc điểm liên quan đến đồ án:

- **Độ phân giải không gian khoảng 3 m** (sản phẩm đã nắn chỉnh trực giao, orthorectified), đủ chi tiết để thấy kênh rạch nhỏ, đường sá và các dãy nhà.
- **Bốn kênh phổ** được dùng trong đồ án: **Blue, Green, Red, NIR**. Thế hệ vệ tinh SuperDove mới có 8 kênh, nhưng bốn kênh này có mặt ở mọi thế hệ. Giới hạn ở bốn kênh giúp mô hình dùng được với cả ảnh cũ lẫn ảnh mới.
- **Không có kênh SWIR.** Đây là điểm khác biệt quan trọng so với Sentinel-2 và Landsat, và là lý do các chỉ số như MNDWI không áp dụng được (xem Chương 1).

Trong toàn bộ đồ án, thứ tự kênh được cố định là **[Blue, Green, Red, NIR]** từ khâu đọc ảnh đến khâu suy luận trong ứng dụng.

### Vì sao chỉ dùng PlanetScope

Ở giai đoạn đầu, pipeline có xử lý thêm hai nguồn ảnh **Sentinel-2**: bộ **WorldFloodsv2** và phiên bản Sentinel-2 của RiverScope. Notebook 01 vẫn giữ mã để xử lý hai nguồn này. Tuy nhiên kết quả cuối cùng **chỉ dùng ba nguồn PlanetScope**, vì các lý do sau:

1. **Nhất quán với dữ liệu khi triển khai.** Ứng dụng web xử lý ảnh PlanetScope. Mô hình nên được huấn luyện trên đúng loại ảnh đó.
2. **Khác biệt độ phân giải.** Sentinel-2 có độ phân giải 10 m. Dù được nội suy về lưới 3 m, chi tiết quang học thực vẫn là 10 m. Trộn hai loại ảnh khiến mô hình phải học hai "miền" có mức chi tiết khác nhau.
3. **Khác biệt bức xạ.** Hai cảm biến có đáp ứng phổ và mức xử lý khác nhau. Trộn lẫn đòi hỏi các bước hiệu chỉnh phức tạp mà không chắc mang lại lợi ích.

## 3.3. Các bộ dữ liệu sử dụng

### 3.3.1. FloodPlanet

**FloodPlanet** là bộ dữ liệu ảnh PlanetScope chụp trong các **sự kiện lũ lụt thực tế** ở nhiều quốc gia, được công bố trên Zenodo (bản ghi 15238572). Thông số chính:

- **366 ảnh**, mỗi ảnh 1024×1024 pixel, thuộc **19 sự kiện lũ**. Các sự kiện được tổ chức theo thư mục, ví dụ Bangladesh, Colombia, Somalia, Uzbekistan.
- Ảnh lưu dạng **8-bit** (giá trị 0–255).
- Nhãn có ba mã: **0, 1, 2**. Mã 2 là nước, mã 1 là không nước. Mã 0 không mang thông tin nước hay không nước nên được bỏ qua khi huấn luyện.

Đây là nguồn quan trọng nhất của đồ án vì nó đại diện trực tiếp cho bài toán: nước lũ trên nhiều dạng địa hình, nhiều vùng khí hậu khác nhau.

### 3.3.2. RiverScope

**RiverScope** là bộ dữ liệu về **nước sông**, công bố trên Zenodo (bản ghi 15376394). Bộ dữ liệu cung cấp ảnh PlanetScope ghép cặp với nhãn chi tiết dọc theo các đoạn sông (river reach), kèm phiên bản Sentinel-2 đã chiếu về cùng lưới:

- **1145 ảnh PlanetScope**, mỗi ảnh khoảng 500×500 pixel, độ phân giải 3 m.
- Ảnh lưu dạng **số thực (float32)**, giá trị là hệ số phản xạ bề mặt (surface reflectance) trong khoảng [0, 1].
- Nhãn có các mã 0, 1, 2, 3, 255, cùng giá trị NoData rất âm (khoảng −3,4×10³⁸). Mã 0 là không nước; mã 1 và 2 được gộp thành nước; mã 3, 255 và NoData được bỏ qua.
- Tác giả cung cấp sẵn **cách chia chính thức** `train.csv`, `valid.csv`, `test.csv`, đã tách theo vị trí địa lý.

RiverScope bổ sung cho FloodPlanet các ví dụ về **sông nhỏ, kênh hẹp và đường bờ phức tạp**, những đối tượng chỉ rộng vài pixel và đòi hỏi mô hình có độ chính xác biên cao.

### 3.3.3. UrbanFlood (UrbanFloodObservation)

**UrbanFlood** (UrbanFloodObservation, UFO) là bộ dữ liệu về **ngập đô thị**, công bố trên kho dữ liệu CyVerse năm 2024:

- **231 cặp ảnh–nhãn PlanetScope** thuộc **14 sự kiện ngập đô thị**. Mỗi sự kiện được nhận diện bằng mã địa điểm (SiteID) gồm 3 chữ cái.
- Ảnh lưu dạng float (hệ số phản xạ, tự nhận dạng thang `unit`).
- Nhãn có ba mã: **0** (không nước), **1** (nước), **255** (bỏ qua).

Ngập đô thị là trường hợp khó nhất (Chương 1, mục 1.3.2): nước len giữa các công trình, xen lẫn bóng nhà và mặt đường. Đây cũng là trường hợp quan trọng nhất cho phân tích tác động đến hạ tầng.

*Bảng 3.1. Tóm tắt ba bộ dữ liệu PlanetScope.*

| Thuộc tính | FloodPlanet | RiverScope | UrbanFlood |
|---|---|---|---|
| Chủ đề | Lũ lụt (nhiều quốc gia) | Nước sông | Ngập đô thị |
| Số ảnh gốc | 366 | 1145 | 231 |
| Kích thước ảnh | 1024×1024 | ~500×500 | lớn hơn 512, cho 9 tile/ảnh |
| Kiểu dữ liệu ảnh | uint8 (8-bit) | float32 (reflectance) | float (reflectance) |
| Thang quy đổi (`scale`) | `8bit` | `unit` | `unit` |
| Đơn vị nhóm khi chia tập | Sự kiện (19) | Đoạn sông (`reach_id`) | Sự kiện (14, theo SiteID) |
| Nguồn công bố | Zenodo 15238572 | Zenodo 15376394 | CyVerse (2024) |

## 3.4. Lưu trữ và tải dữ liệu

Toàn bộ quá trình chạy trên **Google Colab**, một môi trường máy ảo tạm thời: khi phiên làm việc kết thúc, mọi dữ liệu trên ổ đĩa cục bộ bị xóa. Pipeline vì vậy dùng hai tầng lưu trữ:

- **Google Drive** (`MyDrive/GeoAI-Flood/datasets/<Nguồn>/`): nơi lưu lâu dài, gồm thư mục `raw/` (dữ liệu gốc) và `prepared/` (tile đã cắt).
- **Ổ SSD cục bộ của Colab** (`/content/cache/`): đọc ghi nhanh, dùng khi xử lý và khi huấn luyện.

Hành vi tải dữ liệu được điều khiển bằng vài công tắc ở đầu notebook:

*Bảng 3.2. Các công tắc điều khiển trong Notebook 01.*

| Công tắc | Ý nghĩa |
|---|---|
| `INTERNET = True` | Dữ liệu thô chưa có trên SSD thì tải từ Internet (Zenodo, CyVerse) về SSD, kiểm tra MD5, rồi sao lưu lên Drive những file còn thiếu. |
| `INTERNET = False` | Đồng bộ dữ liệu thô từ Drive về SSD bằng nhiều luồng song song (`WORKERS = 8`). Dùng khi muốn tiết kiệm băng thông Internet. |
| `BACKUP_TO_DRIVE = True` | Thư mục `prepared/` được ghi thẳng lên Drive theo từng ảnh (scene). Mất phiên làm việc giữa chừng cũng không mất tiến độ. |
| `REBUILD` | `False`: chỉ xử lý những scene chưa xong. `True`: xóa `prepared/` và làm lại từ đầu. `'train'`: chỉ làm lại tile của tập train. |

Một thiết kế quan trọng là **khả năng chạy tiếp (resumable)**. Mỗi scene sau khi xử lý xong ghi một file nhỏ `_parts/<scene>.csv` cùng file thống kê `_parts/<scene>.stats.json`. Khi chạy lại, notebook bỏ qua các scene đã có hai file này. Nếu Google Drive bị ngắt kết nối (lỗi `Errno 107`, khá thường gặp trên Colab), notebook tự kết nối lại và chạy lại phần bị lỗi.

## 3.5. Đọc ảnh và chuẩn hóa nhãn

### 3.5.1. Đọc ảnh

Ảnh được đọc bằng thư viện **rasterio**. Từ mỗi ảnh chỉ lấy đúng **4 kênh B, G, R, NIR** và **giữ nguyên kiểu dữ liệu gốc** (uint8 với FloodPlanet, float32 với RiverScope và UrbanFlood). Việc quy đổi về cùng thang giá trị được hoãn đến lúc đọc tile khi huấn luyện (mục 3.10). Nhờ vậy tile lưu trên đĩa không mất thông tin, và nếu muốn đổi cách chuẩn hóa thì không cần cắt lại.

Song song với việc đọc ảnh, notebook xác định **pixel không hợp lệ**: pixel nằm trong vùng NoData của file, pixel có giá trị NaN, hoặc pixel có cả bốn kênh bằng 0 (thường là phần viền đen ngoài vùng chụp). Những pixel này sẽ nhận nhãn bỏ qua.

### 3.5.2. Quy ước nhãn chung

Ba bộ dữ liệu dùng ba quy ước nhãn khác nhau. Notebook 01 đưa tất cả về **một quy ước chung kiểu uint8**:

| Mã | Ý nghĩa | Dùng khi huấn luyện |
|---|---|---|
| `0` | Không phải nước | Có |
| `1` | Nước | Có |
| `255` | Bỏ qua (ignore): mây, NoData, nhãn không xác định, phần đệm | Không tính vào loss và độ đo |

*Bảng 3.3. Ánh xạ nhãn gốc về quy ước chung.*

| Nguồn | Nhãn gốc | → 0 (không nước) | → 1 (nước) | → 255 (bỏ qua) |
|---|---|---|---|---|
| FloodPlanet | 0 / 1 / 2 | 1 | 2 | 0 |
| RiverScope | 0 / 1 / 2 / 3 / 255, NoData ≈ −3,4×10³⁸ | 0 | 1, 2 | 3, 255, NoData |
| UrbanFlood | 0 / 1 / 255 | 0 | 1 | 255, NoData |

Có hai nguyên tắc an toàn trong bước này. Thứ nhất, **mọi pixel ảnh không hợp lệ đều bị gán 255**, bất kể nhãn gốc là gì. Thứ hai, **gặp giá trị nhãn lạ thì dừng chương trình** thay vì tự đoán, để tránh lỗi âm thầm làm hỏng dữ liệu huấn luyện.

```mermaid
flowchart LR
    IMG["Ảnh gốc"] --> VB["Lấy 4 band<br/>B, G, R, NIR"]
    IMG --> INV["Pixel không hợp lệ?<br/>NoData · NaN · 4 band = 0"]
    LAB["Nhãn gốc<br/>(quy ước riêng)"] --> MAP["Bảng LABEL_MAP<br/>của từng nguồn"]
    MAP -->|"giá trị lạ"| STOP["Dừng, báo lỗi"]
    MAP --> Y["Nhãn 0 / 1 / 255"]
    INV -->|"có"| IGN["Gán 255"]
    IGN --> Y
    VB --> OUT["Cặp ảnh – nhãn<br/>đã chuẩn hóa"]
    Y --> OUT
```

*Hình 3.2. Quy trình đọc ảnh và chuẩn hóa nhãn.*

## 3.6. Chia tập train, validation và test

### 3.6.1. Vì sao phải chia theo sự kiện

Cách chia ngẫu nhiên từng ảnh tưởng đơn giản nhưng có một vấn đề nghiêm trọng với dữ liệu vệ tinh. Các ảnh cùng một sự kiện lũ thường chụp những vùng kề nhau, cùng ngày, cùng điều kiện ánh sáng và cùng màu nước. Nếu ảnh của một sự kiện vừa có trong train vừa có trong test, mô hình chỉ cần "nhớ" đặc điểm của sự kiện đó là đạt điểm cao trên test. Đây là hiện tượng **rò rỉ dữ liệu (data leakage)**, khiến kết quả đánh giá lạc quan hơn nhiều so với khi mô hình gặp một trận lũ hoàn toàn mới.

Vì vậy đồ án chia tập **theo nhóm (group split)**: toàn bộ ảnh của cùng một sự kiện (hoặc cùng một đoạn sông) chỉ thuộc về **một** trong ba tập. Kết quả trên tập test do đó phản ánh khả năng **tổng quát hóa sang sự kiện chưa từng thấy**, đúng với tình huống sử dụng thực tế.

### 3.6.2. Chính sách chia của từng nguồn

*Bảng 3.4. Chính sách chia tập.*

| Nguồn | Đơn vị nhóm | Cách chia |
|---|---|---|
| FloodPlanet | Thư mục sự kiện | Theo sự kiện, tỉ lệ 70 / 15 / 15; tối thiểu 2 sự kiện cho mỗi tập val và test |
| RiverScope | Đoạn sông (`reach_id`) | Dùng **cách chia chính thức** của tác giả (đã tách theo vị trí) |
| UrbanFlood | SiteID (sự kiện) | Theo sự kiện, tỉ lệ 70 / 15 / 15; tối thiểu 1 sự kiện cho mỗi tập val và test |

Thuật toán chia nhóm hoạt động như sau. Danh sách nhóm được sắp xếp, xáo trộn bằng bộ sinh số ngẫu nhiên với **seed cố định 42**, rồi cắt theo tỉ lệ: các nhóm cuối danh sách làm test, nhóm kế đó làm validation, phần còn lại làm train. Vì seed cố định, chạy lại bao nhiêu lần cũng cho đúng cùng một cách chia.

```mermaid
flowchart LR
    G["Danh sách nhóm<br/>(sự kiện / đoạn sông)"] --> S["Sắp xếp<br/>+ xáo trộn seed 42"]
    S --> TR["~70% nhóm → train"]
    S --> VA["~15% nhóm → val"]
    S --> TE["~15% nhóm → test"]
    TR --> R["Mọi ảnh của một nhóm<br/>chỉ thuộc đúng một tập"]
    VA --> R
    TE --> R
```

*Hình 3.3. Chia tập theo nhóm để tránh rò rỉ dữ liệu.*

Kết quả chia: FloodPlanet có **13 / 3 / 3** sự kiện cho train / val / test, UrbanFlood có **10 / 2 / 2** sự kiện. Với RiverScope, tập test gồm **48 đoạn sông**, tạo ra nhiều đơn vị đánh giá độc lập nhất trong ba nguồn.

## 3.7. Cắt ảnh thành tile 512×512

### 3.7.1. Vì sao cần cắt tile

Mô hình học sâu xử lý ảnh có kích thước cố định, và bộ nhớ GPU có hạn. Ảnh vệ tinh có thể lớn hàng nghìn pixel mỗi chiều. Vì vậy ảnh được cắt thành các ô vuông **512×512 pixel**, tương đương khoảng 1,5×1,5 km ngoài thực địa với ảnh 3 m. Kích thước này đủ lớn để mô hình có ngữ cảnh (thấy được cả khúc sông, cả khu dân cư), và đủ nhỏ để nạp batch 8 tile vào GPU.

### 3.7.2. Cắt có chồng lấn

Các tile được cắt **chồng lấn (overlapping)** bằng cửa sổ trượt (sliding window) với bước trượt (stride) nhỏ hơn kích thước tile:

*Bảng 3.5. Tham số cắt tile.*

| Tham số | Train | Validation / Test |
|---|---|---|
| Kích thước tile | 512 × 512 | 512 × 512 |
| Stride | 384 | 256 |
| Vùng chồng lấn | 128 px | 256 px (một nửa tile) |
| Xử lý mép ảnh | Tile cuối đặt **sát mép** ảnh | **Đệm (pad)** ảnh lên lưới đều |
| Lọc tile | Bỏ tile có < 10% pixel hợp lệ | Giữ toàn bộ để phủ kín ảnh |

Lý do tham số khác nhau giữa các tập:

- Với **train**, chồng lấn 128 px tạo thêm ngữ cảnh đa dạng: cùng một vùng xuất hiện ở các vị trí khác nhau trong tile, giống một dạng tăng cường dữ liệu. Tile cuối mỗi hàng và cột được dời sát vào mép ảnh, nên không có tile nào bị "nửa đen" do phần đệm. Tile có dưới 10% pixel hợp lệ (gần như toàn mây hoặc NoData) bị loại vì gần như không mang thông tin học.
- Với **validation và test**, lưới đều với chồng lấn một nửa tile đảm bảo **mọi pixel của ảnh đều được phủ**. Mỗi pixel nằm trong tối đa bốn tile, nên khi cần có thể ghép tile lại thành cả ảnh. Ảnh được đệm lên kích thước vừa với lưới. Phần đệm có giá trị ảnh bằng 0 và nhãn bằng 255, nên không ảnh hưởng tới độ đo.

Kích thước sau khi đệm theo một chiều được tính bằng:

$$
H_{pad} = \begin{cases} 512 & \text{nếu } H \le 512\\ 512 + \left\lceil \dfrac{H - 512}{\text{stride}} \right\rceil \cdot \text{stride} & \text{ngược lại} \end{cases}
$$

Ví dụ, ảnh FloodPlanet 1024×1024 cho **9 tile** ở cả train và val/test. Với train, vị trí tile theo mỗi chiều là 0, 384 và 512 (tile cuối sát mép). Với val/test, vị trí là 0, 256 và 512. Ảnh RiverScope 500×500 nhỏ hơn 512, nên được đệm thành đúng 1 tile.

```mermaid
flowchart TB
    S["Scene sau chuẩn hóa<br/>ảnh 4×H×W · nhãn H×W"] --> Q{"Tập nào?"}
    Q -->|"train"| T1["Lưới stride 384<br/>+ tile cuối sát mép"]
    Q -->|"val / test"| T2["Pad lên lưới stride 256<br/>(ảnh = 0, nhãn = 255)"]
    T1 --> X["geoai.export_geotiff_tiles<br/>cắt ảnh và nhãn riêng"]
    T2 --> X
    X --> V["Kiểm tra cặp tile<br/>cùng transform · khớp từng pixel"]
    V --> F{"train và<br/>valid_frac < 10%?"}
    F -->|"có"| DROP["Bỏ tile"]
    F -->|"không"| W["Ghi &lt;scene&gt;_r&lt;row&gt;_c&lt;col&gt;.tif<br/>vào prepared/&lt;split&gt;/images, labels"]
```

*Hình 3.4. Quy trình cắt tile cho một scene.*

### 3.7.3. Dùng thư viện geoai-py

Việc cắt tile dùng hàm `export_geotiff_tiles` của thư viện **geoai-py** (phiên bản 0.43.1). Ưu điểm là mỗi tile được lưu dưới dạng **GeoTIFF giữ nguyên thông tin địa lý**: hệ tọa độ (CRS) và phép biến đổi tọa độ (affine transform). Nhờ đó mỗi tile vẫn biết chính xác mình nằm ở đâu trên mặt đất, và có thể ghép lại hoặc chồng lớp với dữ liệu bản đồ khác.

Có hai quyết định kỹ thuật đáng chú ý trong bước này:

**Cắt nhãn ở chế độ raster thường.** Khi nhận nhãn qua tham số dành cho mặt nạ phân lớp, geoai sẽ đánh số lại các giá trị lớp thành 1…N. Tính năng này từng gây lệch mã lớp giữa các cặp ảnh và nhãn (issue #920 của geoai, đã sửa ở PR #921). Với nhãn có mã 255, việc đánh số lại có thể biến pixel *bỏ qua* thành pixel *nước*, một lỗi nghiêm trọng nhưng khó phát hiện. Vì vậy đồ án cắt ảnh và nhãn như **hai raster độc lập** với cùng lưới tile, nhờ đó các giá trị 0/1/255 được giữ nguyên. Sau khi cắt, notebook kiểm tra hai tile của mỗi cặp có **cùng transform** và **so khớp từng pixel** với scene gốc.

**Cắt theo từng scene thay vì cả loạt.** Hàm xử lý theo lô (`export_geotiff_tiles_batch`) tiện hơn, nhưng cắt từng scene cho phép biết chính xác tên và vị trí (hàng, cột) của mỗi tile. Thông tin này được ghi vào manifest để có thể ghép tile thành ảnh khi đánh giá. Tốc độ vẫn được đảm bảo nhờ xử lý song song nhiều scene (`TILE_WORKERS = 4` luồng).

Mỗi tile được đặt tên theo mẫu `<scene>_r<row>_c<col>.tif`, với `row` và `col` là tọa độ pixel góc trên bên trái của tile trong scene.

## 3.8. File điều khiển: manifest.csv và config.json

Sau khi xử lý hết các scene, notebook gộp thông tin thành hai file trong thư mục `prepared/` của mỗi nguồn:

```
datasets/<Nguồn>/prepared/
├── train/images/*.tif    train/labels/*.tif
├── val/images/*.tif      val/labels/*.tif
├── test/images/*.tif     test/labels/*.tif
├── manifest.csv          # mỗi dòng mô tả một tile
├── config.json           # thông tin chung của nguồn (= dấu hiệu READY)
└── _parts/               # file tiến độ theo từng scene
```

**`manifest.csv`** có mỗi dòng là một tile, với các cột:

| Cột | Ý nghĩa |
|---|---|
| `tile` | Tên tile |
| `split` | Tập: train / val / test |
| `group` | Nhóm (sự kiện hoặc đoạn sông), dùng để tính event-mean IoU |
| `scene` | Ảnh gốc chứa tile |
| `image`, `label` | Đường dẫn tương đối tới tile ảnh và tile nhãn |
| `row`, `col` | Vị trí tile trong scene |
| `valid_frac` | Tỉ lệ pixel hợp lệ (nhãn ≠ 255) |
| `water_frac` | Tỉ lệ pixel nước trên số pixel hợp lệ |

**`config.json`** lưu thông tin chung: thang quy đổi `scale` (`8bit` hoặc `unit`), trung bình và độ lệch chuẩn của từng kênh, chính sách chia tập, danh sách nhóm trong từng tập, và bảng mã nhãn. File này được ghi **sau cùng**, nên sự tồn tại của nó là dấu hiệu nguồn dữ liệu đã **sẵn sàng (READY)**. Notebook huấn luyện chỉ đọc nguồn có `config.json`.

### Thống kê mean và std chỉ trên tập train

Trung bình (mean) và độ lệch chuẩn (std) của từng kênh dùng để chuẩn hóa z-score khi huấn luyện. Chúng được tính **chỉ trên các tile của tập train**, chỉ trên pixel hợp lệ, và lấy mẫu 1 trên 4 pixel theo mỗi chiều để tiết kiệm thời gian. Không dùng thống kê của val hay test, vì như vậy là để thông tin của tập đánh giá "lọt" vào quá trình huấn luyện. Thống kê được tính ngay trong RAM khi xử lý từng scene, rồi cộng dồn từ các file `_parts/<scene>.stats.json`, nên không phải đọc lại tile.

Ví dụ, thống kê của FloodPlanet (đã quy đổi về [0,1]) theo thứ tự B, G, R, NIR là:

| | Blue | Green | Red | NIR |
|---|---|---|---|---|
| Mean | 0,1623 | 0,2124 | 0,1948 | 0,3390 |
| Std | 0,1747 | 0,2103 | 0,2014 | 0,1954 |

Kênh NIR có giá trị trung bình cao nhất, phù hợp với việc ảnh chứa nhiều thực vật phản xạ mạnh ở dải cận hồng ngoại.

## 3.9. Thống kê dữ liệu sau tiền xử lý

*Bảng 3.6. Số lượng scene, nhóm và tile của từng nguồn.*

| Nguồn | Tập | Scene | Nhóm | Tile | Tile có nước (%) | Water frac TB | Valid frac TB |
|---|---|---|---|---|---|---|---|
| FloodPlanet | train | 269 | 13 | 2415 | 96,1 | 0,464 | 0,99 |
| | val | 50 | 3 | 450 | 98,4 | 0,579 | 1,00 |
| | test | 47 | 3 | 423 | 85,8 | 0,312 | 1,00 |
| RiverScope | train | 696 | 155 | 696 | 95,8 | 0,274 | 0,889 |
| | val | 123 | 23 | 123 | 82,1 | 0,333 | 0,699 |
| | test | 235 | 48 | 235 | 92,3 | 0,230 | 0,823 |
| UrbanFlood | train | 195 | 10 | 1755 | 91,6 | 0,373 | 1,00 |
| | val | 15 | 2 | 135 | 95,6 | 0,374 | 1,00 |
| | test | 21 | 2 | 189 | 79,9 | 0,214 | 1,00 |
| **Tổng** | train / val / test | | | **4866 / 708 / 847** | | | |

*"Tile có nước" là tỉ lệ tile có hơn 1% pixel nước. "Water frac" là tỉ lệ pixel nước trung bình. "Valid frac" là tỉ lệ pixel hợp lệ trung bình.*

Một số nhận xét từ bảng:

- **FloodPlanet chiếm gần một nửa số tile train** (2415 trên 4866). Nếu lấy mẫu ngẫu nhiên đơn thuần, mô hình sẽ thiên về đặc điểm của FloodPlanet. Đây là lý do cần lấy mẫu cân bằng giữa các nguồn (mục 3.12).
- **RiverScope có ít tile nhất**: mỗi ảnh chỉ cho 1 tile, và 91 ảnh train bị loại vì có dưới 10% pixel hợp lệ, nên còn 1054 trên 1145 ảnh. Tỉ lệ pixel hợp lệ của RiverScope cũng thấp nhất (0,70–0,89) do nhiều vùng ngoài hành lang sông không được gán nhãn.
- **Tập test có tỉ lệ nước thấp hơn tập train** ở cả ba nguồn. Ví dụ, water frac của FloodPlanet giảm từ 0,464 ở train xuống 0,312 ở test, của UrbanFlood từ 0,373 xuống 0,214. Tập test vì vậy khó hơn một chút: mô hình phải tránh báo nhầm trên các vùng không nước rộng hơn.
- **Số nhóm trong tập test của FloodPlanet (3) và UrbanFlood (2) khá ít.** Event-mean IoU của hai nguồn này sẽ dao động mạnh theo từng sự kiện, nên khi đánh giá cần xem cả global IoU và kết quả từng sự kiện.

> **[Hình 3.5 — chèn ảnh]** Biểu đồ cột số tile train / val / test theo nguồn. Có thể vẽ từ bảng trên, hoặc từ `manifest.csv` bằng matplotlib.

## 3.10. Đọc tile khi huấn luyện

Phần đọc dữ liệu dùng chung cho ba notebook huấn luyện nằm trong module `geoai_flood_data.py`, với lớp chính là **`PreparedTiles`** (kế thừa `torch.utils.data.Dataset`). Mỗi lần lấy một mẫu, lớp này thực hiện:

1. **Đọc tile ảnh và tile nhãn** bằng rasterio.
2. **Quy đổi ảnh về thang chung** theo `scale` trong `config.json`:

$$
x_{unit} = \begin{cases} \text{clip}\!\left(x / 255,\ 0,\ 1\right) & \text{scale} = \texttt{8bit} \text{ (FloodPlanet)}\\ \text{clip}\!\left(x,\ 0,\ 1{,}5\right) & \text{scale} = \texttt{unit} \text{ (RiverScope, UrbanFlood)} \end{cases}
$$

   Giới hạn trên 1,5 thay vì 1 để giữ lại các pixel phản xạ rất mạnh (mái tôn, mây mỏng) mà không bị cắt cụt hoàn toàn.

3. **Tạo mặt nạ:** `mask = (nhãn == 1)` là pixel nước; `valid = (nhãn ≠ 255)` là pixel được tính vào loss.
4. **Tăng cường dữ liệu**, chỉ với tập train (mục 3.11).
5. **Chuẩn hóa z-score** từng kênh $c$ bằng thống kê train của chính nguồn đó:

$$
x'_c = \frac{x_c - \mu_c}{\sigma_c}
$$

6. Trả về một dict gồm `image` (4×512×512), `mask` (1×512×512), `valid` (1×512×512), `event` (dạng `nguồn:nhóm`, dùng để tính độ đo theo sự kiện) và `source`.

```mermaid
flowchart LR
    A["Tile ảnh .tif<br/>(dtype gốc)"] --> B["to_unit<br/>theo scale"]
    L["Tile nhãn .tif<br/>0/1/255"] --> M["mask = nhãn == 1<br/>valid = nhãn ≠ 255"]
    B --> AUG{"train?"}
    M --> AUG
    AUG -->|"có"| G["Augment<br/>lật · xoay · độ sáng"]
    AUG -->|"không"| Z
    G --> Z["Z-score<br/>(mean, std của train)"]
    Z --> O["image · mask · valid<br/>event · source"]
```

*Hình 3.6. Quy trình đọc một tile trong lớp `PreparedTiles`.*

Mỗi nguồn được chuẩn hóa bằng **thống kê riêng của nguồn đó**, không dùng chung một bộ mean/std. Lý do là các nguồn có phân bố giá trị khác nhau (8-bit với reflectance float, các vùng địa lý khác nhau). Chuẩn hóa riêng giúp đưa chúng về phân bố gần nhau hơn trước khi vào mô hình, giảm một phần khác biệt miền dữ liệu.

## 3.11. Tăng cường dữ liệu

Tăng cường dữ liệu (data augmentation) tạo ra các biến thể ngẫu nhiên của tile huấn luyện mỗi lần nó được lấy ra. Mô hình nhờ đó học các đặc trưng bền vững hơn thay vì học thuộc. Đồ án chọn các phép biến đổi **có ý nghĩa vật lý với ảnh vệ tinh**:

*Bảng 3.7. Các phép tăng cường dữ liệu.*

| Phép biến đổi | Xác suất | Tham số | Ý nghĩa |
|---|---|---|---|
| Lật ngang (horizontal flip) | 0,5 | — | Ảnh vệ tinh nhìn từ trên xuống không có chiều "trái–phải" cố định |
| Lật dọc (vertical flip) | 0,5 | — | Tương tự, không có chiều "trên–dưới" cố định |
| Xoay 90° | 1,0 | k ∈ {0, 1, 2, 3} lần | Dòng sông, con đường có thể chạy theo hướng bất kỳ |
| Hệ số sáng toàn ảnh | 0,7 | nhân với [0,92; 1,08] | Mô phỏng khác biệt ánh sáng, góc Mặt Trời giữa các lần chụp |
| Hệ số sáng từng kênh | (cùng lần trên) | nhân với [0,98; 1,02] mỗi kênh | Mô phỏng sai khác hiệu chuẩn nhỏ giữa các cảm biến |
| Độ lệch cộng thêm | (cùng lần trên) | cộng [−0,01; 0,01] | Mô phỏng ảnh hưởng nhẹ của khí quyển |

Lật và xoay được áp dụng **đồng thời cho ảnh, mask và valid** để giữ đúng tương ứng từng pixel. Biến đổi độ sáng chỉ áp dụng cho ảnh, và kết quả được giới hạn lại trong [0; 1,5]. Biên độ thay đổi độ sáng được giữ nhỏ có chủ ý: nếu thay đổi quá mạnh, giá trị phản xạ của nước và đất có thể bị đảo, khiến mô hình học sai đặc trưng phổ.

Đồ án **không dùng** các phép biến dạng hình học mạnh như co giãn, cắt xén ngẫu nhiên hay biến dạng đàn hồi. Lý do là kích thước vật thể trên ảnh vệ tinh gắn với độ phân giải mặt đất cố định (3 m/pixel), và việc co giãn sẽ tạo ra những tỉ lệ không tồn tại trong thực tế.

> **[Hình 3.7 — chèn ảnh]** Một tile và 4–6 biến thể sau tăng cường (có thể vẽ bằng cách gọi `_augment` nhiều lần trên cùng một tile).

## 3.12. Lấy mẫu cân bằng giữa các nguồn

Ở giai đoạn huấn luyện đa nguồn, ba tập train được gộp lại bằng `ConcatDataset`. Như mục 3.9 đã chỉ ra, số tile không đều: FloodPlanet 2415, UrbanFlood 1755, RiverScope chỉ 696. Nếu lấy mẫu đều trên từng tile, RiverScope chỉ chiếm khoảng 14% mỗi epoch và mô hình sẽ học kém về sông nhỏ.

Đồ án dùng **`WeightedRandomSampler`** với trọng số của mỗi tile tỉ lệ nghịch với kích thước nguồn của nó:

$$
w_i = \frac{1}{|D_{s(i)}|}
$$

với $s(i)$ là nguồn của tile $i$ và $|D_s|$ là số tile train của nguồn $s$. Khi đó **mỗi nguồn có xác suất được chọn bằng nhau (khoảng 1/3)**. Số mẫu mỗi epoch được đặt bằng tổng số tile train (4866), tức khoảng 1622 mẫu cho mỗi nguồn. Việc lấy mẫu **có hoàn lại (with replacement)**, nên tile RiverScope được lặp lại nhiều lần hơn trong một epoch, còn tile FloodPlanet không phải lần nào cũng được dùng hết. Bộ sinh số ngẫu nhiên dùng seed 42 để kết quả lặp lại được.

```mermaid
pie showData
    title Tỉ lệ tile train theo nguồn (trước khi cân bằng)
    "FloodPlanet" : 2415
    "UrbanFlood" : 1755
    "RiverScope" : 696
```

*Hình 3.8. Phân bố tile train theo nguồn. Sau khi dùng WeightedRandomSampler, mỗi nguồn chiếm khoảng 1/3 số mẫu của một epoch.*

Tập validation và test **không dùng lấy mẫu**: mọi tile được đánh giá đúng một lần, theo thứ tự cố định.

## 3.13. Kiểm tra chất lượng dữ liệu

Trước khi đưa sang huấn luyện, notebook thực hiện các bước kiểm tra sau:

- **Kiểm tra số lượng dữ liệu thô** theo bản phát hành: FloodPlanet có ít nhất 366 cặp; RiverScope có ít nhất 1145 ảnh PlanetScope cùng 3 file CSV chia tập; UrbanFlood có ít nhất 231 cặp. Thiếu thì dừng với thông báo rõ ràng.
- **Kiểm tra từng cặp tile:** cùng transform địa lý, nhãn khớp từng pixel với scene gốc.
- **Kiểm tra READY** ở cả SSD và Drive: có `config.json`, số tile trong `manifest.csv` khớp với số file trên đĩa.
- **Đọc thử một tile mỗi nguồn:** ảnh có kích thước (4, 512, 512), kiểu float32 sau khi quy đổi; nhãn chỉ chứa các giá trị trong {0, 1, 255}.
- **Kiểm tra trực quan** bằng các hàm vẽ tự viết (thư viện geoai có hàm hiển thị riêng nhưng cần nền bản đồ OSM trực tuyến, không dùng được trong môi trường Colab của đồ án):
  - `show_tiles`: mỗi hàng một tile gồm ảnh màu thật RGB, kênh NIR, mặt nạ nước phủ lên ảnh (xanh = nước, xám = bỏ qua) và ảnh NDWI;
  - `show_scene`: ghép tile về lại scene và vẽ lưới tile chồng lấn;
  - `browse`: giao diện tương tác chọn nguồn, tập, lọc tile có nước, kéo thanh trượt để duyệt từng tile.

> **[Hình 3.9 — chèn ảnh]** Kết quả `show_tiles` cho mỗi nguồn (FloodPlanet, RiverScope, UrbanFlood), 2–3 tile có nước: RGB · NIR · mask phủ · NDWI.
>
> **[Hình 3.10 — chèn ảnh]** Kết quả `show_scene` trên một scene FloodPlanet: lưới 3×3 tile chồng lấn.

Quan sát ảnh NDWI trong Hình 3.9 cũng cho thấy rõ hạn chế của phương pháp chỉ số phổ. Vùng nước trong có NDWI cao và tách biệt rõ, nhưng nước đục và vùng ngập đô thị có NDWI gần với các bề mặt xung quanh. Đây là chỗ mô hình học sâu được kỳ vọng làm tốt hơn.

## 3.14. Kết luận chương 3

Chương 3 đã trình bày ba bộ dữ liệu PlanetScope (FloodPlanet, RiverScope, UrbanFlood) và quy trình tiền xử lý của Notebook 01. Quy trình đưa ba quy ước nhãn khác nhau về một chuẩn chung 0/1/255, chia tập **theo sự kiện** để tránh rò rỉ dữ liệu, và cắt ảnh thành **tile 512×512 có chồng lấn** bằng thư viện geoai-py, giữ nguyên thông tin địa lý. Kết quả là **4866 tile train, 708 tile validation và 847 tile test**, kèm `manifest.csv` và `config.json` cho mỗi nguồn. Khi huấn luyện, tile được quy đổi về thang chung, chuẩn hóa z-score bằng thống kê train của từng nguồn, tăng cường bằng các phép biến đổi phù hợp với ảnh vệ tinh, và lấy mẫu cân bằng để mỗi nguồn đóng góp như nhau.

Thiết kế tách riêng phần dữ liệu đảm bảo ba mô hình ở chương sau được huấn luyện và đánh giá trên **cùng một dữ liệu**. Chương 4 trình bày quá trình huấn luyện và kết quả thực nghiệm.

---

### Tài liệu tham khảo của chương

1. FloodPlanet dataset — Zenodo, record 15238572. https://zenodo.org/records/15238572
2. RiverScope dataset — Zenodo, record 15376394. https://zenodo.org/records/15376394
3. UrbanFloodObservation dataset — CyVerse Data Commons (2024). https://data.cyverse.org/dav-anon/iplant/commons/cyverse_curated/Rohit_UrbanFloodObservation_2024/
4. Planet Labs. PlanetScope Product Specifications. https://www.planet.com
5. Wu, Q. geoai: A Python package for AI-powered geospatial analysis. https://github.com/opengeos/geoai — issue #920, PR #921.
6. Gillies, S., et al. Rasterio: geospatial raster I/O for Python. https://github.com/rasterio/rasterio
7. Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. *NeurIPS 2019*.

> *Ghi chú khi hoàn thiện:* bổ sung trích dẫn bài báo gốc của ba bộ dữ liệu (thường được ghi trên trang Zenodo / CyVerse của từng bộ), và kiểm tra lại ý nghĩa chính xác của các mã nhãn gốc (ví dụ mã 0 của FloodPlanet, mã 1/2/3 của RiverScope) theo tài liệu đi kèm bộ dữ liệu.
