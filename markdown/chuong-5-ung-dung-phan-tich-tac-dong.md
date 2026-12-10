# CHƯƠNG 5: XÂY DỰNG ỨNG DỤNG PHÂN TÍCH TÁC ĐỘNG NGẬP LỤT

Chương này trình bày hệ thống đưa mô hình phân đoạn nước ở Chương 4 vào dùng thực tế. Hệ thống gồm hai khối phần mềm: **flood-map-tile** lo dữ liệu ảnh và tìm đường, **geoai-flood-app** lo phân tích và giao diện. Hai khối dùng chung một số hệ thống ngoài: máy GPU, Cloudflare R2, MySQL và ổ lưu trữ khối.

Nội dung gồm: yêu cầu, kiến trúc, bốn luồng tính năng chính, thiết kế dữ liệu, API, bảo mật và thử nghiệm.

## 5.1. Yêu cầu của hệ thống

### 5.1.1. Bài toán

Khi một vùng bị lũ, người làm công tác ứng phó cần biết:

1. Nước đang ngập ở đâu, lan hay rút qua từng ngày.
2. Nhà, đường, điểm quan trọng nào bị ngập, thuộc phường/xã nào.
3. Khu nào nặng nhất để ưu tiên cứu hộ, và đi tới đó bằng đường nào.

### 5.1.2. Yêu cầu chức năng

*Bảng 5.1. Yêu cầu chức năng.*

| **Mã** | **Yêu cầu** |
|---|---|
| FR1 | Tạo, sửa vùng quan tâm (AOI) với khoảng ngày; hệ thống tự tải và cập nhật ảnh cho vùng đó |
| FR2 | Tiền xử lý ảnh: ghép theo ngày, lọc mây, cắt tile 512 × 512 trên lưới cố định |
| FR3 | Phân tích một vùng tại một ngày hoặc một chuỗi nhiều ngày |
| FR4 | Tải ảnh GeoTIFF của người dùng lên để phân tích |
| FR5 | Chạy mô hình phân đoạn nước trên máy GPU từ xa, xem trước kết quả khi đang chạy |
| FR6 | Hậu xử lý: vùng ngập, nước lan/rút, nhà/đường/điểm quan trọng bị ngập, thống kê theo phường/xã |
| FR7 | Bản đồ ô lưới H3 tô màu theo mức ngập và số nhà ngập |
| FR8 | Giao nhiệm vụ cho đội cứu hộ, gửi cảnh báo, tìm đường né ngập (xe, xuồng, đi bộ) |
| FR9 | Tải file kết quả (GeoTIFF, GeoPackage, PNG) |
| FR10 | Quản trị: tài khoản, máy GPU, hàng đợi, dữ liệu |

### 5.1.3. Yêu cầu phi chức năng

*Bảng 5.2. Yêu cầu phi chức năng.*

| **Nhóm** | **Yêu cầu** |
|---|---|
| Chi phí | Chạy trên VM Oracle Cloud miễn phí (1 vCPU) và GPU Colab/Kaggle |
| Hiệu năng | Giao diện không chờ việc nặng; phân tích chạy nền, trạng thái đẩy về theo thời gian thực |
| Sẵn sàng | Không phụ thuộc một máy GPU; máy tắt thì việc chờ hoặc chuyển máy khác |
| Bảo mật | Máy GPU không mở cổng ra Internet; bí mật nằm trong `config.yml`, không lên git |
| Bền vững | Hàng đợi nằm trong MySQL; một tiến trình lỗi không làm mất việc |

## 5.2. Kiến trúc hệ thống

### 5.2.1. Tổng quan


```mermaid
flowchart LR
    U["Người dùng"] --> FE["Frontend"]
    FE --> APP["geoai-flood-app<br/>phân tích, hậu xử lý"]
    APP <--> FMT["flood-map-tile<br/>ảnh, tìm đường"]
    APP --> GPU["GPU Server<br/>phân đoạn nước"]
    APP & FMT --- ST[("R2 · Block Storage<br/>MySQL")]
```

*Hình 5.1. Kiến trúc tổng thể của hệ thống.*

Hai VM dùng chung một ổ Block Storage: VM xử lý ảnh ghi tile, VM web đọc thẳng, không phải chép qua mạng. Việc nặng nhất (chạy mô hình) đẩy ra máy GPU bên ngoài.

### 5.2.2. Khối flood-map-tile: dữ liệu ảnh và tìm đường

Khối này chạy trên một VM Oracle Cloud riêng, mỗi service một tiến trình.

*Bảng 5.3. Các service của flood-map-tile.*

| **Service** | **Công nghệ** | **Việc chính** |
|---|---|---|
| Ingestion Service | Python, FastAPI | Tải ảnh PlanetScope và bản đồ OSM theo từng AOI. Quét định kỳ để giám sát lâu dài một vùng lũ: có ảnh mới là tự tải bù |
| Processing Service | Python, rasterio, GDAL | Ghép ảnh theo ngày (mỗi điểm lấy ảnh ít mây nhất), cắt tile 512 × 512 bản 4 kênh và bản RGB, đẩy lên R2. Xử lý cả batch GeoTIFF người dùng tải lên |
| OSM Service | osmium, jq | Cắt nhà, đường theo AOI; xuất nhãn hành chính; dựng PMTiles nhà/đường cho bản đồ |
| Routing Service | Go, GraphHopper | Tìm đường né vùng ngập cho xe, xe máy, đi bộ, xe + xuồng; quản lý mask ngập và điểm chặn đường |
| Tile API | Go | Cổng vào của khối: nhận AOI, nhận chunk upload, đồng bộ R2, chuyển lệnh quản trị |
| Auth Service | Go | Đăng nhập, JWT cho trang quản trị dữ liệu |

Một số điểm thiết kế:

- **Mỗi khu vực một lưới cố định** theo UTM. Ô `r00512_c01024` của mọi ngày nằm đúng một chỗ, nên so trước/sau lũ chỉ cần mở hai tile cùng tên.
- **Ảnh thô không bao giờ bị ghi đè.** Đường dẫn file có mã băm SHA-256, ảnh tải lại tạo file mới.
- **Ingestion Service chạy tuần tự** theo hàng đợi FIFO, hai vùng chồng nhau không tải trùng ảnh. Ổ còn dưới 10 GiB thì dừng tải.
- **Graph đường dựng một lần mỗi năm** cho cả Việt Nam. Mỗi lần phân tích chỉ nạp thêm một mask ngập.

### 5.2.3. Khối geoai-flood-app: phân tích và giao diện

Khối này chạy 4 container Docker trên VM web, cộng Nginx nhận HTTPS từ Cloudflare.

*Bảng 5.4. Các thành phần của geoai-flood-app.*

| **Thành phần** | **Công nghệ** | **Việc chính** |
|---|---|---|
| Frontend | Angular 18, MapLibre | Bản đồ lũ, vùng AOI, phân tích, dự báo, bản đồ H3, đội cứu hộ, cảnh báo, quản trị |
| API Gateway | Go | Cổng vào duy nhất từ trình duyệt. Đăng nhập, phân quyền, tạo job, phục vụ tile, gửi AOI sang flood-map-tile, gọi Routing Service |
| Render Service | C++20, GDAL, Arrow | Dựng tile ảnh màu từ tile đã cắt; trả lớp nhà/đường của vùng |
| Worker | Go, C++ | Nhận job, chia việc GPU, vẽ xem trước, hậu xử lý mask thành kết quả, tính ô H3 |
| Dispatcher | Go, C++ | Lập lịch gửi lô tile cho các máy GPU, nhận xác suất nước về, cache kết quả |

Tách như vậy để Render Service không bị Worker làm chậm, và container nào vượt RAM thì chỉ nó khởi động lại. Worker và Dispatcher giao việc qua bảng `jobs` và `gpu_tasks` trong MySQL, nên tắt bật lúc nào cũng không mất việc.

### 5.2.4. Các hệ thống ngoài

*Bảng 5.5. Hệ thống ngoài.*

| **Hệ thống** | **Vai trò** |
|---|---|
| GPU Server (Colab, Kaggle, VM thuê) | FastAPI, PyTorch: nạp các mô hình phân đoạn nước (Clay v1.5 + UNet, ResNet34-UNet, SegFormer-B2, Swin-L), nhận lô tile, trả xác suất nước |
| Cloudflare R2 + CDN Worker | Lưu tile 4 kênh cho GPU tự tải, tile RGB, ảnh nền và PMTiles cho bản đồ |
| Cloudflare (DNS, Tunnel) | HTTPS, che IP VM; Tunnel cho máy GPU có địa chỉ HTTPS mà không cần IP công khai |
| Block Storage (OCFS2) | Ổ dùng chung hai VM: ảnh thô, tile, graph routing, file kết quả |
| MySQL HeatWave | Tài khoản, danh sách ảnh, hàng đợi job/task, kết quả tóm tắt, ô H3, nhiệm vụ cứu hộ |
| MongoDB Atlas | Metadata ảnh thô của Ingestion Service |
| Planet, Geofabrik | Nguồn ảnh PlanetScope và bản đồ OSM |
| Vercel | Lưu bản build frontend |

### 5.2.5. Sơ đồ triển khai


```mermaid
flowchart TB
    subgraph CF["Cloudflare"]
        DNS["DNS + HTTPS"]
        TUN["Tunnel"]
        R2[("R2 + Worker")]
    end
    subgraph OCI["Oracle Cloud"]
        subgraph VM1["VM web · 1 vCPU, 6 GB"]
            NG["Nginx :443"] --> C4["API Gateway · Render Service<br/>Worker · Dispatcher (Docker)"]
        end
        subgraph VM2["VM xử lý ảnh · 1 vCPU"]
            S6["Ingestion · Processing · OSM<br/>Routing · Tile API · Auth"]
        end
        BS[("Block Storage OCFS2")]
        DB[("MySQL HeatWave<br/>mạng riêng")]
        VM1 --- BS
        VM2 --- BS
        VM1 --- DB
        VM2 --- DB
    end
    GPU["GPU Server<br/>+ cloudflared"]
    DNS --> NG
    DNS --> VM2
    C4 --> TUN --> GPU
    GPU --> R2
```

*Hình 5.2. Sơ đồ triển khai.*

## 5.3. Các luồng tính năng chính

### 5.3.1. Tạo, sửa vùng AOI và giám sát lâu dài

Người dùng vẽ vùng trên trang **Vùng AOI**, chọn khoảng ngày, bỏ các scene xấu. File AOI lưu ở geoai-flood-app, bấm đồng bộ thì gửi sang flood-map-tile. Từ đó vùng được theo dõi định kỳ: ảnh mới chụp trong khoảng ngày sẽ tự được tải, ghép và cắt tile.


```mermaid
sequenceDiagram
    participant U as Người dùng
    participant A as API Gateway
    participant T as Tile API
    participant I as Ingestion Service
    participant P as Processing Service
    participant S as Block Storage / R2
    participant K as Worker
    U->>A: Vẽ vùng, chọn ngày (POST/PUT /api/aois)
    U->>A: Đồng bộ (POST /api/aois/{id}/sync)
    A->>T: Gửi file AOI (X-AOI-Token)
    T->>I: Tạo/cập nhật vùng, xếp hàng tải
    loop Mỗi 10 phút
        I->>I: Tìm ảnh mới trong vùng, trong khoảng ngày
        I->>S: Tải ảnh thô, kiểm SHA-256
    end
    loop Mỗi 30 phút
        P->>S: Ghép ảnh theo ngày, cắt tile 4 kênh + RGB
        P->>S: Đẩy tile lên R2
    end
    K->>S: Quét ổ chung (30 phút/lần)
    K->>K: Cập nhật bảng scenes
    Note over U: Ảnh mới hiện ở Bản đồ và trang Phân tích
```

*Hình 5.3. Luồng tạo vùng AOI và chuẩn bị ảnh.*

- Ảnh vừa về chưa ghép ngay, đợi 60 phút để ảnh trong ngày về đủ.
- Chỗ mây, không có dữ liệu được tô `0`, coi là "không nhìn thấy".
- Sửa vùng (mở rộng, kéo dài ngày) thì lượt sau tự tải bù phần thiếu.
- OSM Service cắt nhà, đường theo vùng mới từ bản OSM gần ngày bắt đầu nhất.

### 5.3.2. Phân tích một vùng: một ngày hoặc nhiều ngày

Người dùng chọn vùng, chọn một hoặc nhiều ảnh, chọn ảnh mốc (thường là ảnh trước lũ) và mô hình.

- **Một ngày:** chỉ có một ảnh, sông hồ có sẵn lấy từ lớp mặt nước Overture để tách nước thường xuyên.
- **Nhiều ngày:** mỗi ảnh so với ảnh mốc ra **nước mới (ngập)**, **nước đã rút**, **nước thường xuyên**; so với ảnh liền trước ra phần **lan thêm** hay **rút bớt**.


```mermaid
sequenceDiagram
    participant B as Trình duyệt
    participant A as API Gateway
    participant D as MySQL
    participant K as Worker
    participant S as Dispatcher
    participant G as GPU Server
    participant R as R2
    B->>A: POST /api/jobs (ảnh, ảnh mốc, mô hình)
    A->>D: Job "Đang chờ"
    A->>K: Đánh thức
    K->>K: Chuẩn bị: ghép ảo tile, chọn lưới chung, chia cụm 32 tile
    K->>D: Ghi gpu_tasks, job "Chờ GPU"
    loop Mỗi task
        S->>D: Nhận task
        S->>G: Gửi danh sách URL tile (có chữ ký)
        G->>R: Tự tải tile 4 kênh
        G-->>S: Xác suất nước
        S->>K: Cụm này xong
        K->>D: Lớp xem trước, diện tích tạm tính
    end
    S->>D: Job "GPU xong"
    K->>K: Hậu xử lý: vùng ngập, nhà/đường ngập, phường/xã
    K->>D: Job "Xong" + kết quả
    K->>K: Tính ô H3, nạp mask sang Routing Service
```

*Hình 5.4. Luồng một lần phân tích.*

Trạng thái job đi theo chuỗi: **Đang chờ → Chuẩn bị → Chờ GPU → GPU xong → Hậu xử lý → Xong** (hoặc **Lỗi**, **Đã huỷ**). Trang web nhận thay đổi qua luồng sự kiện `/api/jobs/stream`, không phải hỏi liên tục.


```mermaid
stateDiagram-v2
    [*] --> queued
    queued --> preparing
    preparing --> waiting_gpu
    waiting_gpu --> gpu_done
    gpu_done --> postprocessing
    postprocessing --> done
    preparing --> failed
    waiting_gpu --> failed
    postprocessing --> failed
    queued --> cancelled
    waiting_gpu --> cancelled
    postprocessing --> cancelled
```

*Hình 5.5. Vòng đời trạng thái của job.*

**Phía Dispatcher:**

- Hỏi `/health` từng máy GPU mỗi 30 giây. Máy lỗi cho nghỉ 60 giây.
- Chọn máy có mô hình cần, còn chỗ trống, trọng số cao trước.
- Cỡ lô tự chỉnh 2–16 tile để mỗi lần gửi dưới khoảng 25 giây (Cloudflare cắt ở 100 giây).
- Tile đã chạy ở lần trước (cùng mô hình, cùng ảnh) thì lấy lại từ cache, không gửi GPU.
- Không có máy GPU nào bật thì job nằm ở "Chờ GPU", bật lên là chạy tiếp.

**Phía hậu xử lý (Worker):**

*Bảng 5.6. Các bước hậu xử lý.*

| **Tiến độ** | **Việc** |
|---|---|
| tới 80% | Ghép xác suất nước thành ảnh từng ngày, áp ngưỡng, lọc mảng nước quá nhỏ |
| 80–88% | Đọc mặt nước có sẵn, nhà, ranh giới phường/xã; so từng ảnh với ảnh mốc |
| 88% | Vùng ngập lớn nhất cả chuỗi, ngày bắt đầu ngập |
| 92% | Nhà, đường, điểm quan trọng (bệnh viện, trường) bị ngập; gắn phường/xã, gom khu nhà |
| 97% | Ghi `water_f<k>.tif`, `flood.tif`, `first_flood.tif`, `impact.gpkg`, PNG từng ngày |

Diện tích và chiều dài tính trên lưới UTM, không tính trên kinh vĩ độ.

### 5.3.3. Tải ảnh lên để phân tích

Người dùng có ảnh GeoTIFF riêng (PlanetScope, SuperDove 4/8 kênh) có thể tải lên ở trang **Phân tích** hoặc **Dự báo lũ**. File lớn không đi qua VM web mà gửi thẳng sang flood-map-tile theo từng mảnh 8 MB, rồi Processing Service cắt tile giống hệt ảnh tải tự động.


```mermaid
sequenceDiagram
    participant FE as Frontend
    participant A as API Gateway
    participant T as Tile API
    participant P as Processing Service
    participant R as R2
    FE->>A: Xin vé upload (POST /api/uploads/ticket)
    A-->>FE: batch_id, ticket JWT (30 phút)
    FE->>T: Tạo batch (Bearer ticket)
    loop Từng file, từng mảnh 8 MB
        FE->>T: PUT .../chunks/{c}
    end
    FE->>T: Commit (ngày chụp, thứ tự ảnh)
    P->>P: Dựng lưới UTM chung, cắt tile 4 kênh + RGB
    P->>R: Đẩy toàn bộ tile, cuối cùng ghi _READY.json
    FE->>T: Hỏi trạng thái mỗi 2 giây → ready
    FE->>A: Đăng ký ảnh (POST /api/scenes/register-batch)
    A->>R: Kiểm tra _READY.json
    A->>A: Ghi bảng scenes
    opt Chạy phân tích ngay
        FE->>A: POST /api/jobs
    end
```

*Hình 5.6. Luồng tải ảnh lên.*

- Chia mảnh để không vướng giới hạn 100 MB và 100 giây của Cloudflare. Mảnh lỗi thì gửi lại riêng mảnh đó.
- `_READY.json` ghi sau cùng, nên khi VM web thấy file này thì GPU chắc chắn tải được đủ tile từ R2.
- Ảnh tải lên nằm riêng trong nhánh `uploads/`, không lẫn với kho ảnh tải tự động.
- Admin xoá ảnh thì xoá cả trên Block Storage lẫn R2.

### 5.3.4. Bản đồ H3, cứu hộ và dẫn đường

Sau khi job xong, Worker chia vùng thành các ô lục giác H3 (độ phân giải 7, 8, 9) và tính cho từng ô, từng ngày: **% diện tích ngập mới** và **số nhà ngập**. Trang **Bản đồ H3** tô màu ô theo hai chỉ số này, ô càng đậm càng nguy hiểm, giúp điều phối viên thấy ngay khu cần ưu tiên.


```mermaid
sequenceDiagram
    participant K as Worker
    participant D as MySQL
    participant R as Routing Service
    participant C as Điều phối viên
    participant A as API Gateway
    participant T as Đội cứu hộ
    K->>D: Ghi h3_flood (% ngập, nhà ngập mỗi ô, mỗi ngày)
    K->>R: Nạp mask ngập (mask_id = geoai-<job>)
    C->>A: Mở /h3, chọn ô nặng
    C->>A: Giao đội (POST /api/missions)
    A->>R: Tìm tuyến từ vị trí đội tới ô (xe + xuồng)
    A->>D: Lưu nhiệm vụ + tuyến
    A-->>T: Web Push
    T->>A: Gửi GPS, tính lại tuyến
    C->>A: Gửi cảnh báo cho các ô (POST /api/alerts)
    A-->>T: Web Push cho người có vị trí trong ô
```

*Hình 5.7. Luồng bản đồ H3, giao đội và dẫn đường.*

Routing Service tìm đường như sau:

- Graph đường toàn Việt Nam theo năm, mask ngập theo từng job. Mask chỉ giữ phần ngập bám vào mạng đường.
- Tuyến luôn né đoạn ngập, vẫn giữ cầu đi qua vùng ngập, chặn hầm ngập.
- Điểm đầu hoặc cuối bị cô lập thì chế độ `rescue_multimodal` tách thành đoạn xe tới điểm hạ xuồng và chặng xuồng qua mặt nước.
- Né ngập theo ảnh ngày đang xem, hoặc theo vùng lan dự báo +12h/+24h/+48h.
- Điểm chặn đường (cầu gãy, sạt lở) do người dùng báo, được duyệt thì chặn hẳn.

*Bảng 5.7. Các trang phục vụ cứu hộ.*

| **Trang** | **Ai dùng** | **Làm gì** |
|---|---|---|
| `/h3` | Mọi vai trò; giao đội, cảnh báo: coordinator, admin | Xem ô H3 theo từng ngày, chọn đường A → B, giao đội, gửi cảnh báo |
| `/team` | Đội cứu hộ | Nhiệm vụ của đội, tuyến xe + xuồng, gửi vị trí, báo xong |
| `/alerts` | Mọi tài khoản | Bật thông báo, xem cảnh báo, đường đi bộ di tản tới ô khô gần nhất |

## 5.4. Thiết kế dữ liệu

### 5.4.1. Cơ sở dữ liệu

MySQL chỉ giữ trạng thái và số liệu tóm tắt. Ảnh, tile, file kết quả nằm trên Block Storage và R2. Bảng `jobs` và `gpu_tasks` vừa ghi việc vừa là hàng đợi.


```mermaid
erDiagram
    users ||--o{ jobs : "tạo"
    flood_events |o--o{ jobs : "gom"
    jobs ||--o{ gpu_tasks : "chia thành"
    scenes ||--o{ scene_items : "gồm"
    jobs ||--o{ h3_flood : "số liệu ô"
    h3_cells ||--o{ h3_flood : "ô"
    rescue_teams ||--o{ missions : "nhận"
    jobs |o--o{ missions : "theo"
    jobs |o--o{ alerts : "theo"
```

*Hình 5.8. Sơ đồ quan hệ cơ sở dữ liệu.*

*Bảng 5.8. Các bảng chính.*

| **Bảng** | **Nội dung** |
|---|---|
| `users`, `refresh_tokens` | Tài khoản, vai trò, phiên đăng nhập |
| `scenes`, `scene_items` | Ảnh đã cắt tile (theo ngày hoặc tải lên), gồm những scene Planet nào |
| `jobs` | Lần phân tích: tham số, trạng thái, tiến độ, kết quả tóm tắt |
| `gpu_tasks` | Từng cụm tile gửi GPU, ai đang giữ, hết hạn lúc nào |
| `gpu_nodes` | Trạng thái máy GPU |
| `h3_cells`, `h3_flood` | Lưới ô H3; % ngập và số nhà ngập theo job, ngày, ô |
| `rescue_teams`, `missions` | Đội cứu hộ, nhiệm vụ kèm tuyến đường |
| `alerts`, `push_subscriptions` | Cảnh báo đã gửi; vị trí và đăng ký Web Push của người dùng |

Phía flood-map-tile có thêm `ingestion_jobs` (MySQL) và `imagery_assets` (MongoDB) cho ảnh thô.

### 5.4.2. Tổ chức lưu trữ

```text
/mnt/block_storage/
├── geoai_raw/                   ảnh thô, OSM (Ingestion Service ghi)
├── geoai_processed/             flood-map-tile ghi, VM web chỉ đọc
│   ├── training_dataset/        tile 4 kênh theo vùng, theo ngày
│   ├── rgb_tiles/               tile RGB cùng lưới
│   ├── uploads/                 batch ảnh người dùng tải lên
│   ├── pmtiles/                 nhà/đường dạng vector tile
│   └── routing/                 graph theo năm, mask ngập, điểm chặn
└── geoai-flood-app/             VM web ghi
    ├── jobs/<mã job>/           kết quả từng lần phân tích
    ├── tiles/                   cache tile bản đồ
    └── cache/gpu/               cache kết quả GPU theo tile
```

Tile 4 kênh, RGB, ảnh nền và PMTiles có bản sao trên R2 để GPU và trình duyệt tải thẳng, đỡ băng thông VM.

## 5.5. Giao diện lập trình (API)

*Bảng 5.9. API chính của geoai-flood-app.*

| **Phương thức** | **Đường dẫn** | **Mô tả** |
|---|---|---|
| POST | `/api/auth/login` | Đăng nhập |
| GET / POST / PUT | `/api/aois[/{id}]` | Xem, tạo, sửa vùng AOI |
| POST | `/api/aois/{id}/sync` | Gửi vùng sang flood-map-tile để tải ảnh |
| GET | `/api/scenes` | Ảnh đã cắt tile theo vùng, ngày |
| POST | `/api/uploads/ticket` | Cấp vé tải ảnh lên |
| POST | `/api/scenes/register-batch` | Đăng ký ảnh đã tải lên |
| POST | `/api/jobs` | Tạo phân tích |
| GET | `/api/jobs/{id}` | Chi tiết, kết quả, link tải |
| GET | `/api/jobs/stream` | Đẩy trạng thái job theo thời gian thực |
| GET | `/api/h3/cells` | Ô H3 kèm % ngập, nhà ngập của job |
| POST | `/api/missions` | Giao nhiệm vụ, tính tuyến cho đội |
| POST | `/api/alerts` | Gửi cảnh báo cho các ô |
| GET | `/api/evacuate` | Đường di tản đi bộ |
| POST | `/api/route` | Tìm đường A → B né ngập |
| GET / PATCH | `/api/admin/nodes[/{name}]` | Quản lý máy GPU |

*Bảng 5.10. API của các service ngoài khối web.*

| **Service** | **Đường dẫn** | **Mô tả** |
|---|---|---|
| GPU Server | `GET /health` | GPU, bộ nhớ, mô hình đã nạp |
| GPU Server | `POST /v1/segment-urls/{model}` | Nhận danh sách URL tile trên R2, trả xác suất nước |
| GPU Server | `POST /v1/segment/{model}` | Nhận thẳng lô tile, trả xác suất nước |
| Tile API | `POST /api/v1/admin/aois` | Tạo/cập nhật vùng cần tải ảnh |
| Tile API | `PUT /api/v1/uploads/batches/{id}/files/{i}/chunks/{c}` | Nhận một mảnh file tải lên |
| Routing Service | `POST /v1/masks/ingest` | Nạp mask ngập |
| Routing Service | `POST /v1/route` | Tìm tuyến né ngập |

## 5.6. Bảo mật

- Từ Internet chỉ vào được qua Cloudflare → Nginx cổng 443. Tường lửa VM chỉ nhận IP Cloudflare.
- Máy GPU chỉ mở kết nối ra ngoài qua Cloudflare Tunnel, kiểm khoá `X-API-Key`.
- Mật khẩu băm Argon2id. Access token sống 15 phút, refresh token 7 ngày, đổi mới mỗi lần làm mới.
- Năm vai trò: `viewer`, `analyst`, `coordinator`, `rescue_team`, `admin`.
- Giữa các container dùng `X-Internal-Key`; giữa hai khối dùng `X-AOI-Token`, vé upload JWT, token Routing Service.
- File kết quả và tile R2 tải qua link có chữ ký, có hạn.
- MySQL nằm trong mạng riêng Oracle Cloud. Mọi bí mật nằm trong `config.yml`, không lên git.

## 5.7. Thử nghiệm và đánh giá

### 5.7.1. Môi trường thử nghiệm

*Bảng 5.11. Môi trường thử nghiệm.*

| **Thành phần** | **Cấu hình** |
|---|---|
| VM web | Oracle Cloud, 1 vCPU, 6 GB RAM, Docker |
| VM xử lý ảnh | Oracle Cloud, 1 vCPU |
| Cơ sở dữ liệu | MySQL HeatWave, MongoDB Atlas |
| GPU Server | Colab T4, Kaggle T4, VM thuê |
| Lưu trữ | Block Storage OCFS2, Cloudflare R2 |
| Dữ liệu | PlanetScope (chương trình sinh viên), OSM Geofabrik |

### 5.7.2. Thử nghiệm chức năng

*Bảng 5.12. Kịch bản thử nghiệm chức năng.*

| **Mã** | **Kịch bản** | **Kết quả mong đợi** | **Kết quả** |
|---|---|---|---|
| TC1 | Tạo vùng AOI mới, đồng bộ | Ảnh của vùng được tải, cắt tile, hiện ở trang Phân tích | Chưa ghi nhận |
| TC2 | Mở rộng khoảng ngày của vùng | Ảnh thiếu được tải bù ở lượt sau | Chưa ghi nhận |
| TC3 | Phân tích một ngày | Job tới "Xong", có vùng ngập, nhà/đường ngập | Chưa ghi nhận |
| TC4 | Phân tích chuỗi nhiều ngày | Có nước mới, nước rút, lan/rút theo từng ngày | Chưa ghi nhận |
| TC5 | Tải lên 2 file GeoTIFF và chạy phân tích | Batch tới `ready`, đăng ký ảnh, job chạy xong | Chưa ghi nhận |
| TC6 | Tắt máy GPU giữa lúc chạy | Task giao lại, job vẫn xong khi có máy | Chưa ghi nhận |
| TC7 | Mở `/h3` của job vừa xong | Ô tô màu theo % ngập, nhà ngập | Chưa ghi nhận |
| TC8 | Giao đội tới ô bị cô lập | Có tuyến xe + xuồng, đội nhận Web Push | Chưa ghi nhận |
| TC9 | Tìm đường A → B qua vùng ngập | Tuyến né đoạn ngập, vẫn qua cầu | Chưa ghi nhận |
| TC10 | Tải file kết quả | Mở được trong QGIS, đúng vị trí | Chưa ghi nhận |

### 5.7.3. Đánh giá hiệu năng

*Bảng 5.13. Thời gian xử lý theo kích thước vùng (Clay v1.5 + UNet, GPU T4).*

| **Diện tích** | **Số ảnh** | **Số tile** | **Chuẩn bị** | **GPU** | **Hậu xử lý** | **Tổng** |
|---|---|---|---|---|---|---|
| ~25 km² | 1 | Chưa ghi nhận | Chưa ghi nhận | Chưa ghi nhận | Chưa ghi nhận | Chưa ghi nhận |
| ~100 km² | 1 | Chưa ghi nhận | Chưa ghi nhận | Chưa ghi nhận | Chưa ghi nhận | Chưa ghi nhận |
| ~100 km² | 4 | Chưa ghi nhận | Chưa ghi nhận | Chưa ghi nhận | Chưa ghi nhận | Chưa ghi nhận |

> Ảnh giao diện (Vùng AOI, Phân tích, Bản đồ H3, Đội cứu hộ) bổ sung sau khi chạy thử trên vùng thực tế.

### 5.7.4. Hạn chế

- Phụ thuộc ảnh quang học. Vùng mây che ngay sau lũ không nhìn thấy được.
- Sai số mô hình truyền sang thống kê. Vùng đô thị dễ báo nhầm, số nhà ngập có thể cao hơn thực tế.
- Chất lượng tìm đường phụ thuộc độ đầy đủ của dữ liệu OSM tại vùng.
- Máy GPU miễn phí có giới hạn phiên; nhiều job cùng lúc thì phải xếp hàng.
- Đổi graph năm khác lần đầu mất tới 90 giây để GraphHopper nạp.

## 5.8. Kết luận chương 5

Chương 5 trình bày hệ thống gồm hai khối: flood-map-tile tải, giám sát và tiền xử lý ảnh cho từng vùng lũ, kèm service tìm đường; geoai-flood-app điều phối GPU, hậu xử lý mask và phục vụ giao diện. Bốn luồng chính là tạo vùng AOI, phân tích một hoặc nhiều ngày, tải ảnh lên, và bản đồ H3 phục vụ cứu hộ có dẫn đường né ngập.

### Tài liệu tham khảo của chương

1. Angular — https://angular.dev
2. MapLibre GL JS — https://maplibre.org
3. GDAL — https://gdal.org
4. GraphHopper — https://www.graphhopper.com
5. H3: Uber's Hexagonal Hierarchical Spatial Index — https://h3geo.org
6. Cloudflare Tunnel — https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/
7. Cloudflare R2 — https://developers.cloudflare.com/r2/
8. Oracle MySQL HeatWave — https://www.oracle.com/mysql/
9. OpenStreetMap, Geofabrik — https://www.openstreetmap.org, https://download.geofabrik.de
10. Overture Maps Foundation — https://overturemaps.org
11. Planet Labs — PlanetScope — https://www.planet.com
