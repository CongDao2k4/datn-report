# CHƯƠNG 5: XÂY DỰNG ỨNG DỤNG PHÂN TÍCH TÁC ĐỘNG NGẬP LỤT

Chương này trình bày thiết kế ứng dụng web geoai-flood-app. Luồng dự kiến nhận khu vực do người dùng chọn, chạy mô hình trên ảnh PlanetScope và chồng lớp vùng nước với dữ liệu địa hình, công trình và đường giao thông để ước tính tác động.

Nội dung chương gồm: yêu cầu của hệ thống, các ca sử dụng (use case) và kịch bản chức năng, kiến trúc tổng thể, sơ đồ triển khai, các sơ đồ tuần tự và hoạt động, thiết kế dữ liệu và lớp, giao diện lập trình (API), và phần thử nghiệm, đánh giá.

> Các kết quả thử nghiệm định lượng và ảnh chụp giao diện thực tế sẽ được cập nhật tương ứng theo phiên bản triển khai.

## 5.1. Yêu cầu của hệ thống

### 5.1.1. Bài toán đặt ra cho phần mềm

Ứng dụng phải giải quyết một bài toán thực tế. Khi một trận lũ xảy ra ở một khu vực, người dùng cần trả lời nhanh ba câu hỏi:

1.  **Nước đang ngập ở đâu?** Đây là đầu ra của mô hình phân đoạn.

2.  **Ngập sâu khoảng bao nhiêu?** Câu hỏi này được ước lượng bằng mô hình số độ cao (DEM).

3.  **Những công trình, tuyến đường nào bị ảnh hưởng?** Câu hỏi này được trả lời bằng cách chồng lớp vùng ngập lên dữ liệu công trình Overture Maps và OpenStreetMap.

### 5.1.2. Yêu cầu chức năng

*Bảng 5.1. Yêu cầu chức năng.*

| **Mã** | **Yêu cầu**                                                                                                              |
|--------|----------------------------------------------------------------|
| FR1    | Hiển thị bản đồ nền và ảnh vệ tinh PlanetScope của khu vực quan tâm                                                      |
| FR2    | Cho phép người dùng vẽ hoặc chọn vùng quan tâm (Area of Interest, AOI) trên bản đồ                                       |
| FR3    | Cho phép chọn ảnh vệ tinh đầu vào (theo ngày hoặc theo kỳ basemap) và chọn mô hình (ClayV1.5 UNet Hybrid, ResNet34-UNet) |
| FR4    | Gửi yêu cầu phân tích, xử lý bất đồng bộ (asynchronous) và cho phép theo dõi tiến trình                                  |
| FR5    | Chạy mô hình phân đoạn trên GPU từ xa và nhận lại mặt nạ nước dạng GeoTIFF                                               |
| FR6    | Kết hợp mặt nạ nước với DEM và dữ liệu công trình, đường giao thông để xác định đối tượng bị ảnh hưởng                   |
| FR7    | Hiển thị kết quả trên bản đồ (lớp vùng ngập, lớp công trình bị ảnh hưởng) và bảng thống kê                               |
| FR8    | Xuất kết quả: mặt nạ GeoTIFF, vùng ngập và công trình dạng GeoJSON, thống kê dạng CSV                                    |
| FR9    | Lưu và xem lại lịch sử các lần phân tích                                                                                 |
| FR10   | Quản trị: quản lý GPU engine, kiểm tra trạng thái, quản lý dữ liệu nền                                                   |

### 5.1.3. Yêu cầu phi chức năng

*Bảng 5.2. Yêu cầu phi chức năng.*

| **Nhóm**                | **Yêu cầu**                                                                                                                                               |
|----------------|--------------------------------------------------------|
| Hiệu năng               | Một AOI cỡ vài chục km² phải được phân tích trong vài phút. Giao diện không bị treo trong thời gian chờ nhờ cơ chế xử lý bất đồng bộ.                     |
| Sẵn sàng (availability) | Không phụ thuộc vào một GPU duy nhất. Khi một engine (Kaggle, Colab, VM thuê) ngừng hoạt động, hệ thống tự chuyển sang engine khác.                       |
| Bảo mật                 | GPU engine không mở cổng ra Internet công khai. Mọi truy cập đi qua Cloudflare Zero Trust. Thông tin bí mật nằm trong file cấu hình không đưa lên kho mã. |
| Chi phí                 | Tận dụng GPU T4 miễn phí hoặc chi phí thấp. Máy chủ web và cơ sở dữ liệu dùng hạ tầng Oracle Cloud sẵn có.                                                |
| Dễ triển khai           | Mỗi thành phần (backend, frontend, gpu-node) khởi động bằng **một** script start.sh. Mã GPU node chạy trực tiếp trong notebook Colab hoặc Kaggle.         |
| Mở rộng                 | Thêm mô hình mới hoặc engine mới chỉ cần sửa cấu hình, không phải sửa mã.                                                                                 |

## 5.2. Phân tích ca sử dụng

### 5.2.1. Tác nhân

*Bảng 5.3. Các tác nhân (actor) của hệ thống.*

| **Tác nhân**          | **Mô tả**                                                                                   |
|--------------------|----------------------------------------------------|
| Người dùng (User)     | Cán bộ phân tích, người làm công tác ứng phó thiên tai. Thực hiện phân tích và xem kết quả. |
| Quản trị viên (Admin) | Người vận hành hệ thống: quản lý GPU engine, dữ liệu nền, tài khoản.                        |
| GPU Engine            | Tác nhân hệ thống: máy GPU từ xa (Kaggle, Colab, VM thuê) chạy mô hình phân đoạn.           |
| Nguồn dữ liệu ngoài   | Tác nhân hệ thống: Planet (ảnh), USGS 3DEP (DEM), Overture Maps và OSM (công trình, đường). |

### 5.2.2. Sơ đồ ca sử dụng tổng quát

![Hình 5.1. Sơ đồ ca sử dụng tổng quát. Đường nét đứt biểu diễn quan hệ include/extend.](images/chuong-5/hinh-5-1.png)

*Hình 5.1. Sơ đồ ca sử dụng tổng quát. Đường nét đứt biểu diễn quan hệ include/extend.*

Ca sử dụng trung tâm là **"Chạy phân tích ngập"** (UC4). Ca này bao gồm (include) việc chọn AOI, chọn ảnh và mô hình, và kích hoạt suy luận trên GPU Engine. Các ca sử dụng còn lại xoay quanh việc chuẩn bị đầu vào và khai thác kết quả của UC4.

### 5.2.3. Kịch bản chức năng

*Bảng 5.4. Kịch bản ca sử dụng "Chạy phân tích ngập" (UC4).*

| **Mục**        | **Nội dung**                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
|---------------|---------------------------------------------------------|
| Tác nhân       | Người dùng; GPU Engine (thứ cấp)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| Mô tả          | Người dùng yêu cầu hệ thống xác định vùng ngập và đối tượng bị ảnh hưởng trong một AOI                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| Tiền điều kiện | Người dùng đã đăng nhập. Khu vực có ảnh PlanetScope 4 kênh, DEM và dữ liệu Overture trong kho dữ liệu. Có ít nhất một GPU engine đang hoạt động.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| Luồng chính    | 1\. Người dùng vẽ AOI trên bản đồ. 2. Người dùng chọn ảnh vệ tinh (ngày hoặc kỳ basemap) và chọn mô hình; mặc định là ClayV1.5 UNet Hybrid (có thể chuyển sang ResNet34-UNet ngưỡng 0,50). 3. Người dùng nhấn "Phân tích". 4. Hệ thống kiểm tra AOI (diện tích, có dữ liệu), tạo bản ghi phân tích với trạng thái queued, trả mã phân tích. 5. Hệ thống cắt ảnh theo AOI, chọn một GPU engine đang hoạt động, gửi ảnh. 6. GPU engine cắt tile, chạy mô hình, ghép kết quả, trả mặt nạ nước. 7. Hệ thống kết hợp mặt nạ với DEM và dữ liệu công trình, tính thống kê, lưu kết quả, chuyển trạng thái sang done. 8. Giao diện hiển thị lớp vùng ngập và bảng thống kê. |
| Luồng thay thế | 4a. AOI quá lớn hoặc ngoài vùng có dữ liệu: hệ thống báo lỗi, không tạo phân tích. 5a. Engine được chọn không phản hồi: hệ thống thử engine kế tiếp trong danh sách. 5b. Không còn engine nào hoạt động: phân tích chuyển sang failed, kèm thông báo "Không có GPU khả dụng". 6a. Lỗi khi suy luận: ghi log, phân tích chuyển sang failed.                                                                                                                                                                                                                                                                                                                           |
| Hậu điều kiện  | Có một bản ghi phân tích trạng thái done, kèm file mặt nạ, file GeoJSON và thống kê, xem lại được trong lịch sử.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |

*Bảng 5.5. Kịch bản ca sử dụng "Xem thống kê tác động" (UC7).*

| **Mục**        | **Nội dung**                                                                                                                                                                                                                                                                                                                                                                                                              |
|---------------|---------------------------------------------------------|
| Tác nhân       | Người dùng                                                                                                                                                                                                                                                                                                                                                                                                                |
| Tiền điều kiện | Có phân tích ở trạng thái done                                                                                                                                                                                                                                                                                                                                                                                            |
| Luồng chính    | 1\. Người dùng mở một phân tích (vừa chạy xong, hoặc từ lịch sử). 2. Hệ thống hiển thị: tổng diện tích ngập (km²), độ sâu ngập ước tính (trung bình, lớn nhất), số công trình bị ảnh hưởng, tổng chiều dài đường bị ngập. 3. Người dùng nhấn vào một công trình trên bản đồ để xem chi tiết: loại công trình, độ sâu ước tính tại vị trí đó. 4. Người dùng có thể bật/tắt các lớp: ảnh gốc, vùng ngập, công trình, đường. |
| Luồng thay thế | 2a. Khu vực không có dữ liệu công trình: chỉ hiển thị diện tích ngập, kèm cảnh báo thiếu dữ liệu.                                                                                                                                                                                                                                                                                                                         |
| Hậu điều kiện  | Không thay đổi dữ liệu                                                                                                                                                                                                                                                                                                                                                                                                    |

*Bảng 5.6. Kịch bản ca sử dụng "Quản lý GPU engine" (UC10).*

| **Mục**        | **Nội dung**                                                                                                                                                                                                                                                                                                                                                              |
|---------------|---------------------------------------------------------|
| Tác nhân       | Quản trị viên                                                                                                                                                                                                                                                                                                                                                             |
| Tiền điều kiện | Quản trị viên đã đăng nhập. GPU node đã chạy và có tunnel Cloudflare.                                                                                                                                                                                                                                                                                                     |
| Luồng chính    | 1\. Quản trị viên mở trang quản lý engine. 2. Hệ thống hiển thị danh sách engine (Kaggle, Colab, VM thuê) kèm trạng thái, mô hình đã nạp, GPU và thời điểm kiểm tra gần nhất. 3. Quản trị viên thêm engine mới (tên, địa chỉ tunnel, thứ tự ưu tiên) hoặc tạm ngưng một engine. 4. Quản trị viên nhấn "Kiểm tra", hệ thống gọi /health của engine và cập nhật trạng thái. |
| Luồng thay thế | 4a. Engine không phản hồi trong thời gian chờ: đánh dấu offline.                                                                                                                                                                                                                                                                                                          |
| Hậu điều kiện  | Danh sách engine và trạng thái được cập nhật                                                                                                                                                                                                                                                                                                                              |

## 5.3. Kiến trúc hệ thống

### 5.3.1. Các quyết định thiết kế chính

Kiến trúc hệ thống xuất phát từ một ràng buộc thực tế: **máy chủ web không có GPU, còn GPU thì không cố định**. GPU T4 miễn phí trên Kaggle và Colab chỉ tồn tại trong một phiên làm việc có giới hạn thời gian. Vì vậy hệ thống được tách thành hai phần độc lập:

-   **Phần cố định** chạy trên một máy ảo Oracle Cloud: giao diện web, backend, cơ sở dữ liệu và kho dữ liệu địa lý. Phần này luôn hoạt động.

-   **Phần tính toán GPU (GPU node)** chạy ở bất kỳ đâu có GPU, có thể là notebook Kaggle, notebook Colab hoặc VM thuê. Mỗi GPU node nạp sẵn hai mô hình và cung cấp một API suy luận nhỏ.

Hai phần giao tiếp qua **Cloudflare Tunnel**. GPU node chủ động mở kết nối ra ngoài tới Cloudflare thông qua tiến trình cloudflared, nên không cần mở cổng hay có địa chỉ IP công khai. Điều này cũng là cách duy nhất khả thi trong môi trường notebook. Các yêu cầu từ backend tới GPU node được **Cloudflare Zero Trust (Access)** xác thực bằng service token. Các yêu cầu không kèm token hợp lệ sẽ bị từ chối truy cập vào API của GPU node ngay cả khi biết trước địa chỉ dịch vụ.

Các quyết định khác:

-   **Xử lý bất đồng bộ.** Một lần phân tích mất từ vài chục giây đến vài phút. Backend nhận yêu cầu, trả ngay mã phân tích, rồi xử lý ở nền (background). Giao diện truy vấn trạng thái định kỳ (polling) cho đến khi hoàn tất.

-   **Backend giữ toàn bộ logic nghiệp vụ.** GPU node chỉ đảm nhiệm duy nhất tác vụ nhận ảnh đầu vào và trả về mặt nạ phân đoạn. Mọi xử lý địa lý (cắt ảnh theo AOI, chồng lớp DEM và công trình, thống kê) nằm ở backend. Nhờ vậy GPU node đơn giản, dễ khởi động lại, và có thể thay thế bất kỳ lúc nào.

-   **Cấu hình tập trung trong config.yml.** File này chứa địa chỉ engine, service token, thông tin kết nối cơ sở dữ liệu, đường dẫn kho dữ liệu, mô hình và ngưỡng mặc định. File không được đưa lên Git (.gitignore). Hệ thống không dùng biến môi trường.

### 5.3.2. Sơ đồ ngữ cảnh hệ thống

![Hình 5.2. Sơ đồ ngữ cảnh. Nét đứt là dữ liệu được tải trước (offline), không truy cập trực tiếp khi người dùng phân tích.](images/chuong-5/hinh-5-2.png)

*Hình 5.2. Sơ đồ ngữ cảnh. Nét đứt là dữ liệu được tải trước (offline), không truy cập trực tiếp khi người dùng phân tích.*

Dữ liệu ảnh, DEM và Overture được **tải trước** cho các khu vực quan tâm và lưu trên block storage của máy chủ. Khi phân tích, hệ thống không phụ thuộc vào các dịch vụ ngoài, nên phản hồi nhanh và ổn định hơn.

### 5.3.3. Sơ đồ kiến trúc thành phần

![Hình 5.3. Kiến trúc thành phần của hệ thống.](images/chuong-5/hinh-5-3.png)

*Hình 5.3. Kiến trúc thành phần của hệ thống.*

*Bảng 5.7. Vai trò của từng thành phần.*

| **Thành phần**  | **Công nghệ**                      | **Vai trò**                                                                                                                          |
|----------------|-------------------|--------------------------------------|
| Frontend        | Angular                            | Giao diện một trang (Single Page Application). Hiển thị bản đồ, công cụ vẽ AOI, form phân tích, lớp kết quả, bảng thống kê, lịch sử. |
| Web server      | nginx                              | Phục vụ bản build tĩnh của Angular. Chuyển tiếp (reverse proxy) các yêu cầu /api tới backend.                                        |
| Backend         | Python (thiết kế)                  | REST API, quản lý phân tích (job), chọn GPU engine, cắt ảnh, phân tích tác động, đọc ghi cơ sở dữ liệu.                              |
| Cơ sở dữ liệu   | MySQL HeatWave (Oracle Cloud)      | Lưu người dùng, engine, phân tích, kết quả thống kê. Dịch vụ được quản lý (managed), không tự cài trên VM.                           |
| Kho dữ liệu     | Block storage của VM               | Lưu ảnh vệ tinh, basemap, DEM, dữ liệu Overture và file kết quả.                                                                     |
| GPU node        | Python + PyTorch, cloudflared      | Nạp 2 mô hình, cung cấp API suy luận. Chạy trong notebook Kaggle/Colab hoặc trên VM GPU.                                             |
| Mạng và bảo mật | Cloudflare DNS, Tunnel, Zero Trust | Tên miền, TLS, che giấu địa chỉ máy chủ, xác thực truy cập GPU node.                                                                 |

### 5.3.4. Sơ đồ triển khai

![Hình 5.4. Sơ đồ triển khai. Các GPU node chỉ tạo kết nối đi ra (outbound) tới Cloudflare, không mở cổng nào.](images/chuong-5/hinh-5-4.png)

*Hình 5.4. Sơ đồ triển khai. Các GPU node chỉ tạo kết nối đi ra (outbound) tới Cloudflare, không mở cổng nào.*

Mỗi thành phần có đúng một script khởi động:

*Bảng 5.8. Cấu trúc triển khai.*

| **Thư mục** | **Script**                                                                      | **Chức năng chính**                                                                       |
|----------------|---------------|-----------------------------------------|
| frontend/   | start.sh                                                                        | Cài thư viện, build Angular ở chế độ production, chép bản build vào thư mục nginx phục vụ |
| backend/    | start.sh                                                                        | Tạo môi trường Python, cài thư viện, đọc config.yml, khởi động API và job worker          |
| gpu-node/   | start.sh (VM thuê); trên Kaggle/Colab chạy trực tiếp file Python trong notebook | Nạp 3 checkpoint, khởi động model server, chạy cloudflared với tunnel đã đặt tên          |

Mỗi GPU node dùng một **named tunnel** của Cloudflare với tên miền con cố định (ví dụ gpu-kaggle.\<tên miền\>). Khi notebook khởi động lại, địa chỉ không đổi, và backend không phải cập nhật cấu hình.

## 5.4. Luồng xử lý của một lần phân tích

### 5.4.1. Sơ đồ tuần tự: chạy phân tích ngập

![Hình 5.5. Sơ đồ tuần tự của ca sử dụng "Chạy phân tích ngập" (a) Tiếp nhận yêu cầu và suy luận.](images/chuong-5/hinh-5-5.png)

*Hình 5.5. Sơ đồ tuần tự của ca sử dụng "Chạy phân tích ngập" (a) Tiếp nhận yêu cầu và suy luận.*

![Hình 5.5 (b). Phân tích tác động và trả kết quả.](images/chuong-5/hinh-5-5-b.png)

*Hình 5.5 (b). Phân tích tác động và trả kết quả.*

Có hai điểm đáng chú ý trong luồng này. Thứ nhất, backend trả **202 Accepted** ngay ở bước 5, trước khi phân tích thực sự diễn ra, nên người dùng không phải chờ một yêu cầu HTTP kéo dài vài phút, vốn dễ bị ngắt kết nối bởi proxy (timeout). Thứ hai, trạng thái của phân tích đi qua một chuỗi rõ ràng (Hình 5.7), giúp giao diện hiển thị tiến trình trực quan và hỗ trợ truy vết khi phát sinh sự cố.

### 5.4.2. Sơ đồ tuần tự: chọn engine và chuyển đổi dự phòng

![Hình 5.6. Chọn GPU engine và chuyển sang engine dự phòng khi engine ưu tiên không hoạt động.](images/chuong-5/hinh-5-6.png)

*Hình 5.6. Chọn GPU engine và chuyển sang engine dự phòng khi engine ưu tiên không hoạt động.*

Phiên notebook miễn phí có giới hạn thời gian, và Kaggle hay Colab có thể ngắt phiên bất kỳ lúc nào. Cơ chế failover này là điều kiện để hệ thống hoạt động ổn định trên hạ tầng không ổn định. Ngoài kiểm tra theo yêu cầu, engine manager còn kiểm tra định kỳ tất cả engine để trang quản trị luôn có trạng thái mới.

### 5.4.3. Sơ đồ trạng thái của một phân tích

![Hình 5.7. Vòng đời trạng thái của một phân tích.](images/chuong-5/hinh-5-7.png)

*Hình 5.7. Vòng đời trạng thái của một phân tích.*

### 5.4.4. Sơ đồ hoạt động: xử lý trên GPU node

Phía GPU node thực hiện đúng quy trình suy luận đã dùng khi đánh giá mô hình ở Chương 4. Nhờ vậy độ chính xác khi triển khai nhất quán với kết quả thực nghiệm.

![Hình 5.8. Sơ đồ hoạt động của bước suy luận trên GPU node.](images/chuong-5/hinh-5-8.png)

*Hình 5.8. Sơ đồ hoạt động của bước suy luận trên GPU node.*

Một điểm kỹ thuật cần lưu ý là **chuẩn hóa đầu vào**. Khi huấn luyện, mỗi nguồn dữ liệu dùng mean và std riêng (Chương 3, mục 3.10). Khi triển khai, ảnh đầu vào không thuộc nguồn nào trong ba nguồn, nên phải chọn một bộ thống kê. Bộ thống kê được khai báo trong config.yml theo từng mô hình. Ảnh PlanetScope surface reflectance của Planet thường lưu dạng số nguyên nhân 10 000, nên được quy đổi theo thang dn_10000 trước khi chuẩn hóa.

## 5.5. Phân tích tác động

Sau khi có mặt nạ nước, backend thực hiện phân tích tác động gồm bốn bước:

![Hình 5.9. Quy trình phân tích tác động.](images/chuong-5/hinh-5-9.png)

*Hình 5.9. Quy trình phân tích tác động.*

1.  **Vector hóa (polygonize).** Mặt nạ raster được chuyển thành các polygon vùng ngập. Các vùng quá nhỏ, chỉ vài pixel, bị loại để giảm nhiễu.

2.  **Ước tính độ sâu ngập.** Cao độ mặt nước được ước tính từ cao độ DEM tại **đường biên** của vùng ngập: tại đường bờ, cao độ mặt nước xấp xỉ cao độ bề mặt địa hình. Độ sâu tại mỗi pixel ngập bằng cao độ mặt nước trừ cao độ địa hình. Đây là ý tưởng của các phương pháp ước tính độ sâu từ ảnh vệ tinh như FwDET (Floodwater Depth Estimation Tool). Kết quả chỉ là ước lượng; độ chính xác phụ thuộc vào độ phân giải và độ chính xác của DEM.

3.  **Chồng lớp với công trình và đường.** Footprint công trình từ Overture Maps và đường giao thông từ Overture hoặc OSM được giao (spatial intersection) với vùng ngập. Một công trình được coi là bị ảnh hưởng khi footprint của nó giao với vùng ngập. Mỗi công trình bị ảnh hưởng mang thêm độ sâu ước tính tại vị trí đó.

4.  **Thống kê.** Hệ thống tính tổng diện tích ngập (km²), độ sâu trung bình và lớn nhất, số công trình bị ảnh hưởng theo loại, và tổng chiều dài đường bị ngập (km).

Mọi phép tính diện tích và chiều dài được thực hiện trong **hệ tọa độ phẳng** (UTM của vùng AOI), không tính trực tiếp trên tọa độ kinh vĩ độ, để tránh sai số do biến dạng.

Phần lớn nước trên ảnh, như sông và hồ, là **nước thường xuyên** thay vì nước ngập do lũ (Chương 1, mục 1.3.1). Nếu kho dữ liệu có ảnh trước lũ của cùng khu vực, có thể chạy mô hình trên ảnh đó và lấy hiệu hai mặt nạ để tách riêng phần ngập mới.

## 5.6. Thiết kế dữ liệu

### 5.6.1. Cơ sở dữ liệu

![Hình 5.10. Sơ đồ thực thể – liên kết (ER) của cơ sở dữ liệu theo thiết kế.](images/chuong-5/hinh-5-10.png)

*Hình 5.10. Sơ đồ thực thể – liên kết (ER) của cơ sở dữ liệu theo thiết kế.*

Cơ sở dữ liệu chỉ lưu **metadata và thống kê**. Các file lớn như ảnh, mặt nạ và GeoJSON nằm trên block storage, cơ sở dữ liệu chỉ giữ đường dẫn. Cách tổ chức này giúp duy trì dung lượng cơ sở dữ liệu gọn nhẹ, tối ưu tốc độ sao lưu và tránh lưu trữ trực tiếp dữ liệu nhị phân kích thước lớn trong các bảng quan hệ.

### 5.6.2. Tổ chức kho dữ liệu

/mnt/block_storage/geoai-flood-app/\
├── basemap/ \# Planet basemap theo kỳ (mosaic)\
├── satellite/ \# ảnh PlanetScope theo cảnh / theo ngày\
├── dem/ \# DEM USGS 3DEP cho các vùng quan tâm\
├── overture/ \# công trình, đường (GeoParquet / GeoJSON)\
└── results/\
└── \<analysis_id\>/\
├── input.tif \# ảnh đã cắt theo AOI\
├── mask.tif \# mặt nạ nước từ GPU node\
├── flood.geojson \# polygon vùng ngập (+ độ sâu)\
├── affected.geojson \# công trình, đường bị ảnh hưởng\
└── stats.csv

## 5.7. Thiết kế lớp

### 5.7.1. Backend

![Hình 5.11. Sơ đồ lớp của backend theo thiết kế.](images/chuong-5/hinh-5-11.png)

*Hình 5.11. Sơ đồ lớp của backend theo thiết kế.*

### 5.7.2. GPU node

*Hình 5.12. Sơ đồ lớp của GPU node.*

GPU node nạp cả hai mô hình (ClayV1.5 UNet Hybrid và ResNet34-UNet) một lần khi khởi động và giữ chúng trong bộ nhớ GPU. Người dùng có thể chọn mô hình cho từng lần phân tích mà không mất thời gian nạp lại. Hai mô hình có tổng cộng khoảng 367 triệu tham số; ở độ chính xác float16, riêng phần trọng số chiếm khoảng 0,75 GB, vừa với bộ nhớ 15–16 GB của GPU T4 và còn dư cho các batch suy luận.

### 5.7.3. Frontend

![Hình 5.13. Cấu trúc component của frontend Angular theo thiết kế.](images/chuong-5/hinh-5-13.png)

*Hình 5.13. Cấu trúc component của frontend Angular theo thiết kế.*

## 5.8. Giao diện lập trình (API)

*Bảng 5.9. API của backend.*

| **Phương thức**    | **Đường dẫn**                   | **Mô tả**                                                |
|------------|--------------------------|-----------------------------------|
| POST               | /api/auth/login                 | Đăng nhập, nhận token phiên                              |
| GET                | /api/imagery?bbox=…             | Danh sách ảnh có sẵn cho một khu vực                     |
| GET                | /api/models                     | Danh sách mô hình và ngưỡng mặc định                     |
| POST               | /api/analyses                   | Tạo phân tích mới, trả analysis_id (202 Accepted)        |
| GET                | /api/analyses/{id}              | Trạng thái và tiến trình                                 |
| GET                | /api/analyses/{id}/result       | Thống kê và URL các lớp kết quả                          |
| GET                | /api/analyses/{id}/files/{kind} | Tải mask.tif, flood.geojson, affected.geojson, stats.csv |
| GET                | /api/analyses                   | Lịch sử phân tích của người dùng                         |
| GET / POST / PATCH | /api/admin/engines              | Xem, thêm, bật/tắt GPU engine                            |
| POST               | /api/admin/engines/{id}/check   | Kiểm tra trạng thái engine                               |

*Bảng 5.10. API của GPU node.*

| **Phương thức** | **Đường dẫn** | **Mô tả**                                                                  |
|------------|--------------------------|-----------------------------------|
| GET             | /health       | Trạng thái, tên GPU, bộ nhớ trống, mô hình đã nạp                          |
| GET             | /models       | Danh sách mô hình kèm ngưỡng và thống kê chuẩn hóa                         |
| POST            | /predict      | Nhận GeoTIFF 4 band (multipart) + tên mô hình + ngưỡng, trả mặt nạ GeoTIFF |

Mọi yêu cầu tới GPU node phải kèm hai header của Cloudflare Access (CF-Access-Client-Id, CF-Access-Client-Secret) lấy từ config.yml. Yêu cầu thiếu hoặc sai token bị Cloudflare chặn ngay ở edge, không đến được GPU node.

## 5.9. Bảo mật

-   **Không mở cổng trên GPU node.** cloudflared chỉ tạo kết nối đi ra. Hệ thống không mở bất kỳ đường truy cập trực tiếp nào từ Internet tới môi trường notebook.

-   **Xác thực máy với máy** bằng service token của Cloudflare Zero Trust. Token có thể thu hồi bất kỳ lúc nào trên bảng điều khiển Cloudflare.

-   **Che địa chỉ máy chủ.** Người dùng truy cập qua tên miền được Cloudflare proxy, nên địa chỉ IP của VM không lộ ra ngoài. Tường lửa của VM có thể chỉ mở cổng web cho dải IP của Cloudflare.

-   **Cơ sở dữ liệu trong mạng riêng.** MySQL HeatWave nằm trong private subnet của Oracle Cloud, chỉ VM ứng dụng truy cập được.

-   **Tách biệt thông tin nhạy cảm khỏi mã nguồn.** Mật khẩu cơ sở dữ liệu và token đều nằm trong config.yml, file này nằm trong .gitignore.

-   **Kiểm tra đầu vào.** Backend giới hạn diện tích AOI, kiểm tra hình học hợp lệ và giới hạn kích thước file tải lên, tránh các yêu cầu làm quá tải GPU hoặc ổ đĩa.

## 5.10. Thử nghiệm và đánh giá

### 5.10.1. Môi trường thử nghiệm

*Bảng 5.11. Môi trường thử nghiệm ứng dụng.*

| **Thành phần**     | **Cấu hình**                                                       |
|------------------------------------|------------------------------------|
| VM ứng dụng        | Oracle Cloud, Oracle Linux 9.5. Cấu hình chưa xác nhận.            |
| Cơ sở dữ liệu      | MySQL HeatWave, Oracle Cloud                                       |
| GPU node           | Kaggle T4, Colab T4, VM thuê T4                                    |
| Khu vực thử nghiệm | Chưa xác nhận                                                      |
| Dữ liệu            | PlanetScope (chương trình sinh viên), DEM USGS 3DEP, Overture Maps |

### 5.10.2. Thử nghiệm chức năng

*Bảng 5.12. Kịch bản thử nghiệm chức năng.*

| **Mã** | **Kịch bản**                                      | **Kết quả mong đợi**                                             | **Kết quả**   |
|------|---------------------|----------------------------|------------------|
| TC1    | Vẽ AOI hợp lệ, chọn ResNet34-UNet, chạy phân tích | Trạng thái đi từ queued đến done, hiển thị vùng ngập và thống kê | Chưa xác nhận |
| TC2    | Chạy cùng AOI với ClayV1.5 UNet Hybrid            | Cả hai mô hình đều trả kết quả, có thể so sánh                   | Chưa ghi nhận |
| TC3    | AOI vượt giới hạn diện tích                       | Báo lỗi, không tạo phân tích                                     | Chưa ghi nhận |
| TC4    | AOI ngoài vùng có dữ liệu                         | Báo lỗi "không có ảnh cho khu vực"                               | Chưa ghi nhận |
| TC5    | Tắt GPU engine ưu tiên 1 trong khi phân tích      | Tự chuyển sang engine ưu tiên 2, phân tích vẫn hoàn tất          | Chưa ghi nhận |
| TC6    | Tắt tất cả GPU engine                             | Phân tích chuyển sang failed, thông báo rõ ràng                  | Chưa ghi nhận |
| TC7    | Gọi /predict của GPU node không kèm token         | Bị Cloudflare chặn (403)                                         | Chưa ghi nhận |
| TC8    | Tải các file kết quả                              | File GeoTIFF và GeoJSON mở được trong QGIS, đúng vị trí địa lý   | Chưa ghi nhận |
| TC9    | Xem lại phân tích cũ từ lịch sử                   | Hiển thị lại đúng kết quả đã lưu                                 | Chưa ghi nhận |

### 5.10.3. Đánh giá hiệu năng

*Bảng 5.13. Thời gian xử lý theo kích thước AOI (ResNet34-UNet, GPU T4).*

| **Diện tích AOI** | **Kích thước ảnh (pixel)** | **Số tile**   | **Cắt ảnh**   | **Suy luận**  | **Phân tích tác động** | **Tổng**      |
|----------|------------|--------|-----------|-----------|-------------|----------|
| \~5 km²           | Chưa ghi nhận              | Chưa ghi nhận | Chưa ghi nhận | Chưa ghi nhận | Chưa ghi nhận          | Chưa ghi nhận |
| \~25 km²          | Chưa ghi nhận              | Chưa ghi nhận | Chưa ghi nhận | Chưa ghi nhận | Chưa ghi nhận          | Chưa ghi nhận |
| \~100 km²         | Chưa ghi nhận              | Chưa ghi nhận | Chưa ghi nhận | Chưa ghi nhận | Chưa ghi nhận          | Chưa ghi nhận |

> Thời gian suy luận tham chiếu Bảng 4.13. Thời gian truyền ảnh qua tunnel cần được đo riêng khi đánh giá toàn bộ luồng.

### 5.10.4. Giao diện ứng dụng

> Ảnh giao diện và kết quả phân tích trên bản đồ được bổ sung sau khi kiểm tra phiên bản triển khai, gồm màn hình chọn khu vực, biểu mẫu phân tích, bản đồ kết quả, bảng thống kê và trang quản trị GPU.

### 5.10.5. Đánh giá chung

-   **Phụ thuộc ảnh quang học không mây.** Hệ thống không xử lý được khu vực bị mây che, vốn thường gặp ngay sau lũ (Chương 1, mục 1.2.3).

-   **Dữ liệu phải tải trước.** Khu vực mới cần chuẩn bị ảnh, DEM và Overture trước khi phân tích được.

-   **Không tách được nước lũ với nước thường xuyên** nếu không có ảnh trước lũ.

-   **Độ sâu chỉ là ước lượng**, phụ thuộc chất lượng DEM và độ chính xác của đường biên vùng ngập.

-   **Sai số của mô hình truyền sang phân tích tác động.** Trong vùng đô thị, mô hình có xu hướng báo nhầm, chẳng hạn precision trên UrbanFlood đạt khoảng 0,72 ở ResNet34-UNet (Chương 4). Số công trình bị ảnh hưởng vì vậy có thể bị ước tính cao hơn thực tế.

-   **Một GPU node xử lý tuần tự.** Khi có nhiều yêu cầu đồng thời, các tác vụ phải chờ xử lý lần lượt trong hàng đợi.

## 5.11. Kết luận chương 5

Chương 5 trình bày thiết kế phân tích tác động ngập, từ tiếp nhận khu vực đến suy luận trên GPU và phân tích không gian. Cơ chế xử lý nền và chuyển đổi GPU dự phòng là các phần trong thiết kế. Kết quả về độ sâu và hạ tầng cần được kiểm chứng trên khu vực có ảnh và dữ liệu địa hình phù hợp.

### Tài liệu tham khảo của chương

1.  Angular — https://angular.dev

2.  nginx — https://nginx.org

3.  Cloudflare Tunnel — https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/

4.  Cloudflare Access service tokens — https://developers.cloudflare.com/cloudflare-one/identity/service-tokens/

5.  Oracle MySQL HeatWave — https://www.oracle.com/mysql/

6.  Overture Maps Foundation — https://overturemaps.org

7.  OpenStreetMap — https://www.openstreetmap.org

8.  USGS 3D Elevation Program (3DEP) — https://www.usgs.gov/3d-elevation-program

9.  Cohen, S., et al. (2018). Estimating floodwater depths from flood inundation maps and topography. *Journal of the American Water Resources Association*, 54(4), 847–858. (FwDET)

10. Planet Labs — Planet Basemaps, PlanetScope — https://www.planet.com
