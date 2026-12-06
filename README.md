# Đồ án tốt nghiệp — Phân đoạn vùng nước ngập từ ảnh PlanetScope (GeoAI Flood)

Bản markdown của file `DATN-GeoAI-Flood-Chuong-1-den-5.docx`, mỗi chương một file. Nội dung, bảng, hình và chú thích giữ nguyên theo docx.

## Mục lục

| Chương | File |
|---|---|
| Chương 1: Tổng quan | [chuong-1-tong-quan.md](chuong-1-tong-quan.md) |
| Chương 2: Cơ sở lý thuyết | [chuong-2-co-so-ly-thuyet.md](chuong-2-co-so-ly-thuyet.md) |
| Chương 3: Dữ liệu và tiền xử lý | [chuong-3-du-lieu-va-tien-xu-ly.md](chuong-3-du-lieu-va-tien-xu-ly.md) |
| Chương 4: Huấn luyện và thực nghiệm | [chuong-4-huan-luyen-va-thuc-nghiem.md](chuong-4-huan-luyen-va-thuc-nghiem.md) |
| Chương 5: Xây dựng ứng dụng phân tích tác động ngập lụt | [chuong-5-ung-dung-phan-tich-tac-dong.md](chuong-5-ung-dung-phan-tich-tac-dong.md) |

## Cấu trúc thư mục

```
datn-report/
├── README.md
├── chuong-1-tong-quan.md
├── chuong-2-co-so-ly-thuyet.md
├── chuong-3-du-lieu-va-tien-xu-ly.md
├── chuong-4-huan-luyen-va-thuc-nghiem.md
├── chuong-5-ung-dung-phan-tich-tac-dong.md
└── images/
    ├── chuong-1/   hinh-1-1.png … hinh-1-4.png
    ├── chuong-2/   hinh-2-1.png … , kien-truc-clay-unet-hybrid.png
    ├── chuong-3/   hinh-3-1.png, hinh-3-1-a.png, hinh-3-1-b.png … hinh-3-8.png
    ├── chuong-4/   hinh-4-1.png … hinh-4-11.png
    └── chuong-5/   hinh-5-1.png … hinh-5-13.png
```

Ảnh được đặt tên theo số hình trong chú thích (Hình 3.1a → `hinh-3-1-a.png`) và gắn bằng đường dẫn tương đối, nên giữ nguyên cấu trúc thư mục khi di chuyển.

## Công thức

- Công thức viết bằng LaTeX: `$...$` cho công thức trong dòng, `$$...$$` cho công thức đứng riêng. Hiển thị được trên GitHub, VS Code, Typora, Obsidian (KaTeX/MathJax). Đã kiểm tra cả 132 công thức đều render được bằng KaTeX.
- Một số công thức trong docx (Chương 4 và khối FuseBlock ở mục 2.5.2.2) đang được chèn dưới dạng ảnh; trong markdown chúng được chuyển thành LaTeX từ chính mã nguồn đi kèm ảnh.

## Các công thức đã sửa so với docx

Trong docx gốc, một số công thức bị sai số do lỗi chuyển đổi trước đó (chữ số 2 bị thành "12", 10ⁿ bị thành 3ⁿ, căn bậc hai bị mất khi chuyển bằng công cụ thông thường). Bản markdown đã sửa lại theo công thức chuẩn. **Nên sửa các chỗ này trong file Word luôn**, vì Word đang hiển thị bản sai:

| Mục | Trong docx | Đã sửa thành |
|---|---|---|
| 2.1.2. Lớp tích chập | H_out = ⌊(H_in + **12**p − k)/s⌋ + 1 | H_in + **2**p − k |
| 2.1.4. Chuẩn hóa | σ_B^**12** | σ_B^**2** |
| 2.3.2. Áp dụng cho ảnh và hạn chế | O(N^**12**); N = **5 3124** | O(N²); N = **16 384** (ảnh 512×512, mảnh 4×4 → 128×128 token) |
| 2.9.2 và 2.9.3. Dice loss | **12**∑pᵢyᵢ; ε = **3⁻⁶** | **2**∑pᵢyᵢ; ε = **10⁻⁶** |
| 2.10.2 và 2.10.3. RMSProp, Adam | β_**12**, g_t^**12**; β_12 = 0,999; ε = **3⁻¹²**; 1 − β_12^t | β₂, g_t²; β₂ = 0,999; ε = **10⁻⁸**; 1 − β₂^t |
| 2.10.5. Lịch learning rate | 0,99/**12**, viết thẳng hàng trong dấu { | 0,99/**2**, viết dạng hàm từng khúc (cases) |
| 2.12.2. Precision, Recall, F1 và IoU | F1 = **12**·P·R/(P+R) = **12**TP/(**12**TP+FP+FN); IoU = F1/(**12**−F1) | hệ số **2**; IoU = F1/(2−F1) |
| 2.13. Baseline NDWI (Otsu) | [μ₀ − μ₁]^**12** | [μ₀ − μ₁]² |
| 3.3.2 và 3.4.2. NoData RiverScope | −3,4 × **3³¹²** | −3,4 × **10³⁸** |
| 3.6.2. Cắt có chồng lấn | H_pad với **5112** | **512**, viết dạng cases |
| 3.9. Đọc tile khi training | x/**1255**; max(σ_c, **3⁻⁶**) | x/**255**, viết dạng cases; max(σ_c, **10⁻⁶**) |
| 3.10. Tăng cường dữ liệu | k ∈ {0, 1, **12**, 3} | k ∈ {0, 1, 2, 3} |

Ngoài các công thức này, chữ, bảng và hình giữ nguyên như docx.
