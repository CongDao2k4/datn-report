# Bản LaTeX — Đồ án tốt nghiệp GeoAI Flood

Phiên bản LaTeX biên soạn theo đúng cấu trúc, nội dung và thông số căn chỉnh của file `DATN-GeoAI-Flood-Chuong-1-den-5 (1).docx`.

## Thông số trình bày (khớp file `.docx`)

- **Khổ giấy & lề:** A4 (`21,0 × 29,7 cm`), lề trên/dưới/trái/phải đều `2,54 cm` (`1 inch`), số trang đặt giữa chân trang (`footskip = 1,25 cm`).
- **Kiểu chữ & cỡ chữ:** Times New Roman (`TeX Gyre Termes` khi dùng `pdfLaTeX`, tự nhận `Times New Roman` hoặc `TeX Gyre Termes` khi dùng `XeLaTeX`/`LuaLaTeX`), nội dung chính `12 pt`, căn đều hai bên, giãn dòng `1,15`, không thụt đầu dòng, giãn đoạn `7–8 pt`.
- **Cấp tiêu đề:**
  - Tiêu đề chương / mục lớn: `16 pt`, in đậm, căn giữa, ngắt trang mới (`\chaptertitle`).
  - Mục cấp 2 (`1.1.`, `2.13.`...): `13,5 pt`, in đậm (`\secHtwo`).
  - Mục cấp 3 (`1.2.1.`...): `12,5 pt`, in đậm (`\secHthree`).
  - Mục cấp 4 (`2.5.1.1.`...): `12 pt`, in đậm nghiêng (`\secHfour`).
- **Bảng & Hình:** Bảng dùng `longtable` vừa khít chiều rộng trang, lặp dòng tiêu đề khi sang trang, nền tiêu đề `#D9D9D9` / `#F2F2F2`, chú thích `11 pt` in nghiêng phía trên bảng; hình đặt cố định `[H]` kèm chú thích `11 pt` in nghiêng phía dưới.
- **Công thức toán:** Toàn bộ 124 công thức OMML và 42 công thức dạng ảnh trong `.docx` đã được chuyển sang LaTeX chuẩn (đồng thời khắc phục các lỗi sai chữ số do xuất Word trước đó như `12p → 2p`, `3^{-6} → 10^{-6}`, `5112 → 512`, `x/1255 → x/255`).
- **Tài liệu tham khảo:** Chuẩn IEEE `[1]–[32]`, thụt lề treo `28 pt`, tự động ngắt dòng URL.

## Cấu trúc thư mục

```text
latex/
├── main.tex                          # File gốc biên dịch
├── preamble.tex                      # Khai báo gói, font, lề, style tiêu đề/bảng/hình
├── README.md
├── sections/
│   ├── 00-tu-viet-tat.tex            # DANH MỤC TỪ VIẾT TẮT
│   ├── 01-chuong-1.tex               # CHƯƠNG 1: TỔNG QUAN
│   ├── 02-chuong-2.tex               # CHƯƠNG 2: CƠ SỞ LÝ THUYẾT
│   ├── 03-chuong-3.tex               # CHƯƠNG 3: DỮ LIỆU VÀ TIỀN XỬ LÝ
│   ├── 04-chuong-4.tex               # CHƯƠNG 4: HUẤN LUYỆN VÀ THỰC NGHIỆM
│   ├── 05-chuong-5.tex               # CHƯƠNG 5: XÂY DỰNG ỨNG DỤNG
│   ├── 06-ket-luan.tex               # KẾT LUẬN & HƯỚNG PHÁT TRIỂN
│   └── 07-tai-lieu-tham-khao.tex     # TÀI LIỆU THAM KHẢO
└── images/
    ├── chuong-1/ ... chuong-5/       # 47 hình trích trực tiếp từ file .docx
```

## Cách biên dịch

### 1. Trên Overleaf (khuyên dùng)
1. Nén thư mục `latex/` thành file `.zip` (hoặc đồng bộ trực tiếp repo GitHub với Overleaf).
2. Đặt **Main document** là `main.tex`.
3. Biên dịch trực tiếp bằng **pdfLaTeX** (mặc định của Overleaf) — hoặc chọn **XeLaTeX** / **LuaLaTeX** đều tương thích.

### 2. Trên máy cục bộ (TeX Live / MiKTeX)
```bash
cd latex
pdflatex main.tex
pdflatex main.tex
```
*(hoặc dùng `latexmk -pdf main.tex` / `latexmk -xelatex main.tex`)*

> **Ghi chú:** Khi ghép thêm trang bìa, lời cảm ơn và muốn sinh tự động Mục lục / Danh mục hình ảnh / Danh mục bảng biểu, chỉ cần bỏ dấu `%` ở phần đầu file `main.tex` và biên dịch 2 lần.
