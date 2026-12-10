# Đồ án tốt nghiệp — Phân đoạn vùng nước ngập từ ảnh PlanetScope (GeoAI Flood)

Kho lưu trữ báo cáo Đồ án tốt nghiệp gồm cả phiên bản **LaTeX** (biên dịch PDF chuẩn in ấn) và phiên bản **Markdown** (xem nhanh / preview trực tiếp trên GitHub, VS Code, Obsidian), dùng chung một thư mục ảnh `images/` duy nhất.

## Cài đặt môi trường biên dịch LaTeX (Oracle Linux 9 + VS Code)

Dự án đã cấu hình sẵn [.vscode/settings.json](.vscode/settings.json) cho extension **LaTeX Workshop** (hỗ trợ `pdfLaTeX`/`XeLaTeX`, SyncTeX `Ctrl + Click`, tự build khi lưu và tự dọn file rác).

```json
{
  "latex-workshop.latex.tools": [
    {
      "name": "latexmk-pdflatex",
      "command": "latexmk",
      "args": [
        "-synctex=1",
        "-interaction=nonstopmode",
        "-file-line-error",
        "-pdf",
        "-outdir=%OUTDIR%",
        "%DOC%"
      ]
    },
    {
      "name": "latexmk-xelatex",
      "command": "latexmk",
      "args": [
        "-synctex=1",
        "-interaction=nonstopmode",
        "-file-line-error",
        "-xelatex",
        "-outdir=%OUTDIR%",
        "%DOC%"
      ]
    }
  ],
  "latex-workshop.latex.recipes": [
    {
      "name": "pdfLaTeX (latexmk - mặc định, nhanh & chuẩn tiếng Việt T5)",
      "tools": [
        "latexmk-pdflatex"
      ]
    },
    {
      "name": "XeLaTeX (latexmk - font hệ thống)",
      "tools": [
        "latexmk-xelatex"
      ]
    }
  ],
  "latex-workshop.latex.recipe.default": "first",
  "latex-workshop.latex.autoBuild.run": "onSave",
  "latex-workshop.view.pdf.viewer": "tab",
  "latex-workshop.latex.autoClean.run": "onBuilt",
  "latex-workshop.latex.clean.fileTypes": [
    "*.aux",
    "*.bbl",
    "*.blg",
    "*.fdb_latexmk",
    "*.fls",
    "*.lof",
    "*.log",
    "*.lot",
    "*.out",
    "*.toc",
    "*.nav",
    "*.snm",
    "*.vrb"
  ]
}
```

### Bước 1: Cài `perl` và `fontconfig` (yêu cầu cho `tlmgr` và `latexmk`)
```bash
sudo dnf install -y perl fontconfig
```

### Bước 2: Cài TinyTeX (TeX Live gọn nhẹ, không cần `sudo`)
```bash
curl -fsSL https://yihui.org/tinytex/install-bin-unix.sh | sh
```
*(Nếu terminal chưa nhận lệnh mới, chạy `export PATH="$HOME/.local/bin:$PATH"` hoặc mở lại terminal.)*

### Bước 3: Cài các gói LaTeX cần thiết cho báo cáo
```bash
tlmgr install latexmk babel-vietnamese vntex tex-gyre pgf colortbl xcolor enumitem fancyvrb fancyhdr titlesec xurl hyperref tools float geometry amsmath mathtools iftex xetex polyglossia fontspec
```

### Bước 4: Mở VS Code và biên dịch
1. Cài extension **LaTeX Workshop** (`James-Yu.latex-workshop`).
2. Mở [main.tex](main.tex) và bấm lưu (`Ctrl + S`) hoặc chạy `latexmk -pdf main.tex` trong terminal.

---

## Mục lục các phần & chương

| Chương / Phần | LaTeX (`sections/`) | Markdown (`markdown/`) |
|---|---|---|
| Hai trang bìa (bìa ngoài có gáy + bìa phụ) | [00-phan-mo-dau/01-bia.tex](sections/00-phan-mo-dau/01-bia.tex) | — |
| Lời cảm ơn | [00-phan-mo-dau/02-loi-cam-on.tex](sections/00-phan-mo-dau/02-loi-cam-on.tex) | — |
| Nhận xét (phản biện & hướng dẫn) | [00-phan-mo-dau/03-nhan-xet.tex](sections/00-phan-mo-dau/03-nhan-xet.tex) | — |
| Mục lục & Danh mục bảng biểu | [00-phan-mo-dau/04-muc-luc.tex](sections/00-phan-mo-dau/04-muc-luc.tex) | — |
| Danh mục hình vẽ | [00-phan-mo-dau/05-danh-muc-hinh-ve.tex](sections/00-phan-mo-dau/05-danh-muc-hinh-ve.tex) | — |
| Danh mục từ viết tắt | [00-phan-mo-dau/06-tu-viet-tat.tex](sections/00-phan-mo-dau/06-tu-viet-tat.tex) | — |
| Lời nói đầu | [00-phan-mo-dau/07-loi-noi-dau.tex](sections/00-phan-mo-dau/07-loi-noi-dau.tex) | — |
| Chương 1: Tổng quan | [01-chuong-1.tex](sections/01-chuong-1.tex) | [chuong-1-tong-quan.md](markdown/chuong-1-tong-quan.md) |
| Chương 2: Cơ sở lý thuyết | [02-chuong-2.tex](sections/02-chuong-2.tex) | [chuong-2-co-so-ly-thuyet.md](markdown/chuong-2-co-so-ly-thuyet.md) |
| Chương 3: Dữ liệu và tiền xử lý | [03-chuong-3.tex](sections/03-chuong-3.tex) | [chuong-3-du-lieu-va-tien-xu-ly.md](markdown/chuong-3-du-lieu-va-tien-xu-ly.md) |
| Chương 4: Huấn luyện và thực nghiệm | [04-chuong-4.tex](sections/04-chuong-4.tex) | [chuong-4-huan-luyen-va-thuc-nghiem.md](markdown/chuong-4-huan-luyen-va-thuc-nghiem.md) |
| Chương 5: Xây dựng ứng dụng phân tích tác động ngập lụt | [05-chuong-5.tex](sections/05-chuong-5.tex) | [chuong-5-ung-dung-phan-tich-tac-dong.md](markdown/chuong-5-ung-dung-phan-tich-tac-dong.md) |
| Kết luận và hướng phát triển | [06-ket-luan.tex](sections/06-ket-luan.tex) | — |
| Tài liệu tham khảo (IEEE `[1]–[41]`) | [07-tai-lieu-tham-khao.tex](sections/07-tai-lieu-tham-khao.tex) | — |

## Cấu trúc thư mục

```text
datn-report/
├── main.tex                            # File gốc biên dịch báo cáo LaTeX
├── preamble.tex                        # Cấu hình gói, font, lề A4, header/footer, thông tin bìa, TikZ
├── main.pdf                            # Bản PDF biên dịch
├── README.md
├── .gitignore
├── .vscode/
│   └── settings.json                   # Cấu hình LaTeX Workshop (auto-build, SyncTeX, auto-clean)
├── sections/                           # Các file LaTeX con
│   ├── 00-phan-mo-dau/                 # Bìa & phần mở đầu (số trang La Mã i, ii, iii, iv...)
│   │   ├── 01-bia.tex                  # Bìa ngoài có gáy + Bìa phụ viền đôi
│   │   ├── 02-loi-cam-on.tex           # Lời cảm ơn
│   │   ├── 03-nhan-xet.tex             # Nhận xét phản biện & giảng viên hướng dẫn
│   │   ├── 04-muc-luc.tex              # Mục lục & Danh mục bảng biểu
│   │   ├── 05-danh-muc-hinh-ve.tex     # Danh mục hình vẽ
│   │   ├── 06-tu-viet-tat.tex          # Danh mục từ viết tắt
│   │   └── 07-loi-noi-dau.tex          # Lời nói đầu
│   ├── 01-chuong-1.tex                 # Nội dung chính (số trang Ả Rập từ 1)
│   ├── 02-chuong-2.tex
│   ├── 03-chuong-3.tex
│   ├── 04-chuong-4.tex
│   ├── 05-chuong-5.tex
│   ├── 06-ket-luan.tex
│   └── 07-tai-lieu-tham-khao.tex
├── markdown/                           # Bản Markdown của 5 chương (preview nhanh)
│   ├── chuong-1-tong-quan.md
│   ├── chuong-2-co-so-ly-thuyet.md
│   ├── chuong-3-du-lieu-va-tien-xu-ly.md
│   ├── chuong-4-huan-luyen-va-thuc-nghiem.md
│   └── chuong-5-ung-dung-phan-tich-tac-dong.md
└── images/                             # 35 ảnh dùng chung cho cả LaTeX và Markdown
    ├── ptit_logo_1.png                 # Logo PTIT dùng trên 2 trang bìa
    ├── chuong-1/                       # hinh-1-1.png … hinh-1-4.png (4 ảnh)
    ├── chuong-2/                       # hinh-2-1.png …, kien-truc-clay-unet-hybrid.png (6 ảnh)
    ├── chuong-3/                       # hinh-3-1.png, hinh-3-1a.png, hinh-3-1b.png … hinh-3-8.png (10 ảnh)
    └── chuong-4/                       # hinh-4-1.png … hinh-4-14.png (14 ảnh)
```

> **Quy ước đường dẫn ảnh & sơ đồ:**
> - Trong **LaTeX** (`sections/*.tex`), ảnh được tham chiếu từ gốc theo dạng `images/chuong-X/...`.
> - Trong **Markdown** (`markdown/*.md`), ảnh được tham chiếu tương đối theo dạng `../images/chuong-X/...`.
> - **Chương 5** sử dụng 8 sơ đồ kiến trúc/luồng dữ liệu: hiển thị bằng **Mermaid** trong Markdown và vẽ vector trực tiếp bằng **TikZ** trong LaTeX.

## Biên dịch LaTeX

### 1. Trên Overleaf (khuyên dùng)
1. Đồng bộ trực tiếp repo này với Overleaf (hoặc nén `main.tex`, `preamble.tex`, `sections/`, `images/` thành `.zip`).
2. Đặt **Main document** là `main.tex`.
3. Biên dịch bằng **pdfLaTeX** (mặc định của Overleaf), **XeLaTeX** hoặc **LuaLaTeX** đều tương thích.

### 2. Trên máy cục bộ (TeX Live / MiKTeX)
```bash
pdflatex main.tex
pdflatex main.tex
```
*(hoặc dùng `latexmk -pdf main.tex` / `latexmk -xelatex main.tex`)*

> Để bật mục lục, danh mục hình ảnh và danh mục bảng biểu tự động, bỏ dấu `%` ở phần đầu file `main.tex` rồi biên dịch 2 lần.

## Thông số trình bày LaTeX

- **Khổ giấy & lề:** A4 (`21,0 × 29,7 cm`), lề trên/dưới/trái/phải `2,54 cm`, số trang đặt giữa chân trang.
- **Font & giãn dòng:** Times New Roman (`TeX Gyre Termes` khi dùng `pdfLaTeX`, tự nhận `Times New Roman` khi dùng `XeLaTeX`/`LuaLaTeX`), cỡ chữ chính `12 pt`, giãn dòng `1,15`, giãn đoạn `7 pt`.
- **Bảng & hình:** Bảng dùng `longtable` tự ngắt trang và lặp dòng tiêu đề; hình đặt cố định `[H]` kèm chú thích `11 pt` in nghiêng; công thức viết bằng LaTeX chuẩn (tương thích cả KaTeX/MathJax trong Markdown).
