"""Hình 2.3. Biến ảnh thành chuỗi token trong ViT (patch -> flatten -> token).

Chạy:  python hinh-2-3.py <đường_dẫn_png_đầu_ra>
Mặc định ghi ra images/chuong-2/hinh-2-3.png (tính từ thư mục gốc repo).
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.path import Path as MPath

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["mathtext.fontset"] = "stix"

FS = 10.5      # cỡ chữ chính
FS_S = 7.5     # cỡ chữ nhỏ (nhãn t_i, p_i, số patch)

WATER, LAND, URBAN = "#7ea6dc", "#93b97c", "#b9b9b9"
TOKEN = "#f7c993"
RED = "#b22222"
EDGE = "#555555"

X0, X1, Y0, Y1 = -0.8, 16.0, -9.0, 1.0
UNIT = 0.45  # inch / đơn vị toạ độ
fig = plt.figure(figsize=((X1 - X0) * UNIT, (Y1 - Y0) * UNIT))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(X0, X1)
ax.set_ylim(Y0, Y1)
ax.set_aspect("equal")
ax.axis("off")


def rect(x, y, w, h, fc, ec="none", lw=1.0, z=1, **kw):
    """Hình chữ nhật với (x, y) là góc TRÊN-TRÁI, h > 0 kéo xuống dưới."""
    ax.add_patch(Rectangle((x, y - h), w, h, facecolor=fc, edgecolor=ec, lw=lw, zorder=z, **kw))


def hlines(x, y_top, w, h, step, color="#00000055", lw=0.4, z=2):
    n = int(round(h / step))
    for k in range(1, n):
        yy = y_top - k * step
        ax.plot([x, x + w], [yy, yy], color=color, lw=lw, zorder=z)


def arrow(p, q, color="#333333", lw=1.4, z=3, **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, color=color, lw=lw, zorder=z, **kw))


def num(x, y, s):
    ax.add_patch(Circle((x, y), 0.22, facecolor="white", edgecolor="#333333", lw=1.1, zorder=6))
    ax.text(x, y, s, ha="center", va="center", fontsize=FS_S + 0.5, fontweight="bold", zorder=7)


def text(x, y, s, **kw):
    kw.setdefault("fontsize", FS)
    ax.text(x, y, s, **kw)


# ======================= Hàng 1: từ ảnh đến token =======================
# (1) Ảnh chia lưới 4x4 patch (minh hoạ cho lưới 32x32)
CS = 0.9
GRID = [
    [LAND, LAND, URBAN, URBAN],
    [WATER, WATER, LAND, URBAN],
    [WATER, WATER, WATER, LAND],
    [WATER, WATER, LAND, LAND],
]
for r, row in enumerate(GRID):
    for c, col in enumerate(row):
        rect(c * CS, -r * CS, CS, CS, col, ec="white", lw=2.5)
        text(c * CS + CS / 2, -r * CS - CS / 2, str(r * 4 + c + 1), fontsize=FS_S + 0.5,
             ha="center", va="center", color="#222222", zorder=3)
rect(0, 0, 4 * CS, 4 * CS, "none", ec="#666666", lw=1, z=4)
rect(CS, -CS, CS, CS, "none", ec=RED, lw=2.8, z=5)  # patch số 6
text(2 * CS, 0.12, "Ảnh đầu vào 256×256×4", ha="center", va="bottom", fontweight="bold")
text(2 * CS, -4 * CS - 0.12, "Lưới 32×32 = 1024 patch\n(hình vẽ minh hoạ 4×4)", ha="center", va="top")
num(-0.38, 0.3, "1")

# (2) Phóng to một patch: 8x8 pixel x 4 kênh
ZX, ZY, ZS = 5.1, -0.6, 1.6
for k, shade, name in [(3, "#d6e3f6", "NIR"), (2, "#bcd1ef", "R"), (1, "#a2bfe8", "G"), (0, "#86abe0", "B")]:
    rect(ZX + k * 0.18, ZY + k * 0.18, ZS, ZS, shade, ec="#777777", lw=0.8, z=2 + (3 - k))
    if k > 0:
        text(ZX + k * 0.18 + ZS + 0.04, ZY + k * 0.18 - 0.02, name, fontsize=FS_S - 1,
             ha="left", va="top", color="#555555")
for k in range(1, 8):  # lưới 8x8 pixel trên lớp trước cùng
    ax.plot([ZX + k * 0.2] * 2, [ZY, ZY - ZS], color="#00000040", lw=0.5, zorder=6)
    ax.plot([ZX, ZX + ZS], [ZY - k * 0.2] * 2, color="#00000040", lw=0.5, zorder=6)
rect(ZX, ZY, ZS, ZS, "none", ec=RED, lw=2.2, z=7)
text(ZX + 0.1, ZY - 0.1, "B", fontsize=FS_S - 1, ha="left", va="top", color="#222222", zorder=8)
ax.plot([2 * CS, ZX], [-CS, ZY], ls="--", color=RED, lw=1, alpha=0.7, zorder=1)
ax.plot([2 * CS, ZX], [-2 * CS, ZY - ZS], ls="--", color=RED, lw=1, alpha=0.7, zorder=1)
cx = ZX + 0.8 + 0.27
text(cx, ZY - ZS - 0.15, "Patch số 6", ha="center", va="top", fontweight="bold")
text(cx, ZY - ZS - 0.6, "8×8 pixel × 4 kênh\n(B, G, R, NIR)", ha="center", va="top")
num(ZX - 0.3, ZY + 0.85, "2")

# (3) Duỗi phẳng thành vector 256 giá trị
VX = 8.9
rect(VX, 0, 0.38, 3.6, "#9dbbe6", ec=EDGE, lw=1)
hlines(VX, 0, 0.38, 3.6, 0.15)
arrow((ZX + ZS + 0.75, ZY - 0.8), (VX - 0.1, ZY - 0.8))
text((ZX + ZS + 0.75 + VX - 0.1) / 2, ZY - 0.68, "flatten", ha="center", va="bottom", style="italic")
text(VX + 0.5, -1.8, "vector\n256 giá trị\n(8·8·4)", ha="left", va="center")
num(VX + 0.19, 0.32, "3")

# (4) Chiếu tuyến tính thành token 1024 chiều
TX = 13.7
rect(TX, 0.2, 0.38, 4.0, TOKEN, ec=EDGE, lw=1)
hlines(TX, 0.2, 0.38, 4.0, 0.1, color="#00000030")
arrow((VX + 2.05, -1.8), (TX - 0.1, -1.8))
mid = (VX + 2.05 + TX - 0.1) / 2
text(mid, -1.68, "chiếu tuyến tính", ha="center", va="bottom")
text(mid, -1.92, r"$\times\, W_E$", ha="center", va="top")
text(TX + 0.5, -1.45, "token", ha="left", va="center", fontweight="bold")
text(TX + 0.5, -2.05, "1024\nchiều", ha="left", va="center")
num(TX + 0.19, 0.52, "4")

# ============== Hàng 2: chuỗi token đưa vào Transformer ==============
RY = -6.6
ORDER = [c for row in GRID for c in row]
for i, col in enumerate(ORDER, start=1):
    x = (i - 1) * 0.6
    rect(x, RY + 0.6, 0.4, 1.2, TOKEN, ec=col, lw=2.4)  # viền cùng màu patch gốc
    text(x + 0.2, RY - 0.82, rf"$t_{{{i}}}$", fontsize=FS_S, ha="center", va="center")
    text(x + 0.2, RY - 1.25, rf"$+p_{{{i}}}$", fontsize=FS_S - 0.5, ha="center", va="center", color="#555555")
rect(5 * 0.6 - 0.07, RY + 0.67, 0.54, 1.34, "none", ec=RED, lw=2.4, z=5)
text(-0.4, RY - 1.6, r"Chuỗi token $t_1, t_2, \ldots$ xếp theo thứ tự đọc (trái → phải, trên → dưới);",
     ha="left", va="top")
text(-0.4, RY - 2.05, r"$p_i$: position embedding, cho biết vị trí của patch $i$ trên ảnh.",
     ha="left", va="top", color="#555555")

# Khối Transformer
BX, BW, BH = 12.9, 3.9, 1.5
ax.add_patch(FancyBboxPatch((BX - BW / 2, RY - BH / 2), BW, BH, boxstyle="round,pad=0,rounding_size=0.12",
                            facecolor="#e6edf9", edgecolor="#555555", lw=1.1, zorder=2))
text(BX, RY + 0.38, "Các khối Transformer", ha="center", va="center", fontweight="bold", zorder=3)
text(BX, RY - 0.2, "(self-attention: mỗi token\n“nhìn” mọi token khác)", ha="center", va="center", zorder=3)
arrow((16 * 0.6, RY), (BX - BW / 2, RY))
arrow((BX, RY - BH / 2), (BX, RY - BH / 2 - 0.6))
text(BX, RY - BH / 2 - 0.7, "1024 token đặc trưng", ha="center", va="top")

# Nối token ở hàng 1 xuống vị trí t6 trong chuỗi
curve = MPath([(TX + 0.19, -3.9), (TX, -5.0), (3.2, -4.6), (3.2, RY + 0.75)],
              [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4])
ax.add_patch(FancyArrowPatch(path=curve, arrowstyle="-|>", mutation_scale=13, color=RED,
                             lw=1.3, ls="--", zorder=4))

out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("images/chuong-2/hinh-2-3.png")
fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.05)
print("saved", out)
