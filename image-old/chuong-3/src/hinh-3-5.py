"""Vẽ Hình: phân bố tile train theo nguồn trước/sau WeightedRandomSampler."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1]
plt.rcParams["font.family"] = "DejaVu Sans"

names = ["FloodPlanet", "UrbanFlood", "RiverScope"]
tiles = [2415, 1755, 696]
colors = ["#2B6CB0", "#2F9E6B", "#9B5DB8"]
total = sum(tiles)
per_src = total / 3

ink, muted = "#1F2933", "#52606D"


def vn(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), dpi=200)
panels = [
    ("Trước khi cân bằng", "lấy mẫu đều theo tile", tiles,
     [f"{vn(t / total * 100)}%\n{t} tile" for t in tiles],
     f"{total}\ntile train"),
    ("Sau khi cân bằng", "dùng WeightedRandomSampler", [per_src] * 3,
     [f"≈ {vn(100 / 3)}%\n≈ {round(per_src)} mẫu" for _ in tiles],
     f"{total}\nmẫu / epoch"),
]

for ax, (title, sub, vals, labels, center) in zip(axes, panels):
    wedges, _ = ax.pie(
        vals, colors=colors, startangle=90, counterclock=False,
        wedgeprops=dict(width=0.42, edgecolor="white", linewidth=2.5),
    )
    for w, lab in zip(wedges, labels):
        import math
        ang = math.radians((w.theta1 + w.theta2) / 2)
        r = 1.1
        c, s_ = math.cos(ang), math.sin(ang)
        ha = "left" if c > 0.15 else "right" if c < -0.15 else "center"
        va = "center" if ha != "center" else ("bottom" if s_ > 0 else "top")
        ax.text(r * c, r * s_, lab, ha=ha, va=va,
                fontsize=12, color=ink, linespacing=1.3)
    ax.text(0, 0, center, ha="center", va="center", fontsize=12, color=ink, linespacing=1.3)
    ax.text(0, 1.72, title, ha="center", va="center", fontsize=15, color=ink, fontweight="bold")
    ax.text(0, 1.50, sub, ha="center", va="center", fontsize=11.5, color=muted)
    ax.set_xlim(-1.55, 1.55); ax.set_ylim(-1.5, 1.85)
    ax.set_aspect("equal")

handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
fig.legend(handles, [f"{n} ({t} tile train)" for n, t in zip(names, tiles)],
           loc="lower center", ncol=3, frameon=False, fontsize=12,
           handlelength=1.2, handleheight=1.2, columnspacing=2.2)
fig.subplots_adjust(left=0.02, right=0.98, top=0.99, bottom=0.1, wspace=0.08)
fig.savefig(out, facecolor="white")
print("saved", out)
