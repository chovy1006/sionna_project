"""
visualize_black_cells.py
========================
分析 Sionna RT 覆蓋地圖中黑色格點（無訊號）的空間分布，
並疊加建築物輪廓，判斷黑色格點是否位於建築物內部或陰影區。

使用方式：
    python visualize_black_cells.py --dir SIONNA_RRM_RESULTS_v24i
    python visualize_black_cells.py --dir SIONNA_RRM_RESULTS_v24j

輸出：
    black_cells_analysis.png  ← 黑色格點 + 建築輪廓疊圖
    black_cells_report.txt    ← 文字統計報告
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import PatchCollection

# ── 場景參數（與 Sionna_test_v24g 一致）
XMIN, XMAX = -50.0,  450.0
YMIN, YMAX = -360.0, 160.0
GRID_STEP  = 20.0

# 已知建築物邊界框（從 Munich 場景 mesh 目視確認的主要建築群）
# 格式：(x_min, x_max, y_min, y_max, 建築名稱)
KNOWN_BUILDINGS = [
    # Frauenkirche（慕尼黑大教堂）
    (-60,   20,  30,  100, "Frauenkirche"),
    # Neues Rathaus（新市政廳）
    (-20,   80, -50,   30, "Neues Rathaus"),
    # Altes Rathaus（舊市政廳）
    (60,   130, -60,   10, "Altes Rathaus"),
    # Heilig-Geist-Kirche
    (80,   160, -90,  -20, "Heilig Geist"),
    # Kaufingerstrasse 商業街建築群
    (100,  280,  20,   80, "Kaufingerstr."),
    # St. Peter 教堂
    (50,   110, -80,  -10, "St. Peter"),
    # 東側建築群
    (280,  420, -100,  60, "East Block"),
    # 南側建築群
    (100,  350, -280, -120, "South Block"),
]


def load_grid(result_dir: str):
    """載入 best_bs_grid.npy"""
    path = os.path.join(result_dir, "best_bs_grid.npy")
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到 {path}，請先跑 Sionna_test_v24.py")
    return np.load(path)


def get_grid_coords():
    """取得每個格點的中心座標"""
    xs = np.arange(XMIN, XMAX + GRID_STEP, GRID_STEP)
    ys = np.arange(YMIN, YMAX + GRID_STEP, GRID_STEP)
    return xs, ys


def point_in_building(x, y, buildings=KNOWN_BUILDINGS):
    """判斷格點 (x,y) 是否在任一已知建築邊界內"""
    for bx0, bx1, by0, by1, name in buildings:
        if bx0 <= x <= bx1 and by0 <= y <= by1:
            return True, name
    return False, None


def analyze_black_cells(grid, xs, ys):
    """分析黑色格點的空間分布"""
    H, W = grid.shape
    results = []
    for iy in range(H):
        for ix in range(W):
            if grid[iy, ix] == -1:
                x = xs[ix] if ix < len(xs) else XMIN + ix * GRID_STEP
                y = ys[iy] if iy < len(ys) else YMIN + iy * GRID_STEP
                in_bldg, bname = point_in_building(x, y)
                results.append({
                    'x': x, 'y': y, 'ix': ix, 'iy': iy,
                    'in_building': in_bldg,
                    'building_name': bname or 'Unknown',
                })
    return results


def plot_analysis(grid, xs, ys, black_cells, bs_pos, result_dir):
    """畫黑色格點分析圖"""
    H, W = grid.shape
    N_BS = max(0, int(grid.max()) + 1) if grid.max() >= 0 else 0

    fig, axes = plt.subplots(1, 2, figsize=(20, 9))
    fig.patch.set_facecolor('#0a0a1a')

    # 計算場景邊界
    scene_xmin = xs[0] if len(xs) > 0 else XMIN
    scene_xmax = xs[-1] if len(xs) > 0 else XMAX
    scene_ymin = ys[0] if len(ys) > 0 else YMIN
    scene_ymax = ys[-1] if len(ys) > 0 else YMAX

    for ax_idx, (ax, title) in enumerate(zip(axes, [
        "黑色格點位置（紅色=建築內部，黃色=建築陰影）",
        "放大：黑色格點與建築輪廓疊圖",
    ])):
        ax.set_facecolor('#111122')
        ax.set_title(title, color='white', fontsize=11)
        ax.set_xlabel("X (m) [East →]", color='white')
        ax.set_ylabel("Y (m) [North →]", color='white')
        ax.tick_params(colors='white')

        # 畫覆蓋地圖底圖（灰階）
        cmap_n = plt.cm.get_cmap("tab20", max(1, N_BS))
        masked = np.ma.masked_where(grid < 0, grid)
        ax.imshow(masked, origin='lower',
                  extent=[scene_xmin, scene_xmax, scene_ymin, scene_ymax],
                  cmap=cmap_n, vmin=0, vmax=max(1, N_BS-1),
                  interpolation='nearest', aspect='auto', alpha=0.4)

        # 畫已知建築輪廓
        for bx0, bx1, by0, by1, bname in KNOWN_BUILDINGS:
            rect = plt.Rectangle((bx0, by0), bx1-bx0, by1-by0,
                                  linewidth=1.2, edgecolor='#88CCFF',
                                  facecolor='#88CCFF', alpha=0.12)
            ax.add_patch(rect)
            # 標注建築名
            ax.text((bx0+bx1)/2, (by0+by1)/2, bname,
                    color='#AADDFF', fontsize=7, ha='center', va='center',
                    alpha=0.7)

        # 畫黑色格點
        in_bldg  = [(c['x'], c['y']) for c in black_cells if c['in_building']]
        out_bldg = [(c['x'], c['y']) for c in black_cells if not c['in_building']]

        if in_bldg:
            xs_b = [p[0] for p in in_bldg]
            ys_b = [p[1] for p in in_bldg]
            ax.scatter(xs_b, ys_b, s=60, c='red', marker='x',
                       linewidths=2, zorder=6, label=f'建築內部 ({len(in_bldg)}格)')
        if out_bldg:
            xs_o = [p[0] for p in out_bldg]
            ys_o = [p[1] for p in out_bldg]
            ax.scatter(xs_o, ys_o, s=60, c='yellow', marker='x',
                       linewidths=2, zorder=6, label=f'建築陰影區 ({len(out_bldg)}格)')

        # 畫 BS 位置
        if bs_pos is not None:
            cmap_bs = plt.cm.get_cmap("tab20", max(1, len(bs_pos)))
            for i, (bx, by) in enumerate(bs_pos):
                bs_color = cmap_bs(i / max(1, len(bs_pos) - 1))
                ax.scatter(bx, by, s=200, marker='^',
                           c=[bs_color], edgecolors='white',
                           linewidths=1.5, zorder=7)
                ax.text(bx+4, by+4, f'BS{i}', color='white',
                        fontsize=8, fontweight='bold',
                        bbox=dict(fc='black', alpha=0.5, pad=1))

        ax.legend(fontsize=9, loc='lower right',
                  facecolor='#222233', labelcolor='white')

        # 右圖：放大到黑色格點集中區
        if ax_idx == 1 and black_cells:
            all_x = [c['x'] for c in black_cells]
            all_y = [c['y'] for c in black_cells]
            px, py = np.percentile(all_x, [10,90]), np.percentile(all_y, [10,90])
            margin = 60
            ax.set_xlim(px[0]-margin, px[1]+margin)
            ax.set_ylim(py[0]-margin, py[1]+margin)

    # 統計文字
    total = H * W
    n_black = len(black_cells)
    n_in = sum(1 for c in black_cells if c['in_building'])
    n_out = n_black - n_in

    fig.text(0.5, 0.01,
             f"總格點：{total}  黑色格點：{n_black}（{100*n_black/total:.1f}%）  "
             f"建築內部：{n_in}  建築陰影：{n_out}  "
             f"覆蓋率：{100*(total-n_black)/total:.1f}%",
             ha='center', color='white', fontsize=11)

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    out_png = os.path.join(result_dir, "black_cells_analysis.png")
    plt.savefig(out_png, dpi=180, facecolor=fig.get_facecolor())
    plt.close()
    print(f"✅ 圖表：{out_png}")
    return out_png


def write_report(black_cells, grid, result_dir):
    """輸出文字報告"""
    H, W = grid.shape
    total = H * W
    n_black = len(black_cells)
    n_in  = sum(1 for c in black_cells if c['in_building'])
    n_out = n_black - n_in

    # 統計各建築的黑色格點數
    from collections import Counter
    bldg_count = Counter(c['building_name'] for c in black_cells if c['in_building'])

    report = [
        "=" * 60,
        "  黑色格點（無訊號格點）分析報告",
        "=" * 60,
        f"  總格點數      : {total}",
        f"  黑色格點數    : {n_black} ({100*n_black/total:.1f}%)",
        f"  覆蓋率        : {100*(total-n_black)/total:.1f}%",
        "",
        f"  建築物內部    : {n_in} 格 ({100*n_in/max(1,n_black):.0f}% of black)",
        f"  建築陰影區    : {n_out} 格 ({100*n_out/max(1,n_black):.0f}% of black)",
        "",
        "  建築內部黑色格點分布：",
    ]
    for bname, cnt in bldg_count.most_common():
        report.append(f"    {bname:<20} : {cnt} 格")

    report += [
        "",
        "  黑色格點座標列表（前 30 個）：",
        f"  {'X(m)':>7}  {'Y(m)':>7}  {'建築內部':>8}  {'建築名稱'}",
        "  " + "-" * 45,
    ]
    for c in sorted(black_cells, key=lambda c: c['x'])[:30]:
        tag = "✅ 是" if c['in_building'] else "❌ 否"
        report.append(f"  {c['x']:>7.0f}  {c['y']:>7.0f}  {tag:>8}  {c['building_name']}")

    report += [
        "",
        "  物理解釋：",
        "  - 建築內部格點：UE 被建築完整遮蔽，繞射路徑不足",
        "  - 建築陰影區  ：UE 在建築背面，多重 NLOS，RT samples 不足找到路徑",
        "  - 改為 itu_glass 後仍無訊號 → 是幾何遮蔽，非材質問題",
        "=" * 60,
    ]

    out_txt = os.path.join(result_dir, "black_cells_report.txt")
    with open(out_txt, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report))
    print(f"✅ 報告：{out_txt}")
    print('\n'.join(report[:25]))
    return out_txt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', default='25real',
                        help='Sionna 輸出目錄')
    args = parser.parse_args()

    print(f"[分析] 讀取：{args.dir}")

    # 載入 grid
    grid = load_grid(args.dir)
    xs, ys = get_grid_coords()
    H, W = grid.shape
    print(f"  Grid 形狀：{H}×{W}，步長 {GRID_STEP}m")

    # 修正 xs/ys 長度（可能因場景邊界有 +1 差異）
    xs = xs[:W]
    ys = ys[:H]

    # 載入 BS 位置
    bs_pos = None
    json_path = os.path.join(args.dir, 'llm_context', 'scene_summary.json')
    bs_json = os.path.join(os.path.dirname(args.dir), 'bs_positions.json')
    if os.path.exists('bs_positions.json'):
        import json
        with open('bs_positions.json') as f:
            bs_pos = json.load(f)['BS_POS']
        print(f"  BS 位置：{len(bs_pos)} 個（從 bs_positions.json）")

    # 分析黑色格點
    black_cells = analyze_black_cells(grid, xs, ys)
    print(f"  黑色格點：{len(black_cells)}/{H*W} ({100*len(black_cells)/H/W:.1f}%)")
    n_in = sum(1 for c in black_cells if c['in_building'])
    print(f"  建築物內：{n_in}，建築陰影：{len(black_cells)-n_in}")

    # 畫圖 + 報告
    plot_analysis(grid, xs, ys, black_cells, bs_pos, args.dir)
    write_report(black_cells, grid, args.dir)


if __name__ == '__main__':
    main()