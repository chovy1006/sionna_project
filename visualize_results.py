"""
visualize_results.py
====================
從已儲存的 Sionna RT 輸出資料重新生成所有視覺化圖表，
不需要重跑 RT 計算。

可生成：
  1. best_bs_region_pathgain.png  — best-BS 彩色覆蓋圖（重生成）
  2. path_gain_heatmap.png        — 連續 path gain 熱力圖
  3. coverage_overlay_flat.png    — 熱力圖 + BS 位置（無 3D 場景底圖）
  4. per_ue_snr_box.png           — 每個 BS 的 UE SNR 分布箱型圖
  5. coverage_comparison.png      — 多個版本覆蓋率比較（若有多個結果目錄）

使用方式：
    python visualize_results.py --dir SIONNA_RRM_RESULTS_v25

    # 比較多個版本
    python visualize_results.py --dir SIONNA_RRM_RESULTS_v25 SIONNA_RRM_RESULTS_v24i
"""

import argparse
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from matplotlib.cm import get_cmap

# ── 場景參數（與主程式一致）
SCENE_XMIN, SCENE_XMAX = -50.0, 450.0
SCENE_YMIN, SCENE_YMAX = -360.0, 160.0
GRID_STEP = 20.0

TX_POWER_DBM    = 38.0
NOISE_FLOOR_DBM = -94.0


def safe_cmap(name, n=None):
    """相容 matplotlib 3.7 前後的 colormap 取法"""
    try:
        cm = plt.colormaps[name]
    except (AttributeError, KeyError):
        cm = plt.cm.get_cmap(name)
    return cm if n is None else cm.resampled(n)


def load_data(result_dir):
    """載入結果目錄中的所有 npy/json 資料"""
    d = {}
    d["dir"] = result_dir

    # Grid
    grid_path = os.path.join(result_dir, "best_bs_grid.npy")
    pg_db_path = os.path.join(result_dir, "best_bs_grid_pg_db.npy")
    pg_lin_path = os.path.join(result_dir, "best_pg_grid.npy")

    if os.path.exists(grid_path):
        d["grid"] = np.load(grid_path)
    else:
        raise FileNotFoundError(f"best_bs_grid.npy not found in {result_dir}")

    if os.path.exists(pg_db_path):
        d["pg_db"] = np.load(pg_db_path)
    elif os.path.exists(pg_lin_path):
        pg_lin = np.load(pg_lin_path)
        d["pg_db"] = np.where(pg_lin > 0, 10*np.log10(pg_lin+1e-40), np.nan)
    else:
        d["pg_db"] = None

    # Per-UE path gain
    ue_pg_path = os.path.join(result_dir, "per_ue_pathgain.csv")
    ue_state_path = os.path.join(result_dir, "ue_state_table.csv")
    d["ue_pg"] = None
    if os.path.exists(ue_pg_path):
        import csv
        rows = []
        with open(ue_pg_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)
        d["ue_pg"] = rows

    # scene_summary.json
    summary_path = os.path.join(result_dir, "scene_summary.json")
    d["summary"] = None
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            d["summary"] = json.load(f)

    # bs_positions.json（上層目錄或同目錄）
    for bsp in ["bs_positions.json",
                os.path.join(os.path.dirname(result_dir), "bs_positions.json")]:
        if os.path.exists(bsp):
            with open(bsp) as f:
                js = json.load(f)
            d["bs_pos"]    = js["BS_POS"]
            d["bs_detail"] = js.get("bs_detail", [])
            break
    if "bs_pos" not in d:
        d["bs_pos"] = []

    # grid 座標
    xs = np.arange(SCENE_XMIN, SCENE_XMAX + GRID_STEP, GRID_STEP)
    ys = np.arange(SCENE_YMIN, SCENE_YMAX + GRID_STEP, GRID_STEP)
    H, W = d["grid"].shape
    d["xs"] = xs[:W]
    d["ys"] = ys[:H]

    return d


def plot_best_bs_region(d, out_path):
    """① best-BS 彩色覆蓋圖"""
    grid   = d["grid"]
    bs_pos = d["bs_pos"]
    xs, ys = d["xs"], d["ys"]
    H, W   = grid.shape

    n_bs   = max(1, int(grid.max()) + 1)
    cmap_n = safe_cmap("tab20", n_bs)

    covered = np.sum(grid >= 0)
    multi   = np.sum(grid >= 0)  # placeholder
    cov_pct = 100.0 * covered / (H * W)

    fig, ax = plt.subplots(figsize=(12, 11))
    fig.patch.set_facecolor("#0a0a14")
    ax.set_facecolor("#111122")

    masked = np.ma.masked_where(grid < 0, grid)
    ax.imshow(masked, origin="lower",
              extent=[xs[0], xs[-1], ys[0], ys[-1]],
              cmap=cmap_n, vmin=0, vmax=n_bs-1,
              interpolation="nearest", aspect="auto")

    # Black cells
    black_y, black_x = np.where(grid < 0)
    if len(black_x):
        bx_m = xs[0] + black_x * GRID_STEP
        by_m = ys[0] + black_y * GRID_STEP
        ax.scatter(bx_m, by_m, s=30, c="black", marker="s",
                   zorder=3, label=f"No signal ({len(black_x)})")

    # BS markers
    for i, (bx, by) in enumerate(bs_pos):
        col = cmap_n(i / max(1, n_bs-1))
        ax.scatter(bx, by, s=280, marker="^", c=[col],
                   edgecolors="white", linewidths=2, zorder=6)
        det = d["bs_detail"][i] if i < len(d["bs_detail"]) else {}
        enb = det.get("enb_id", "?")
        ax.text(bx+5, by+5, f"BS{i}\neNB{enb}", color="white",
                fontsize=8, fontweight="bold",
                bbox=dict(fc="black", alpha=0.55, pad=1.5), zorder=7)

    # Legend
    patches = [mpatches.Patch(facecolor=cmap_n(i/max(1,n_bs-1)),
                               edgecolor="white", lw=0.5,
                               label=f"BS{i}")
               for i in range(n_bs)]
    ax.legend(handles=patches, loc="lower right", fontsize=8,
              facecolor="#181830", labelcolor="white",
              edgecolor="#555", ncol=2)

    ax.set_xlabel("X (m)  [East]", color="white", fontsize=11)
    ax.set_ylabel("Y (m)  [North]", color="white", fontsize=11)
    ax.tick_params(colors="white")
    ax.set_title(
        f"Best-BS Region Map | Munich Altstadt | 3.5 GHz\n"
        f"Coverage={cov_pct:.1f}%  |  {n_bs} BS  |  "
        f"{os.path.basename(d['dir'])}",
        color="white", fontsize=11, pad=10
    )
    fig.patch.set_facecolor("#0a0a14")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close()
    print(f"  ✅ {out_path}")


def plot_heatmap(d, out_path):
    """② path gain 連續熱力圖 + SNR 等高線"""
    if d["pg_db"] is None:
        print("  ⚠️  pg_db not available, skipping heatmap")
        return
    pg_db  = d["pg_db"]
    xs, ys = d["xs"], d["ys"]
    bs_pos = d["bs_pos"]

    fig, ax = plt.subplots(figsize=(12, 11))
    fig.patch.set_facecolor("#0a0a14")
    ax.set_facecolor("#111122")

    masked = np.ma.masked_invalid(pg_db)
    im = ax.imshow(masked, origin="lower",
                   extent=[xs[0], xs[-1], ys[0], ys[-1]],
                   cmap="plasma", vmin=-130, vmax=-60,
                   interpolation="bilinear", aspect="auto")

    # SNR 等高線
    snr_offset = TX_POWER_DBM - NOISE_FLOOR_DBM   # 132 dB
    for snr_level, lw, alpha in [(0,0.7,0.5),(10,0.9,0.6),(20,1.0,0.7),(30,1.2,0.8)]:
        pg_level = snr_level - snr_offset
        cs = ax.contour(
            np.linspace(xs[0], xs[-1], pg_db.shape[1]),
            np.linspace(ys[0], ys[-1], pg_db.shape[0]),
            pg_db,
            levels=[pg_level], colors="white",
            linewidths=lw, alpha=alpha
        )
        ax.clabel(cs, fmt=f"SNR={snr_level}dB", fontsize=8,
                  colors="white", inline=True)

    for i, (bx, by) in enumerate(bs_pos):
        ax.scatter(bx, by, s=220, marker="^", c="white",
                   edgecolors="black", linewidths=1.5, zorder=5)
        ax.text(bx+4, by+4, f"BS{i}", color="white", fontsize=9,
                fontweight="bold",
                bbox=dict(fc="black", alpha=0.55, pad=1.5))

    cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.02)
    cbar.set_label("Path Gain (dB)", color="white", fontsize=11)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

    valid = ~np.isnan(pg_db)
    stats = ""
    if valid.any():
        stats = (f"  P10={np.nanpercentile(pg_db,10):.0f}  "
                 f"P50={np.nanpercentile(pg_db,50):.0f}  "
                 f"P90={np.nanpercentile(pg_db,90):.0f} dB")

    ax.set_xlabel("X (m)  [East]", color="white", fontsize=11)
    ax.set_ylabel("Y (m)  [North]", color="white", fontsize=11)
    ax.tick_params(colors="white")
    ax.set_title(
        f"Path Gain Heatmap | Munich | TX={TX_POWER_DBM}dBm  NF=7dB\n"
        f"{os.path.basename(d['dir'])}{stats}",
        color="white", fontsize=11, pad=10
    )
    fig.patch.set_facecolor("#0a0a14")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close()
    print(f"  ✅ {out_path}")


def plot_coverage_overlay_flat(d, out_path):
    """③ 熱力圖 + BS 標注（無需 3D 場景，基於資料重繪）"""
    if d["pg_db"] is None:
        print("  ⚠️  pg_db not available, skipping overlay")
        return
    pg_db  = d["pg_db"]
    grid   = d["grid"]
    xs, ys = d["xs"], d["ys"]
    bs_pos = d["bs_pos"]
    n_bs   = max(1, int(grid.max()) + 1)
    cmap_n = safe_cmap("tab20", n_bs)

    fig, ax = plt.subplots(figsize=(13, 12))
    fig.patch.set_facecolor("#0a0a14")
    ax.set_facecolor("#111122")

    # Layer 1：best-BS 顏色區域（低不透明度底圖）
    masked_grid = np.ma.masked_where(grid < 0, grid)
    ax.imshow(masked_grid, origin="lower",
              extent=[xs[0], xs[-1], ys[0], ys[-1]],
              cmap=cmap_n, vmin=0, vmax=n_bs-1,
              interpolation="nearest", aspect="auto", alpha=0.35)

    # Layer 2：path gain 熱力圖（半透明）
    try:
        cmap_base = plt.colormaps["plasma"]
    except AttributeError:
        cmap_base = plt.cm.get_cmap("plasma")
    colors_arr = cmap_base(np.linspace(0, 1, 256))
    colors_arr[:, 3] = 0.70
    cmap_alpha = mcolors.ListedColormap(colors_arr)
    masked_pg = np.ma.masked_invalid(pg_db)
    im = ax.imshow(masked_pg, origin="lower",
                   extent=[xs[0], xs[-1], ys[0], ys[-1]],
                   cmap=cmap_alpha, vmin=-130, vmax=-60,
                   interpolation="bilinear", aspect="auto")

    # BS 標注（顏色對應 BS index）
    for i, (bx, by) in enumerate(bs_pos):
        col = cmap_n(i / max(1, n_bs-1))
        ax.scatter(bx, by, s=300, marker="^", c=[col],
                   edgecolors="white", linewidths=2.0, zorder=7)
        det = d["bs_detail"][i] if i < len(d["bs_detail"]) else {}
        enb = det.get("enb_id", "?")
        ax.text(bx+5, by+5,
                f"BS{i}  eNB{enb}",
                color="white", fontsize=9, fontweight="bold",
                bbox=dict(fc="black", alpha=0.6, pad=2), zorder=8)

    cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.02)
    cbar.set_label("Path Gain (dB)", color="white", fontsize=11)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

    covered = np.sum(grid >= 0)
    cov_pct = 100.0 * covered / grid.size

    ax.set_xlabel("X (m)  [East]", color="white", fontsize=11)
    ax.set_ylabel("Y (m)  [North]", color="white", fontsize=11)
    ax.tick_params(colors="white")
    ax.set_title(
        f"Coverage Overlay | Munich Altstadt | 3.5 GHz\n"
        f"Coverage={cov_pct:.1f}%  |  {n_bs} BS Telekom  |  "
        f"{os.path.basename(d['dir'])}",
        color="white", fontsize=11, pad=10
    )
    fig.patch.set_facecolor("#0a0a14")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close()
    print(f"  ✅ {out_path}")


def plot_ue_snr_distribution(d, out_path):
    """④ 每個 BS 的 UE SNR 分布箱型圖"""
    if not d.get("ue_pg"):
        print("  ⚠️  per_ue_pathgain.csv not found, skipping UE SNR plot")
        return

    import pandas as pd
    rows = d["ue_pg"]
    if not rows:
        return

    # 找 best-BS path gain 欄位
    keys = list(rows[0].keys())
    bs_cols = [k for k in keys if k.startswith("bs") and "pg" in k.lower()]
    if not bs_cols:
        # 嘗試 best_pg_db 欄位
        if "best_pg_db" in keys:
            snr_vals = [float(r["best_pg_db"]) + (TX_POWER_DBM - NOISE_FLOOR_DBM)
                        for r in rows if r.get("best_pg_db","")]
            fig, ax = plt.subplots(figsize=(8, 6))
            fig.patch.set_facecolor("#0a0a14")
            ax.set_facecolor("#111122")
            ax.hist(snr_vals, bins=20, color="#3B8BD4", edgecolor="white", alpha=0.8)
            ax.axvline(np.median(snr_vals), color="yellow", lw=2,
                       label=f"Median={np.median(snr_vals):.1f}dB")
            ax.set_xlabel("SNR (dB)", color="white")
            ax.set_ylabel("UE count", color="white")
            ax.tick_params(colors="white")
            ax.legend(labelcolor="white", facecolor="#181830")
            ax.set_title("UE SNR Distribution (best-BS)",
                         color="white", fontsize=12)
            fig.patch.set_facecolor("#0a0a14")
            plt.tight_layout()
            plt.savefig(out_path, dpi=180, facecolor=fig.get_facecolor())
            plt.close()
            print(f"  ✅ {out_path}")
        else:
            print("  ⚠️  No BS path gain columns found in CSV")
        return

    # 多 BS 欄位
    snr_data = {}
    for col in bs_cols:
        vals = []
        for r in rows:
            try:
                pg = float(r[col])
                vals.append(pg + (TX_POWER_DBM - NOISE_FLOOR_DBM))
            except (ValueError, KeyError):
                pass
        if vals:
            snr_data[col] = vals

    fig, ax = plt.subplots(figsize=(max(8, len(snr_data)*1.5), 7))
    fig.patch.set_facecolor("#0a0a14")
    ax.set_facecolor("#111122")
    ax.boxplot(list(snr_data.values()),
               labels=[c.replace("_pg_db","").replace("_"," ") for c in snr_data],
               patch_artist=True,
               medianprops=dict(color="yellow", lw=2),
               boxprops=dict(facecolor="#3B8BD4", alpha=0.7))
    ax.set_xlabel("Base Station", color="white")
    ax.set_ylabel("SNR (dB)", color="white")
    ax.tick_params(colors="white")
    ax.set_title("Per-BS UE SNR Distribution", color="white", fontsize=12)
    fig.patch.set_facecolor("#0a0a14")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close()
    print(f"  ✅ {out_path}")


def plot_comparison(dirs_data, out_path):
    """⑤ 多版本覆蓋率比較長條圖"""
    if len(dirs_data) < 2:
        return

    labels, coverages, medians = [], [], []
    for d in dirs_data:
        g = d["grid"]
        cov = 100.0 * np.sum(g >= 0) / g.size
        labels.append(os.path.basename(d["dir"]).replace("SIONNA_RRM_RESULTS_", ""))
        coverages.append(cov)
        if d["pg_db"] is not None:
            medians.append(np.nanmedian(d["pg_db"]))
        else:
            medians.append(None)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor("#0a0a14")
    for ax in [ax1, ax2]:
        ax.set_facecolor("#111122")
        ax.tick_params(colors="white")

    x = np.arange(len(labels))
    bars = ax1.bar(x, coverages, color="#3B8BD4", edgecolor="white", alpha=0.8)
    for bar, val in zip(bars, coverages):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f"{val:.1f}%", ha="center", color="white", fontsize=10)
    ax1.set_xticks(x); ax1.set_xticklabels(labels, rotation=20, ha="right", color="white")
    ax1.set_ylabel("Coverage (%)", color="white")
    ax1.set_ylim(0, 105)
    ax1.set_title("Coverage Rate Comparison", color="white")

    med_vals = [m for m in medians if m is not None]
    med_labels = [labels[i] for i,m in enumerate(medians) if m is not None]
    if med_vals:
        bars2 = ax2.bar(np.arange(len(med_vals)), med_vals,
                        color="#E02020", edgecolor="white", alpha=0.8)
        for bar, val in zip(bars2, med_vals):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                     f"{val:.1f}", ha="center", color="white", fontsize=10)
        ax2.set_xticks(np.arange(len(med_vals)))
        ax2.set_xticklabels(med_labels, rotation=20, ha="right", color="white")
        ax2.set_ylabel("Median Path Gain (dB)", color="white")
        ax2.set_title("Median Path Gain Comparison", color="white")

    fig.patch.set_facecolor("#0a0a14")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close()
    print(f"  ✅ {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Post-process Sionna RT results without re-running RT")
    parser.add_argument("--dir", nargs="+", required=True,
                        help="Result directory(ies) to visualize")
    parser.add_argument("--out-dir", default=None,
                        help="Output directory (default: same as --dir)")
    args = parser.parse_args()

    print("=" * 60)
    print("  Sionna RT Post-processing Visualizer")
    print("=" * 60)

    all_data = []
    for result_dir in args.dir:
        if not os.path.isdir(result_dir):
            print(f"  ⚠️  Not found: {result_dir}")
            continue
        print(f"\n[Loading] {result_dir}")
        try:
            d = load_data(result_dir)
            all_data.append(d)
        except FileNotFoundError as e:
            print(f"  ❌ {e}")
            continue

        out_dir = args.out_dir or result_dir
        name = os.path.basename(result_dir)

        print(f"  Grid shape : {d['grid'].shape}")
        covered = np.sum(d["grid"] >= 0)
        print(f"  Coverage   : {covered}/{d['grid'].size} = {100*covered/d['grid'].size:.1f}%")
        print(f"  BS count   : {len(d['bs_pos'])}")

        print("\n[Generating plots]")
        plot_best_bs_region(d, os.path.join(out_dir, f"{name}_best_bs_region.png"))
        plot_heatmap(d,         os.path.join(out_dir, f"{name}_path_gain_heatmap.png"))
        plot_coverage_overlay_flat(d, os.path.join(out_dir, f"{name}_coverage_overlay.png"))
        plot_ue_snr_distribution(d,  os.path.join(out_dir, f"{name}_ue_snr_dist.png"))

    if len(all_data) >= 2:
        print("\n[Comparison plot]")
        out_cmp = args.out_dir or os.path.dirname(args.dir[0])
        plot_comparison(all_data, os.path.join(out_cmp, "version_comparison.png"))

    print("\nDone.")


if __name__ == "__main__":
    main()