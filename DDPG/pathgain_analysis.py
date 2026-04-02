# ============================================================
# pathgain_analysis.py  — Path Gain 空間分布分析
# ============================================================
#
# 目的：
#   重新掃描 Munich Grid，儲存每個格點 × 每個 BS 的 path gain 數值，
#   並產出以下分析圖表：
#
#   [圖1] 每個 BS 的 path gain 熱力圖（6 張，dB scale）
#   [圖2] 各 BS path gain 直方圖（非零格點）
#   [圖3] 最佳 BS path gain 空間分布（即實際最強訊號強度地圖）
#   [圖4] 黑色死角分析：零值格點分布 + 各 BS 零值統計
#   [圖5] CDF（累積分布函數）—— 各 BS path gain（dB）
#
# 輸出：
#   pathgain_grid_all.npy    — shape (H, W, 6)，所有 BS 的 path gain 原始值
#   pathgain_analysis.png    — 上述所有圖表的組合
#   pathgain_report.txt      — 文字摘要統計
#
# 使用方式：
#   python pathgain_analysis.py
#
#   若已有 pathgain_grid_all.npy 可跳過 RT 掃描（加快速度）：
#   python pathgain_analysis.py --skip-rt
#
# ============================================================

import os, sys, argparse, time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MultipleLocator

# ── Sionna imports（只在需要 RT 時才真正使用）
try:
    import sionna
    from sionna.rt import load_scene, Transmitter, Receiver, PathSolver, PlanarArray
    from sionna.rt.radio_materials import ITURadioMaterial
    SIONNA_OK = True
except ImportError:
    SIONNA_OK = False
    print("[警告] Sionna 未安裝，只能用 --skip-rt 模式（載入既有 .npy）")

# ==============================================================
# ── 設定（與 Sionna_test_v12 保持一致）
# ==============================================================
CARRIER_FREQ_HZ  = 3.5e9
TX_POWER_DBM     = 30
NOISE_FLOOR_DBM  = -97

BS_HEIGHT  = 22.0
UE_HEIGHT  = 1.5
BS_POS = [
    [ -73,  -50],  # BS0 Kaufingerstrasse
    [ -60,  +80],  # BS1 Theatinerstrasse
    [ +80,  -40],  # BS2 Tal Strasse
    [ +60,  +90],  # BS3 Sendlinger
    [  +5,  -75],  # BS4 Peterskirche
    [ -10,  +25],  # BS5 Frauenkirche-E
]
BS_NAMES = [
    "BS0\nKaufingerstr",
    "BS1\nTheatinerstr",
    "BS2\nTal-W",
    "BS3\nSendlinger",
    "BS4\nPeterskirche",
    "BS5\nFrauenkirche-E",
]
N_BS = len(BS_POS)

# ── Grid 設定
GRID_STEP_M          = 10.0
MAX_DEPTH_GRID       = 5
SAMPLES_PER_SRC_GRID = 20000     # 與 v12 一致（若要更準可調到 20000）
RNG_SEED             = 42

# ── 輸出路徑
OUT_DIR  = "PATHGAIN_ANALYSIS"
NPY_FILE = os.path.join(OUT_DIR, "pathgain_grid_all.npy")
META_FILE= os.path.join(OUT_DIR, "pathgain_grid_meta.npz")
PNG_FILE = os.path.join(OUT_DIR, "pathgain_analysis.png")
TXT_FILE = os.path.join(OUT_DIR, "pathgain_report.txt")

os.makedirs(OUT_DIR, exist_ok=True)

# ==============================================================
# 輔助：安全刪除場景物件
# ==============================================================
def f3(x, y, z):
    return [float(x), float(y), float(z)]

def safe_remove(scene, name):
    try:
        scene.remove(name)
    except Exception:
        pass

def compute_path_gain(paths, bs_idx, ue_idx=0):
    """從 Sionna paths 取出 path gain（sum |a_l|²）"""
    try:
        a, _ = paths.cir(out_type="numpy")
        if a.size == 0:
            return 0.0
        return float(np.sum(np.abs(a[0, ue_idx, bs_idx, 0, :, 0]) ** 2))
    except Exception:
        return 0.0

# ==============================================================
# Step A：RT 掃描 — 產生 pathgain_grid_all.npy
# ==============================================================
def run_rt_scan():
    """
    掃描整個 Grid，對每個格點計算 6 個 BS 的 path gain。
    結果儲存為 shape (H, W, N_BS) 的 numpy array。
    """
    if not SIONNA_OK:
        raise RuntimeError("Sionna 未安裝，無法執行 RT 掃描。")

    print("=" * 60)
    print("[Step A] 載入 Munich 場景...")
    scene = load_scene(sionna.rt.scene.munich)
    scene.frequency = CARRIER_FREQ_HZ

    # 天線（單極化全向天線）— 與 Sionna_test_v12 完全一致
    scene.tx_array = PlanarArray(num_rows=1, num_cols=1,
                                 pattern="iso", polarization="V")
    scene.rx_array = scene.tx_array

    # 建築材質（與 v12 一致）
    mat_marble = ITURadioMaterial("mat_marble", itu_type="marble",     thickness=0.6)
    mat_metal  = ITURadioMaterial("mat_metal",  itu_type="metal",      thickness=0.01)
    mat_glass  = ITURadioMaterial("mat_glass",  itu_type="glass",      thickness=0.1)
    mat_brick  = ITURadioMaterial("mat_brick",  itu_type="brick",      thickness=0.3)
    MATERIAL_MAP = {
        "Frauenkirche-itu_marble": mat_marble,
        "Frauenkirche-itu_metal":  mat_metal,
        "Heilig_Geist-itu_marble": mat_marble,
        "Heilig_Geist-itu_metal":  mat_metal,
        "St__Peter-itu_marble":    mat_marble,
        "St__Peter-itu_metal":     mat_metal,
        "no-name-1": mat_glass,
        "no-name-2": mat_brick,
        "no-name-3": mat_glass,
        "no-name-4": mat_brick,
    }
    objs = getattr(scene, "scene_objects", None) or getattr(scene, "_scene_objects", {})
    for name, obj in objs.items():
        if name in MATERIAL_MAP:
            try:
                obj.radio_material = MATERIAL_MAP[name]
            except Exception:
                pass

    # BS 放置（與 Sionna_test_v12 一致）
    for i, (bx, by) in enumerate(BS_POS):
        safe_remove(scene, f"bs{i}")
        scene.add(Transmitter(
            name=f"bs{i}",
            position=f3(bx, by, BS_HEIGHT),
        ))

    solver = PathSolver()

    # Grid 範圍
    bs_xy = np.array(BS_POS, dtype=float)
    xmin = np.min(bs_xy[:,0]) - 50;  xmax = np.max(bs_xy[:,0]) + 50
    ymin = np.min(bs_xy[:,1]) - 50;  ymax = np.max(bs_xy[:,1]) + 50
    xs = np.arange(xmin, xmax + GRID_STEP_M, GRID_STEP_M)
    ys = np.arange(ymin, ymax + GRID_STEP_M, GRID_STEP_M)
    H, W = len(ys), len(xs)

    # ★ 儲存所有 BS 的 path gain（不只是 argmax）
    pg_all = np.zeros((H, W, N_BS), dtype=np.float32)

    total = H * W;  done = 0
    t0 = time.time()
    print(f"[Step A] Grid: {H}×{W} = {total} 格點，每格 {N_BS} BS")

    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            safe_remove(scene, "rx_grid")
            scene.add(Receiver(name="rx_grid", position=f3(x, y, UE_HEIGHT)))
            try:
                paths = solver(
                    scene=scene,
                    max_depth=MAX_DEPTH_GRID,
                    samples_per_src=SAMPLES_PER_SRC_GRID,
                    los=True, specular_reflection=True,
                    diffuse_reflection=True, refraction=True,
                    synthetic_array=True,
                    seed=RNG_SEED + 2000 + iy * 100000 + ix
                )
                for b in range(N_BS):
                    pg_all[iy, ix, b] = compute_path_gain(paths, b)
            except Exception:
                pass  # 留 0.0
            done += 1

        elapsed = time.time() - t0
        eta = elapsed / done * (total - done) if done > 0 else 0
        pct = 100.0 * done / total
        if (iy + 1) % max(1, H // 10) == 0:
            print(f"  {pct:5.1f}%  elapsed={elapsed:.0f}s  ETA={eta:.0f}s")

    safe_remove(scene, "rx_grid")

    np.save(NPY_FILE, pg_all)
    np.savez(META_FILE, xs=xs, ys=ys, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)
    print(f"✅ 儲存完成：{NPY_FILE}  shape={pg_all.shape}")
    return pg_all, xs, ys, xmin, xmax, ymin, ymax

# ==============================================================
# Step B：分析 & 可視化
# ==============================================================
def analyze_and_plot(pg_all, xs, ys, xmin, xmax, ymin, ymax):
    """
    輸入：pg_all  shape (H, W, N_BS)  原始 path gain（線性，非 dB）
    """
    H, W, _ = pg_all.shape
    N_grid = H * W
    bs_xy = np.array(BS_POS, dtype=float)

    # ── dB 轉換（0 → NaN，避免 log10(0) = -inf 干擾視覺化）
    with np.errstate(divide='ignore', invalid='ignore'):
        pg_db = np.where(pg_all > 0, 10 * np.log10(pg_all), np.nan)  # shape (H,W,N_BS)

    # ── 統計摘要
    report_lines = []
    report_lines.append("=" * 60)
    report_lines.append("  Munich Path Gain 分析報告")
    report_lines.append(f"  載波頻率  : {CARRIER_FREQ_HZ/1e9:.1f} GHz")
    report_lines.append(f"  TX 功率   : {TX_POWER_DBM} dBm")
    report_lines.append(f"  雜訊底限  : {NOISE_FLOOR_DBM} dBm")
    report_lines.append(f"  Grid 大小 : {H} × {W} = {N_grid} 格點")
    report_lines.append(f"  格點間距  : {GRID_STEP_M} m")
    report_lines.append("=" * 60)

    # 每個 BS 的統計
    report_lines.append("\n[各 BS Path Gain 統計（非零格點）]")
    report_lines.append(
        f"  {'BS':<8} {'非零格點':>8} {'比例':>7}  "
        f"{'中位數':>9} {'Mean':>9} {'Min':>9} {'Max':>9}  {'SNR中位數':>10}"
    )
    report_lines.append("  " + "-" * 72)

    pg_stats = []
    for b in range(N_BS):
        col = pg_db[:, :, b].ravel()
        valid = col[~np.isnan(col)]
        n_valid = len(valid)
        pct = 100.0 * n_valid / N_grid
        if n_valid > 0:
            med   = np.median(valid)
            mean  = np.mean(valid)
            vmin  = np.min(valid)
            vmax  = np.max(valid)
            snr_med = med + TX_POWER_DBM - NOISE_FLOOR_DBM
        else:
            med = mean = vmin = vmax = snr_med = np.nan
        pg_stats.append((n_valid, pct, med, mean, vmin, vmax, snr_med))
        report_lines.append(
            f"  {BS_NAMES[b].split(chr(10))[0]:<8} "
            f"{n_valid:>8} {pct:>6.1f}%  "
            f"{med:>9.1f} {mean:>9.1f} {vmin:>9.1f} {vmax:>9.1f}  "
            f"{snr_med:>9.1f} dB"
        )

    # 全場覆蓋（任一 BS > 0）
    any_covered = np.any(pg_all > 0, axis=2)      # (H,W) bool
    best_pg_lin = np.nanmax(pg_all, axis=2)         # 取最強 BS（線性）
    with np.errstate(divide='ignore', invalid='ignore'):
        best_pg_db = np.where(best_pg_lin > 0, 10 * np.log10(best_pg_lin), np.nan)

    n_covered = int(np.sum(any_covered))
    pct_covered = 100.0 * n_covered / N_grid

    report_lines.append(f"\n[覆蓋統計]")
    report_lines.append(f"  任一 BS 有訊號  : {n_covered}/{N_grid}  ({pct_covered:.1f}%)")
    report_lines.append(f"  黑色死角（零值）: {N_grid - n_covered}/{N_grid}  ({100-pct_covered:.1f}%)")

    # 多 BS 格點
    n_bs_per_cell = np.sum(pg_all > 0, axis=2)  # (H,W)
    for k in range(1, N_BS + 1):
        cnt = int(np.sum(n_bs_per_cell >= k))
        report_lines.append(f"  ≥{k} BS 可見  : {cnt} 格點  ({100*cnt/N_grid:.1f}%)")

    # Best BS path gain 統計（僅覆蓋格點）
    valid_best = best_pg_db[~np.isnan(best_pg_db)].ravel()
    if len(valid_best) > 0:
        report_lines.append(f"\n[最強 BS Path Gain（覆蓋格點）]")
        report_lines.append(f"  中位數 : {np.median(valid_best):.1f} dB")
        report_lines.append(f"  Mean   : {np.mean(valid_best):.1f} dB")
        report_lines.append(f"  10th % : {np.percentile(valid_best, 10):.1f} dB")
        report_lines.append(f"  90th % : {np.percentile(valid_best, 90):.1f} dB")
        report_lines.append(f"  Min    : {np.min(valid_best):.1f} dB")
        report_lines.append(f"  Max    : {np.max(valid_best):.1f} dB")
        snr_vals = valid_best + TX_POWER_DBM - NOISE_FLOOR_DBM
        report_lines.append(f"\n  → 對應 SNR（TX={TX_POWER_DBM}dBm, NF={NOISE_FLOOR_DBM}dBm）")
        report_lines.append(f"  SNR 中位數 : {np.median(snr_vals):.1f} dB")
        report_lines.append(f"  SNR 10th % : {np.percentile(snr_vals, 10):.1f} dB")

    report_lines.append("=" * 60)
    report_text = "\n".join(report_lines)
    print(report_text)
    with open(TXT_FILE, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"✅ 文字報告：{TXT_FILE}")

    # ==============================================================
    # 繪圖
    # ==============================================================
    BS_COLORS = ["#4FC3F7", "#81C784", "#FFB74D", "#F06292", "#CE93D8", "#80DEEA"]
    VMIN_DB, VMAX_DB = -130, -50   # path gain dB 顯示範圍

    fig = plt.figure(figsize=(22, 30), facecolor="#0d0d1a")
    fig.suptitle(
        f"Munich 5G NR — Path Gain 空間分析\n"
        f"{CARRIER_FREQ_HZ/1e9:.1f} GHz | TX={TX_POWER_DBM} dBm | Grid {GRID_STEP_M:.0f}m | "
        f"Coverage={pct_covered:.1f}%",
        fontsize=16, color="white", y=0.98
    )

    gs = GridSpec(4, 3, figure=fig, hspace=0.45, wspace=0.35,
                  left=0.06, right=0.97, top=0.95, bottom=0.04)

    cmap_pg = plt.cm.plasma  # path gain 熱力圖用
    cmap_pg.set_bad(color="#050510")   # NaN（黑色死角）= 深藍黑

    # ────────────────────────────────────────────────────────
    # 圖 1-6：每個 BS 的 path gain 熱力圖
    # ────────────────────────────────────────────────────────
    axes_heatmap = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(3)]
    for b in range(N_BS):
        ax = axes_heatmap[b]
        ax.set_facecolor("#050510")
        data_b = pg_db[:, :, b]   # (H, W)，NaN = 零值

        im = ax.imshow(
            data_b,
            origin="lower",
            extent=[xmin, xmax, ymin, ymax],
            interpolation="bilinear",
            cmap=cmap_pg,
            vmin=VMIN_DB, vmax=VMAX_DB,
        )
        # BS 位置（當前 BS 星形，其他 BS 小圓）
        for j, (bx, by) in enumerate(BS_POS):
            if j == b:
                ax.scatter([bx], [by], s=300, marker="*", color=BS_COLORS[b],
                           zorder=6, edgecolors="white", linewidths=1.2)
            else:
                ax.scatter([bx], [by], s=60, marker="o", color="white",
                           zorder=5, alpha=0.5, linewidths=0)
            ax.text(bx + 4, by + 4, f"BS{j}", fontsize=7, color="white", alpha=0.7)

        cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
        cbar.set_label("Path Gain (dB)", color="white", fontsize=8)
        cbar.ax.yaxis.set_tick_params(color="white")
        plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white", fontsize=7)

        n_valid, pct, med, _, _, _, snr_med = pg_stats[b]
        ax.set_title(
            f"{BS_NAMES[b].replace(chr(10), ' ')}  |  coverage={pct:.0f}%  |  median={med:.0f} dB",
            fontsize=9, color=BS_COLORS[b], pad=4
        )
        ax.set_xlabel("X (m)", fontsize=8, color="white")
        ax.set_ylabel("Y (m)", fontsize=8, color="white")
        ax.tick_params(colors="white", labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor("#444")

    # ────────────────────────────────────────────────────────
    # 圖 7：最佳 BS Path Gain 熱力圖（空間）
    # ────────────────────────────────────────────────────────
    ax7 = fig.add_subplot(gs[2, 0])
    ax7.set_facecolor("#050510")
    im7 = ax7.imshow(
        best_pg_db,
        origin="lower",
        extent=[xmin, xmax, ymin, ymax],
        interpolation="bilinear",
        cmap=cmap_pg,
        vmin=VMIN_DB, vmax=VMAX_DB,
    )
    for j, (bx, by) in enumerate(BS_POS):
        ax7.scatter([bx], [by], s=150, marker="^", color=BS_COLORS[j],
                    zorder=5, edgecolors="white", linewidths=1)
        ax7.text(bx + 4, by + 4, f"BS{j}", fontsize=7, color="white", alpha=0.8)
    cbar7 = fig.colorbar(im7, ax=ax7, shrink=0.85, pad=0.02)
    cbar7.set_label("Best BS Path Gain (dB)", color="white", fontsize=8)
    cbar7.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar7.ax.yaxis.get_ticklabels(), color="white", fontsize=7)
    ax7.set_title(
        f"最強 BS Path Gain 空間分布\n(黑色 = 死角，{100-pct_covered:.1f}% 無覆蓋)",
        fontsize=9, color="white", pad=4
    )
    ax7.set_xlabel("X (m)", fontsize=8, color="white")
    ax7.set_ylabel("Y (m)", fontsize=8, color="white")
    ax7.tick_params(colors="white", labelsize=7)

    # ────────────────────────────────────────────────────────
    # 圖 8：BS 可見數量地圖（幾個 BS 能看到這個格點）
    # ────────────────────────────────────────────────────────
    ax8 = fig.add_subplot(gs[2, 1])
    ax8.set_facecolor("#050510")
    n_bs_display = n_bs_per_cell.astype(float)
    n_bs_display[n_bs_per_cell == 0] = np.nan
    cmap_count = plt.cm.get_cmap("RdYlGn", N_BS)
    cmap_count.set_bad(color="#050510")
    im8 = ax8.imshow(
        n_bs_display,
        origin="lower",
        extent=[xmin, xmax, ymin, ymax],
        interpolation="nearest",
        cmap=cmap_count,
        vmin=0.5, vmax=N_BS + 0.5,
    )
    for j, (bx, by) in enumerate(BS_POS):
        ax8.scatter([bx], [by], s=150, marker="^", color=BS_COLORS[j],
                    zorder=5, edgecolors="white", linewidths=1)
        ax8.text(bx + 4, by + 4, f"BS{j}", fontsize=7, color="white")
    cbar8 = fig.colorbar(im8, ax=ax8, shrink=0.85, pad=0.02,
                          ticks=range(1, N_BS + 1))
    cbar8.set_label("可見 BS 數量", color="white", fontsize=8)
    cbar8.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar8.ax.yaxis.get_ticklabels(), color="white", fontsize=7)
    ax8.set_title("可見 BS 數量分布\n（深綠=多BS，紅=單BS，黑=死角）",
                   fontsize=9, color="white", pad=4)
    ax8.set_xlabel("X (m)", fontsize=8, color="white")
    ax8.set_ylabel("Y (m)", fontsize=8, color="white")
    ax8.tick_params(colors="white", labelsize=7)

    # ────────────────────────────────────────────────────────
    # 圖 9：Path Gain 直方圖（各 BS 疊加）
    # ────────────────────────────────────────────────────────
    ax9 = fig.add_subplot(gs[2, 2])
    ax9.set_facecolor("#111125")
    bins = np.linspace(VMIN_DB, VMAX_DB, 60)
    for b in range(N_BS):
        col = pg_db[:, :, b].ravel()
        valid = col[~np.isnan(col)]
        if len(valid) > 0:
            ax9.hist(valid, bins=bins, density=True, alpha=0.55,
                     color=BS_COLORS[b], label=BS_NAMES[b].split("\n")[0], linewidth=0)
    ax9.axvline(np.nanmedian(best_pg_db), color="white", linewidth=1.5,
                linestyle="--", label=f"Best median={np.nanmedian(best_pg_db):.0f}dB")
    ax9.set_xlabel("Path Gain (dB)", color="white", fontsize=9)
    ax9.set_ylabel("Density", color="white", fontsize=9)
    ax9.set_title("各 BS Path Gain 直方圖\n（非零格點）", color="white", fontsize=9)
    ax9.tick_params(colors="white", labelsize=7)
    ax9.spines["bottom"].set_color("#555"); ax9.spines["left"].set_color("#555")
    ax9.spines["top"].set_visible(False);  ax9.spines["right"].set_visible(False)
    ax9.legend(fontsize=7, facecolor="#1a1a33", labelcolor="white", framealpha=0.7)
    ax9.set_facecolor("#111125")

    # ────────────────────────────────────────────────────────
    # 圖 10：CDF（累積分布函數）
    # ────────────────────────────────────────────────────────
    ax10 = fig.add_subplot(gs[3, 0:2])
    ax10.set_facecolor("#111125")
    for b in range(N_BS):
        col = pg_db[:, :, b].ravel()
        valid = np.sort(col[~np.isnan(col)])
        if len(valid) > 0:
            cdf = np.arange(1, len(valid) + 1) / len(valid)
            ax10.plot(valid, cdf, color=BS_COLORS[b], linewidth=1.8,
                      label=f"{BS_NAMES[b].split(chr(10))[0]} (N={len(valid)})")
    # Best BS CDF
    best_valid = np.sort(best_pg_db[~np.isnan(best_pg_db)].ravel())
    if len(best_valid) > 0:
        cdf_best = np.arange(1, len(best_valid) + 1) / len(best_valid)
        ax10.plot(best_valid, cdf_best, color="white", linewidth=2.5,
                  linestyle="--", label=f"Best BS (N={len(best_valid)})")

    ax10.axhline(0.5, color="#666", linewidth=0.8, linestyle=":")
    ax10.axhline(0.1, color="#666", linewidth=0.8, linestyle=":")
    ax10.set_xlabel("Path Gain (dB)", color="white", fontsize=9)
    ax10.set_ylabel("CDF", color="white", fontsize=9)
    ax10.set_title(
        "Path Gain CDF（各 BS 及最佳 BS）\n"
        "虛線=Best BS；橫線=10th/50th percentile",
        color="white", fontsize=9
    )
    ax10.tick_params(colors="white", labelsize=7)
    ax10.spines["bottom"].set_color("#555"); ax10.spines["left"].set_color("#555")
    ax10.spines["top"].set_visible(False);  ax10.spines["right"].set_visible(False)
    ax10.legend(fontsize=7, facecolor="#1a1a33", labelcolor="white", framealpha=0.7)
    ax10.set_facecolor("#111125")
    ax10.set_xlim(VMIN_DB, VMAX_DB)
    ax10.yaxis.set_minor_locator(MultipleLocator(0.1))
    ax10.grid(which="both", color="#2a2a44", linewidth=0.5)

    # ────────────────────────────────────────────────────────
    # 圖 11：Bar chart — 每個 BS 覆蓋格點數 & 中位數 Path Gain
    # ────────────────────────────────────────────────────────
    ax11 = fig.add_subplot(gs[3, 2])
    ax11.set_facecolor("#111125")
    bs_labels = [f"BS{b}" for b in range(N_BS)]
    n_valids  = [pg_stats[b][0] for b in range(N_BS)]
    medians   = [pg_stats[b][2] for b in range(N_BS)]

    x_pos = np.arange(N_BS)
    bars = ax11.bar(x_pos, n_valids, color=BS_COLORS, alpha=0.8, width=0.6)
    ax11.set_xlabel("BS", color="white", fontsize=9)
    ax11.set_ylabel("覆蓋格點數", color="white", fontsize=9)
    ax11.set_xticks(x_pos); ax11.set_xticklabels(bs_labels, color="white", fontsize=8)
    ax11.tick_params(axis="y", colors="white", labelsize=7)
    ax11.spines["bottom"].set_color("#555"); ax11.spines["left"].set_color("#555")
    ax11.spines["top"].set_visible(False);  ax11.spines["right"].set_visible(False)
    ax11.set_facecolor("#111125")

    # 右軸：中位數 path gain
    ax11b = ax11.twinx()
    ax11b.plot(x_pos, medians, "w--o", linewidth=1.5, markersize=6, label="Median PG (dB)")
    ax11b.set_ylabel("Median Path Gain (dB)", color="#aaa", fontsize=8)
    ax11b.tick_params(axis="y", colors="#aaa", labelsize=7)
    ax11b.spines["right"].set_color("#555")
    ax11.set_title("各 BS 覆蓋格點數\n& 中位數 Path Gain", color="white", fontsize=9)

    # 標注數值
    for i, (n, med) in enumerate(zip(n_valids, medians)):
        ax11.text(i, n + max(n_valids) * 0.01, str(n), ha="center", va="bottom",
                  color="white", fontsize=7)

    plt.savefig(PNG_FILE, dpi=150, facecolor="#0d0d1a", bbox_inches="tight")
    plt.close(fig)
    print(f"✅ 圖表已儲存：{PNG_FILE}")

# ==============================================================
# 主程式
# ==============================================================
def main():
    parser = argparse.ArgumentParser(description="Munich Path Gain Analysis")
    parser.add_argument("--skip-rt", action="store_true",
                        help="跳過 RT 掃描，直接載入已有的 pathgain_grid_all.npy")
    args = parser.parse_args()

    if args.skip_rt:
        # ── 載入已有結果
        if not os.path.exists(NPY_FILE):
            print(f"[錯誤] 找不到 {NPY_FILE}，請先不加 --skip-rt 執行一次。")
            sys.exit(1)
        print(f"[載入] {NPY_FILE} ...")
        pg_all = np.load(NPY_FILE)
        meta   = np.load(META_FILE)
        xs, ys = meta["xs"], meta["ys"]
        xmin, xmax, ymin, ymax = float(meta["xmin"]), float(meta["xmax"]), \
                                  float(meta["ymin"]), float(meta["ymax"])
        print(f"  shape={pg_all.shape}  xs={len(xs)}  ys={len(ys)}")
    else:
        # ── 重新跑 RT 掃描
        pg_all, xs, ys, xmin, xmax, ymin, ymax = run_rt_scan()

    analyze_and_plot(pg_all, xs, ys, xmin, xmax, ymin, ymax)
    print(f"\n全部完成！輸出目錄：{OUT_DIR}/")
    print(f"  {NPY_FILE}")
    print(f"  {PNG_FILE}")
    print(f"  {TXT_FILE}")


if __name__ == "__main__":
    main()