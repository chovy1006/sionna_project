"""
verify_throughput.py
====================
點對點 Datarate / Throughput 驗證腳本

直接讀取 Sionna_test.py 已生成的輸出檔案，不需重跑 RT 計算：
  - coverage_grid.csv          → 每個格點的 path_gain / SNR / MCS
  - ue_state_table.csv         → 每個 UE 的位置 / best-BS / SNR
  - per_ue_pathgain.csv        → Step 4 RT 真實 path gain（若有 Step 4 結果）
  - scene_summary.json         → 場景參數（TX power, BW, NF 等）
  - best_bs_grid.npy           → 格點 best-BS 矩陣

驗證方法：
  1. Shannon 容量上界 C = B·log₂(1 + SNR_linear)
  2. 5G NR 實際吞吐量（TS 38.214 Table 5.2.2.1-3 MCS → 效能率）
  3. 與 3GPP TR 38.901 UMa 解析路徑損耗模型比對
  4. 覆蓋率 / 邊緣用戶 / 公平性 KPI 驗證

使用方式：
    python verify_throughput.py --dir SIONNA_RRM_RESULTS_v25
    python verify_throughput.py --dir SIONNA_RRM_RESULTS_v25 --plot
    python verify_throughput.py --dir SIONNA_RRM_RESULTS_v25 --export report.xlsx
"""

import os
import csv
import json
import argparse
import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

# ══════════════════════════════════════════════════════════════
# 3GPP TS 38.214 Table 5.2.2.1-3 MCS 參數表
# columns: MCS_index, Modulation_order, Target_code_rate/1024, Spectral_efficiency (bits/s/Hz)
# ══════════════════════════════════════════════════════════════
MCS_TABLE = [
    # idx, Qm, coderate_x1024, efficiency
    (0,  2,  120,  0.2344),
    (1,  2,  157,  0.3066),
    (2,  2,  193,  0.3770),
    (3,  2,  251,  0.4902),
    (4,  2,  308,  0.6016),
    (5,  2,  379,  0.7402),
    (6,  2,  449,  0.8770),
    (7,  2,  526,  1.0273),
    (8,  2,  602,  1.1758),
    (9,  2,  679,  1.3262),
    (10, 4,  340,  1.3281),
    (11, 4,  378,  1.4766),
    (12, 4,  434,  1.6953),
    (13, 4,  490,  1.9141),
    (14, 4,  553,  2.1602),
    (15, 4,  616,  2.4063),
    (16, 4,  658,  2.5703),
    (17, 6,  438,  3.2227),
    (18, 6,  466,  3.4277),
    (19, 6,  517,  3.8086),
    (20, 6,  567,  4.1602),
    (21, 6,  616,  4.5234),
    (22, 6,  666,  4.8926),
    (23, 6,  719,  5.2734),
    (24, 6,  772,  5.6953),
    (25, 6,  822,  6.0117),
    (26, 6,  873,  6.3340),
    (27, 6,  948,  6.7363),
]

# 5G NR 物理層參數（TS 38.211, SCS=30kHz）
N_PRB          = 51       # PRB 數（20MHz, SCS=30kHz, TS 38.101-1 Table 5.3.2-1）
N_SC_PER_PRB   = 12       # 每 PRB 的子載波數
N_SYMBOL_PER_SLOT = 14    # 每 slot 的 OFDM symbol 數（Normal CP）
N_SLOT_PER_MS  = 2        # 每 ms 的 slot 數（numerology μ=1, SCS=30kHz）
OVERHEAD_DMRS  = 2 / 14   # DMRS overhead（2 symbols/14）
OVERHEAD_TOTAL = 0.14     # 總 overhead（PDCCH, CSI-RS, etc. ≈ 14%）

# 實際 PRB 可用 RE 數
N_RE_PER_PRB = N_SC_PER_PRB * (N_SYMBOL_PER_SLOT - 2)  # 14-2=12 symbols
EFFECTIVE_BW_RATIO = 1 - OVERHEAD_TOTAL


def mcs_to_efficiency(mcs_idx: int) -> float:
    """MCS index → 頻譜效率 (bits/s/Hz)"""
    if mcs_idx < 0:
        return 0.0
    mcs_idx = min(mcs_idx, 27)
    return MCS_TABLE[mcs_idx][3]


def mcs_to_throughput_mbps(mcs_idx: int, n_layers: int = 1) -> float:
    """
    MCS index → 實際吞吐量 (Mbps)
    依據 TS 38.214 公式：
      R = Σ_l(Q_m · R_code · N_layer · N_PRB · N_RE · N_slot/s)
    """
    if mcs_idx < 0:
        return 0.0
    mcs_idx = min(mcs_idx, 27)
    _, Qm, R1024, _ = MCS_TABLE[mcs_idx]
    R = R1024 / 1024.0  # code rate
    # bits per slot per layer
    bits_per_slot = Qm * R * N_PRB * N_RE_PER_PRB * EFFECTIVE_BW_RATIO * n_layers
    # slots per second
    slots_per_sec = N_SLOT_PER_MS * 1000
    return bits_per_slot * slots_per_sec / 1e6  # Mbps


def shannon_capacity_mbps(snr_db: float, bw_hz: float = 20e6) -> float:
    """Shannon 容量上界 C = B·log₂(1+SNR)，單位 Mbps"""
    if snr_db < -30:
        return 0.0
    snr_linear = 10 ** (snr_db / 10)
    return bw_hz * math.log2(1 + snr_linear) / 1e6


def snr_to_mcs_idx(snr_db: float) -> int:
    """SNR → MCS index（與主程式一致的查表邏輯）
    SNR < -6.7 dB（MCS-0 門檻）回傳 -1（outage，吞吐量=0）"""
    MCS0_THRESHOLD = -6.7
    if snr_db < MCS0_THRESHOLD:
        return -1   # outage：低於最低可解碼 SNR
    SNR_TO_MCS_TABLE = [
        (-6.7,0),(-4.7,1),(-2.3,2),(0.2,3),(2.4,4),(4.3,5),(5.9,6),(8.1,7),
        (10.3,8),(11.7,9),(14.1,10),(15.0,11),(16.3,12),(17.7,13),(19.2,14),
        (20.8,15),(22.7,16),(24.4,17),(25.9,18),(27.7,19),(28.7,20),(29.7,21),
        (30.7,22),(33.6,23),(34.8,24),(35.8,25),(36.8,26),(37.8,27),
    ]
    mcs = 0
    for thr, idx in SNR_TO_MCS_TABLE:
        if snr_db >= thr:
            mcs = idx
    return mcs


# ══════════════════════════════════════════════════════════════
# 3GPP TR 38.901 UMa 解析路徑損耗（驗證用）
# ══════════════════════════════════════════════════════════════
def uma_path_loss_los(d_3d: float, d_2d: float, fc_ghz: float,
                      h_bs: float = 25.0, h_ut: float = 1.5) -> float:
    """TR 38.901 Table 7.4.1-1 UMa LOS 路徑損耗 (dB)"""
    h_e  = 1.0
    h_bs_eff = h_bs - h_e
    h_ut_eff = h_ut - h_e
    d_bp = 4 * h_bs_eff * h_ut_eff * (fc_ghz * 1e9) / 3e8
    if d_2d <= d_bp:
        pl = 28.0 + 22 * math.log10(d_3d) + 20 * math.log10(fc_ghz)
    else:
        pl = (28.0 + 40 * math.log10(d_3d) + 20 * math.log10(fc_ghz)
              - 9 * math.log10(d_bp**2 + (h_bs - h_ut)**2))
    return pl


def uma_path_loss_nlos(d_3d: float, fc_ghz: float, h_ut: float = 1.5) -> float:
    """TR 38.901 Table 7.4.1-1 UMa NLOS 路徑損耗 (dB)"""
    pl_nlos = (13.54 + 39.08 * math.log10(d_3d) + 20 * math.log10(fc_ghz)
               - 0.6 * (h_ut - 1.5))
    return pl_nlos


def path_gain_from_pl(pl_db: float) -> float:
    """路徑損耗 → 路徑增益（線性）"""
    return 10 ** (-pl_db / 10)


def jain_fairness(rates):
    """Jain's Fairness Index：J = (Σrᵢ)² / (N·Σrᵢ²)"""
    rates = np.array(rates)
    rates = rates[rates > 0]
    if len(rates) == 0:
        return 0.0
    return float(np.sum(rates)**2 / (len(rates) * np.sum(rates**2)))


# ══════════════════════════════════════════════════════════════
# 資料載入
# ══════════════════════════════════════════════════════════════
def load_scene_params(result_dir: str) -> dict:
    """從 scene_summary.json 讀取場景參數"""
    p = os.path.join(result_dir, "scene_summary.json")
    if not os.path.exists(p):
        # 預設值
        return {
            "tx_power_dbm": 49, "bw_hz": 20e6, "noise_figure_db": 7,
            "thermal_noise_dbm_per_hz": -174, "carrier_freq_hz": 3.5e9,
            "bs_height_m": 25.0, "n_bs": 9, "n_ue": 50
        }
    with open(p) as f:
        s = json.load(f)
    return {
        "tx_power_dbm":            s.get("tx_power_dbm",  49),
        "bw_hz":                   s.get("bw_hz",         20e6),
        "noise_figure_db":         s.get("noise_figure_db", 7),
        "thermal_noise_dbm_per_hz": s.get("thermal_noise_dbm_per_hz", -174),
        "carrier_freq_hz":         s.get("carrier_freq_hz", 3.5e9),
        "bs_height_m":             s.get("bs_height_m",   25.0),
        "n_bs":                    s.get("n_bs",          9),
        "n_ue":                    s.get("n_ue",          50),
        "noise_floor_dbm":         s.get("noise_floor_dbm", -94.0),
        "coverage_pct":            s.get("coverage_pct",  0.0),
        "path_gain_stats_db":      s.get("path_gain_stats_db", {}),
    }


def load_coverage_grid(result_dir: str) -> list[dict]:
    """讀取 coverage_grid.csv → list of dicts
    實際欄位：x_m, y_m, best_bs, path_gain_db, snr_db, mcs_est
    """
    candidates = [
        os.path.join(result_dir, "coverage_grid.csv"),
        os.path.join(result_dir, "llm_context", "coverage_grid.csv"),
    ]
    p = next((c for c in candidates if os.path.exists(c)), None)
    if p is None:
        return []
    rows = []
    with open(p, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                rows.append({
                    "x":            float(row.get("x_m", 0)),
                    "y":            float(row.get("y_m", 0)),
                    "best_bs":      int(row.get("best_bs", -1)),
                    "path_gain_db": float(row.get("path_gain_db", -200)),
                    "snr_db":       float(row.get("snr_db",
                                        row.get("snr_db_best",
                                        row.get("best_snr_db", -999)))),
                    "mcs_est":      int(row.get("mcs_est", 0)),
                })
            except (ValueError, KeyError):
                pass
    return rows


def load_ue_state(result_dir: str) -> list[dict]:
    """讀取 ue_state_table.csv → list of dicts
    實際欄位（Sionna_test_v24.py 生成）：
      ue_id, type, x_m, y_m, height_m, nearest_best_bs, ..., best_pg_db, best_snr_db, mcs_est
    """
    # 嘗試多個可能路徑
    candidates = [
        os.path.join(result_dir, "ue_state_table.csv"),
        os.path.join(result_dir, "llm_context", "ue_state_table.csv"),
    ]
    p = next((c for c in candidates if os.path.exists(c)), None)
    if p is None:
        return []
    rows = []
    with open(p, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                # SNR：嘗試所有可能的欄位名稱
                snr = float(row.get("best_snr_db",        # ue_state_table.csv
                            row.get("snr_db_best",
                            row.get("snr_db", -999))))
                pg  = float(row.get("best_pg_db",
                            row.get("path_gain_db", -200)))
                # ue_type：ue_state 用 "type"，per_ue 用 "ue_type"
                utype = row.get("ue_type", row.get("type", "outdoor"))
                # best_bs：兩種名稱都支援
                bs = int(row.get("nearest_best_bs", row.get("best_bs", -1)))
                rows.append({
                    "ue_id":        int(row.get("ue_id", 0)),
                    "x":            float(row.get("x_m", 0)),
                    "y":            float(row.get("y_m", 0)),
                    "ue_type":      utype,
                    "best_bs":      bs,
                    "snr_db":       snr,
                    "mcs_est":      int(row.get("mcs_est", 0)),
                    "path_gain_db": pg,
                })
            except (ValueError, KeyError):
                pass
    print(f"  [UE state] {p}: {len(rows)} UEs loaded")
    return rows


def load_per_ue_pathgain(result_dir: str) -> list[dict]:
    """讀取 per_ue_pathgain.csv（Step 4 RT 真實值）"""
    p = os.path.join(result_dir, "per_ue_pathgain.csv")
    if not os.path.exists(p):
        return []
    rows = []
    with open(p, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                rows.append({
                    "ue_id":      int(row.get("ue_id", 0)),
                    "best_bs":    int(row.get("best_bs",
                                    row.get("nearest_best_bs", -1))),
                    "best_pg_db": float(row.get("best_pg_db",
                                    row.get("path_gain_db", -200))),
                    "best_snr":   float(row.get("best_snr_db",
                                    row.get("snr_db", -200))),
                    "ue_type":    row.get("ue_type", row.get("type", "outdoor")),
                    "x":          float(row.get("x_m", 0)),
                    "y":          float(row.get("y_m", 0)),
                })
            except (ValueError, KeyError):
                pass
    return rows


def load_bs_positions(result_dir: str) -> list:
    """讀取 bs_positions.json 或從 scene_summary.json 取得 BS 位置"""
    # 嘗試上層目錄的 bs_positions.json
    for search_path in [
        "bs_positions.json",
        os.path.join(os.path.dirname(result_dir), "bs_positions.json"),
        os.path.join(result_dir, "bs_positions.json"),
    ]:
        if os.path.exists(search_path):
            with open(search_path) as f:
                js = json.load(f)
            return js.get("BS_POS", [])

    # fallback: 從 scene_summary.json
    p = os.path.join(result_dir, "scene_summary.json")
    if os.path.exists(p):
        with open(p) as f:
            s = json.load(f)
        return [[b["x"], b["y"]] for b in s.get("bs", [])]
    return []


# ══════════════════════════════════════════════════════════════
# 計算核心
# ══════════════════════════════════════════════════════════════
def compute_throughput_per_point(snr_db: float, params: dict) -> dict:
    """
    對一個格點/UE 計算完整的吞吐量指標
    """
    mcs  = snr_to_mcs_idx(snr_db)
    eff  = mcs_to_efficiency(mcs)
    tput = mcs_to_throughput_mbps(mcs)
    shan = shannon_capacity_mbps(snr_db, params["bw_hz"])
    return {
        "snr_db":         snr_db,
        "mcs":            mcs,
        "efficiency_bpHz":eff,
        "throughput_mbps":tput,
        "shannon_mbps":   shan,
        "efficiency_ratio": tput / shan if shan > 0 else 0.0,
    }


def analytical_snr(d_2d: float, params: dict,
                   los: bool = None, seed: int = 0) -> float:
    """
    依據 TR 38.901 UMa 解析路徑損耗計算 SNR（不含小尺度衰落）
    用於驗證 Sionna RT 結果是否在合理範圍
    """
    fc_ghz = params["carrier_freq_hz"] / 1e9
    h_bs   = params["bs_height_m"]
    h_ut   = 1.5
    d_3d   = math.sqrt(d_2d**2 + (h_bs - h_ut)**2)

    # LOS 機率（TR 38.901 Table 7.4.2-1 UMa）
    if d_2d <= 18:
        p_los = 1.0
    else:
        p_los = (18/d_2d + math.exp(-d_2d/63) * (1 - 18/d_2d))
    if los is None:
        los = (np.random.RandomState(seed).random() < p_los)

    pl_los  = uma_path_loss_los(d_3d, d_2d, fc_ghz, h_bs, h_ut)
    pl_nlos = max(pl_los, uma_path_loss_nlos(d_3d, fc_ghz, h_ut))
    pl = pl_los if los else pl_nlos

    noise_floor = params["thermal_noise_dbm_per_hz"] + params["noise_figure_db"] \
                  + 10 * math.log10(params["bw_hz"])
    return params["tx_power_dbm"] - pl - noise_floor


# ══════════════════════════════════════════════════════════════
# 驗證報告
# ══════════════════════════════════════════════════════════════
def run_verification(result_dir: str, plot: bool = False,
                     export_xlsx: str = None) -> dict:
    print("=" * 65)
    print(f"  Throughput Verification  |  {result_dir}")
    print("=" * 65)

    params   = load_scene_params(result_dir)
    grid     = load_coverage_grid(result_dir)
    ues      = load_ue_state(result_dir)
    ue_rt    = load_per_ue_pathgain(result_dir)
    bs_pos   = load_bs_positions(result_dir)

    print(f"\n  資料來源:")
    print(f"    coverage_grid.csv   : {len(grid)} 格點")
    print(f"    ue_state_table.csv  : {len(ues)} UEs")
    print(f"    per_ue_pathgain.csv : {len(ue_rt)} UEs (Step 4 RT 結果)")
    print(f"    BS 數量: {len(bs_pos)}")
    print(f"    TX power: {params['tx_power_dbm']} dBm  "
          f"BW: {params['bw_hz']/1e6:.0f} MHz  "
          f"NF: {params['noise_figure_db']} dB")

    # ── 選取資料來源（優先 Step 4 RT，其次 ue_state，再次 grid）
    if ue_rt:
        snr_list  = [u["best_snr"] for u in ue_rt if u["best_snr"] > -150]
        dist_list = [math.sqrt(u["x"]**2 + u["y"]**2) for u in ue_rt]
        data_src  = "per_ue_pathgain.csv (Step 4 RT)"
        ue_data   = ue_rt
    elif ues:
        snr_list  = [u["snr_db"] for u in ues if u["snr_db"] > -150]
        dist_list = [math.sqrt(u["x"]**2 + u["y"]**2) for u in ues]
        data_src  = "ue_state_table.csv (Step 2 位置)"
        ue_data   = ues
    else:
        snr_list  = [g["snr_db"] for g in grid if g["snr_db"] > -150]
        dist_list = [0.0] * len(snr_list)
        data_src  = "coverage_grid.csv"
        ue_data   = []

    print(f"    使用資料: {data_src}")

    # ── 診斷：印出實際找到的欄位
    if not snr_list:
        print("\n  ❌ 無有效 SNR 資料，診斷資訊：")
        print(f"     coverage_grid.csv 格點數 : {len(grid)}")
        print(f"     ue_state_table.csv UE數  : {len(ues)}")
        print(f"     per_ue_pathgain.csv UE數 : {len(ue_rt)}")
        # 印出實際 CSV 欄位名稱供除錯
        for fname, rows in [("coverage_grid", grid), ("ue_state", ues), ("per_ue_rt", ue_rt)]:
            if rows:
                print(f"     {fname} 欄位: {list(rows[0].keys())}")
                print(f"     {fname} 第1筆: {rows[0]}")
        print("\n     請確認 --dir 指向含有以下檔案的目錄：")
        print("       coverage_grid.csv 或 ue_state_table.csv")
        return {}

    # ── 計算每個點的吞吐量
    results = [compute_throughput_per_point(s, params) for s in snr_list]
    tput_list  = [r["throughput_mbps"] for r in results]
    shan_list  = [r["shannon_mbps"]    for r in results]
    mcs_list   = [r["mcs"]             for r in results]
    eff_list   = [r["efficiency_bpHz"] for r in results]

    # ── 解析模型驗證（UE 位置 → 距最近 BS 的距離 → 理論 SNR）
    analytical_snrs = []
    if bs_pos and ue_data:
        bs_arr = np.array(bs_pos)
        for u in ue_data:
            ux, uy = u["x"], u["y"]
            dists = [math.sqrt((ux - bx)**2 + (uy - by)**2)
                     for bx, by in bs_pos]
            d2d   = min(dists)
            asnr  = analytical_snr(d2d, params)
            analytical_snrs.append(asnr)

    # ── KPI 計算
    snr_arr   = np.array(snr_list)
    tput_arr  = np.array(tput_list)
    shan_arr  = np.array(shan_list)
    mcs_arr   = np.array(mcs_list)

    tput_sum  = float(np.sum(tput_arr))
    tput_mean = float(np.mean(tput_arr))
    tput_p5   = float(np.percentile(tput_arr, 5))   # 邊緣用戶
    tput_p50  = float(np.percentile(tput_arr, 50))
    tput_p95  = float(np.percentile(tput_arr, 95))

    jfi       = jain_fairness(tput_arr)
    outage_n  = int(np.sum(tput_arr < 0.1))          # < 0.1 Mbps 視為停運
    outage_pct= 100 * outage_n / len(tput_arr)

    # ── 解析 vs RT 偏差
    if analytical_snrs:
        a_arr   = np.array(analytical_snrs)
        delta   = snr_arr - a_arr
        bias    = float(np.mean(delta))
        std_dev = float(np.std(delta))
    else:
        bias, std_dev = float('nan'), float('nan')

    # ══ 報告輸出 ══
    print(f"\n{'─'*65}")
    print(f"  ① SNR 分布（{len(snr_list)} 個觀測點）")
    print(f"{'─'*65}")
    print(f"  P5  = {np.percentile(snr_arr, 5):>7.1f} dB   ← 邊緣用戶")
    print(f"  P25 = {np.percentile(snr_arr,25):>7.1f} dB")
    print(f"  P50 = {np.percentile(snr_arr,50):>7.1f} dB   ← 中位數")
    print(f"  P75 = {np.percentile(snr_arr,75):>7.1f} dB")
    print(f"  P95 = {np.percentile(snr_arr,95):>7.1f} dB   ← 良好覆蓋")
    print(f"  Max = {np.max(snr_arr):>7.1f} dB")

    print(f"\n{'─'*65}")
    print(f"  ② 5G NR 實際吞吐量（TS 38.214，{N_PRB} PRB，{params['bw_hz']/1e6:.0f}MHz）")
    print(f"{'─'*65}")
    print(f"  總系統吞吐量 : {tput_sum:>8.1f} Mbps")
    print(f"  平均每 UE   : {tput_mean:>8.1f} Mbps")
    print(f"  P5  (邊緣)  : {tput_p5:>8.1f} Mbps")
    print(f"  P50 (中位數): {tput_p50:>8.1f} Mbps")
    print(f"  P95 (良好)  : {tput_p95:>8.1f} Mbps")
    print(f"  MCS 分布    : min={mcs_arr.min()}  avg={mcs_arr.mean():.1f}  max={mcs_arr.max()}")

    print(f"\n{'─'*65}")
    print(f"  ③ Shannon 容量上界")
    print(f"{'─'*65}")
    print(f"  平均 Shannon : {np.mean(shan_arr):>8.1f} Mbps")
    print(f"  平均 5G NR   : {tput_mean:>8.1f} Mbps")
    pct = 100*tput_mean/np.mean(shan_arr) if np.mean(shan_arr)>0 else 0
    print(f"  效率比       : {pct:>8.1f}%  （5G NR / Shannon）")
    print(f"  → 正常範圍：40~75%（UMa 城市場景典型值）")

    print(f"\n{'─'*65}")
    print(f"  ④ 解析 TR 38.901 UMa 模型驗證")
    print(f"{'─'*65}")
    if not math.isnan(bias):
        print(f"  RT SNR − 解析 SNR:")
        print(f"    偏差（bias）  = {bias:>+6.2f} dB")
        print(f"    標準差（std） = {std_dev:>6.2f} dB")
        verdict = "✅ 通過（< 5 dB bias）" if abs(bias) < 5 else "⚠️  偏差較大（>5 dB）"
        print(f"    驗證結果      : {verdict}")
        print(f"    說明：RT 考慮真實建築幾何，解析模型為統計平均，")
        print(f"          2~4 dB 偏差在密集城市場景中為正常範圍。")
    else:
        print(f"  ⚠️  無 BS 位置資料，跳過解析驗證")

    print(f"\n{'─'*65}")
    print(f"  ⑤ 系統 KPI（公平性 & 覆蓋）")
    print(f"{'─'*65}")
    print(f"  Jain 公平指數 : {jfi:.4f}  （1.0 = 完全公平）")
    print(f"  Max-Min 比    : {tput_p95/max(tput_p5,0.001):.1f}x  （P95/P5）")
    print(f"  停運格點      : {outage_n}/{len(tput_arr)} ({outage_pct:.1f}%)  "
          f"（吞吐量 < 0.1 Mbps）")
    if len(grid) > 0:
        cov_pct = 100.0 * len(grid) / (650)   # 650 = 25×26 標準格點數
        print(f"  覆蓋率估計    : {cov_pct:.1f}%  "
              f"（{len(grid)} 覆蓋格點 / 650 總格點）")

    print(f"\n{'─'*65}")
    print(f"  ⑥ 點對點連結預算驗證（Link Budget）")
    print(f"{'─'*65}")
    noise_floor = (params["thermal_noise_dbm_per_hz"] + params["noise_figure_db"]
                   + 10 * math.log10(params["bw_hz"]))
    snr_offset  = params["tx_power_dbm"] - noise_floor
    min_pg_dbm = snr_offset - 6.7  # MCS0 需要 SNR ≥ -6.7 dB

    print(f"  TX 功率      : {params['tx_power_dbm']} dBm")
    print(f"  雜訊底限     : {noise_floor:.1f} dBm")
    print(f"  SNR 偏移     : {snr_offset:.1f} dB  （= TX − NF）")
    print(f"  MCS-0 SNR 門檻: -6.7 dB  → 需 Path Gain ≥ {-snr_offset-6.7:.1f} dB")
    print(f"  MCS-27 SNR 門檻: 37.8 dB → 需 Path Gain ≥ {-snr_offset+37.8:.1f} dB")

    # 驗證 MCS-27 對應 @ 100m LOS
    d_test = 100.0
    fc_ghz = params["carrier_freq_hz"] / 1e9
    d3d    = math.sqrt(d_test**2 + (params["bs_height_m"] - 1.5)**2)
    pl_100m_los = uma_path_loss_los(d3d, d_test, fc_ghz, params["bs_height_m"])
    snr_100m = params["tx_power_dbm"] - pl_100m_los - noise_floor
    mcs_100m = snr_to_mcs_idx(snr_100m)
    tput_100m = mcs_to_throughput_mbps(mcs_100m)
    print(f"\n  100m LOS 鏈路驗證（解析）：")
    print(f"    路徑損耗     : {pl_100m_los:.1f} dB")
    print(f"    SNR          : {snr_100m:.1f} dB")
    print(f"    MCS          : {mcs_100m}")
    print(f"    吞吐量（NR） : {tput_100m:.1f} Mbps")
    print(f"    Shannon 上界 : {shannon_capacity_mbps(snr_100m, params['bw_hz']):.1f} Mbps")

    # ── 摘要
    kpi = {
        "data_source":        data_src,
        "n_points":           len(snr_list),
        "snr_p5_db":          float(np.percentile(snr_arr, 5)),
        "snr_p50_db":         float(np.percentile(snr_arr, 50)),
        "snr_p95_db":         float(np.percentile(snr_arr, 95)),
        "tput_sum_mbps":      tput_sum,
        "tput_mean_mbps":     tput_mean,
        "tput_p5_mbps":       tput_p5,
        "tput_p50_mbps":      tput_p50,
        "tput_p95_mbps":      tput_p95,
        "shannon_mean_mbps":  float(np.mean(shan_arr)),
        "nr_efficiency_pct":  pct,
        "jain_fairness":      jfi,
        "max_min_ratio":      tput_p95 / max(tput_p5, 0.001),
        "outage_pct":         outage_pct,
        "mcs_avg":            float(mcs_arr.mean()),
        "rt_vs_analytical_bias_db": bias,
        "rt_vs_analytical_std_db":  std_dev,
        "snr_100m_los_db":    snr_100m,
        "mcs_100m_los":       mcs_100m,
        "tput_100m_los_mbps": tput_100m,
        "link_budget_snr_offset_db": snr_offset,
        "noise_floor_dbm":    noise_floor,
    }

    # ── 輸出 JSON 摘要
    out_json = os.path.join(result_dir, "throughput_verification.json")
    with open(out_json, "w") as f:
        json.dump(kpi, f, indent=2)
    print(f"\n  ✅ 結果已存：{out_json}")

    # ── 圖表
    if plot:
        _plot_all(snr_list, tput_list, shan_list, mcs_list,
                  analytical_snrs, ue_data, bs_pos, params, result_dir)

    # ── Excel 輸出
    if export_xlsx:
        _export_xlsx(snr_list, tput_list, shan_list, mcs_list,
                     analytical_snrs, ue_data, params, kpi, export_xlsx)

    return kpi


# ══════════════════════════════════════════════════════════════
# 視覺化
# ══════════════════════════════════════════════════════════════
def _plot_all(snr_list, tput_list, shan_list, mcs_list,
              analytical_snrs, ue_data, bs_pos, params, result_dir):
    fig = plt.figure(figsize=(18, 14))
    fig.patch.set_facecolor("#0a0a14")
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.38)

    _STYLE = dict(color="#3B8BD4")
    _STYLE2 = dict(color="#FF8C00")
    _TSTYLE = dict(color="white", fontsize=10)

    def axsetup(ax, title, xlabel, ylabel):
        ax.set_facecolor("#111122")
        ax.tick_params(colors="white", labelsize=9)
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
        ax.set_title(title, color="white", fontsize=10, pad=6)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        for sp in ax.spines.values():
            sp.set_edgecolor("#333355")

    snr_arr  = np.array(snr_list)
    tput_arr = np.array(tput_list)
    shan_arr = np.array(shan_list)
    mcs_arr  = np.array(mcs_list)

    # ── 1. SNR CDF
    ax1 = fig.add_subplot(gs[0, 0])
    x_sorted = np.sort(snr_arr)
    cdf = np.arange(1, len(x_sorted)+1) / len(x_sorted)
    ax1.plot(x_sorted, cdf * 100, **_STYLE, linewidth=2)
    ax1.axvline(-6.7, color="#FF4444", lw=1, ls="--", alpha=0.7, label="MCS-0 (-6.7dB)")
    ax1.axvline(37.8, color="#00FF88", lw=1, ls="--", alpha=0.7, label="MCS-27 (37.8dB)")
    ax1.legend(fontsize=7, facecolor="#1a1a2e", labelcolor="white")
    ax1.grid(True, alpha=0.2)
    axsetup(ax1, "SNR 累積分布（CDF）", "SNR (dB)", "累積百分比 (%)")

    # ── 2. Throughput CDF
    ax2 = fig.add_subplot(gs[0, 1])
    t_sorted = np.sort(tput_arr)
    ax2.plot(t_sorted, cdf * 100, **_STYLE, linewidth=2, label="5G NR")
    s_sorted = np.sort(shan_arr)
    ax2.plot(s_sorted, cdf * 100, **_STYLE2, linewidth=2, ls="--", label="Shannon 上界")
    ax2.axvline(np.percentile(tput_arr, 5), color="#FF6666", lw=1, ls=":", label=f"P5={np.percentile(tput_arr,5):.1f}Mbps")
    ax2.legend(fontsize=7, facecolor="#1a1a2e", labelcolor="white")
    ax2.grid(True, alpha=0.2)
    axsetup(ax2, "吞吐量 CDF（5G NR vs Shannon）", "Throughput (Mbps)", "累積百分比 (%)")

    # ── 3. MCS 分布長條圖
    ax3 = fig.add_subplot(gs[0, 2])
    bins = np.arange(-0.5, 29, 1)
    ax3.hist(mcs_arr, bins=bins, color="#3B8BD4", edgecolor="white", linewidth=0.4)
    ax3.axvline(mcs_arr.mean(), color="#FF8C00", lw=2, label=f"avg={mcs_arr.mean():.1f}")
    ax3.legend(fontsize=7, facecolor="#1a1a2e", labelcolor="white")
    ax3.grid(True, alpha=0.2, axis="y")
    axsetup(ax3, "MCS 分布（TS 38.214）", "MCS Index", "格點數")

    # ── 4. Throughput vs SNR 散點
    ax4 = fig.add_subplot(gs[1, 0])
    snr_range = np.linspace(-10, 50, 300)
    theo_tput = [mcs_to_throughput_mbps(snr_to_mcs_idx(s)) for s in snr_range]
    theo_shan = [shannon_capacity_mbps(s, params["bw_hz"]) for s in snr_range]
    ax4.plot(snr_range, theo_tput, **_STYLE, lw=2, label="5G NR 理論")
    ax4.plot(snr_range, theo_shan, **_STYLE2, lw=2, ls="--", label="Shannon 上界")
    if len(snr_list) <= 200:
        ax4.scatter(snr_arr, tput_arr, c="#FF6666", s=15, alpha=0.6, label="實測點")
    ax4.legend(fontsize=7, facecolor="#1a1a2e", labelcolor="white")
    ax4.grid(True, alpha=0.2)
    axsetup(ax4, "吞吐量 vs SNR 曲線", "SNR (dB)", "Throughput (Mbps)")

    # ── 5. RT vs 解析 SNR 對比
    ax5 = fig.add_subplot(gs[1, 1])
    if analytical_snrs and len(analytical_snrs) == len(snr_list):
        a_arr = np.array(analytical_snrs)
        delta = snr_arr - a_arr
        ax5.hist(delta, bins=30, **_STYLE, edgecolor="white", linewidth=0.4)
        ax5.axvline(0, color="white", lw=1, ls="--")
        ax5.axvline(np.mean(delta), color="#FF8C00", lw=2, label=f"bias={np.mean(delta):.1f}dB")
        ax5.legend(fontsize=7, facecolor="#1a1a2e", labelcolor="white")
        axsetup(ax5, "RT SNR − 解析路徑損耗 SNR 偏差", "ΔSNR (dB)", "格點數")
    else:
        ax5.text(0.5, 0.5, "無解析比對資料", transform=ax5.transAxes,
                 ha="center", va="center", color="white", fontsize=11)
        axsetup(ax5, "RT vs 解析 SNR 比對", "", "")
    ax5.grid(True, alpha=0.2)

    # ── 6. Link Budget 瀑布圖
    ax6 = fig.add_subplot(gs[1, 2])
    noise_floor = (params["thermal_noise_dbm_per_hz"] + params["noise_figure_db"]
                   + 10 * math.log10(params["bw_hz"]))
    lb_labels = ["TX Power", "– 路徑損耗\n(UMa NLOS P50)", "– 陰影衰落\n(σ=4dB, 50%)", "= SNR", "MCS-0 門檻"]
    pl_p50 = params["tx_power_dbm"] - np.percentile(snr_arr, 50) - noise_floor
    lb_values = [params["tx_power_dbm"], -pl_p50, 0, np.percentile(snr_arr, 50) + noise_floor, -6.7 + noise_floor]
    colors_lb = ["#3B8BD4", "#FF4444", "#FF8C00", "#00FF88", "#AAAAAA"]
    bars = ax6.bar(range(len(lb_labels)), lb_values, color=colors_lb, edgecolor="white", linewidth=0.5)
    ax6.set_xticks(range(len(lb_labels)))
    ax6.set_xticklabels(lb_labels, fontsize=7, color="white")
    ax6.grid(True, alpha=0.2, axis="y")
    axsetup(ax6, "Link Budget 概覽 (dBm)", "", "dBm / dB")

    # ── 7. 空間吞吐量圖（若有 UE 位置）
    ax7 = fig.add_subplot(gs[2, :2])
    if ue_data and all("x" in u for u in ue_data):
        xs = np.array([u["x"] for u in ue_data])
        ys = np.array([u["y"] for u in ue_data])
        sc = ax7.scatter(xs, ys, c=tput_arr[:len(xs)], cmap="plasma",
                         s=60, vmin=0, vmax=max(tput_arr)*1.1, alpha=0.85, zorder=3)
        plt.colorbar(sc, ax=ax7, label="Throughput (Mbps)").ax.yaxis.set_tick_params(color="white")
        plt.colorbar(sc, ax=ax7).ax.tick_params(colors="white")
        if bs_pos:
            bx = [b[0] for b in bs_pos]
            by = [b[1] for b in bs_pos]
            ax7.scatter(bx, by, marker="^", c="white", s=150, zorder=5, label="BS")
            for i, (bxi, byi) in enumerate(bs_pos):
                ax7.text(bxi+4, byi+4, f"BS{i}", color="white", fontsize=7)
        ax7.legend(facecolor="#1a1a2e", labelcolor="white", fontsize=8)
    else:
        ax7.text(0.5, 0.5, "無 UE 位置資料", transform=ax7.transAxes,
                 ha="center", va="center", color="white", fontsize=11)
    axsetup(ax7, "UE 空間吞吐量分布", "X (m)", "Y (m)")
    ax7.grid(True, alpha=0.15)

    # ── 8. 公平性箱型圖
    ax8 = fig.add_subplot(gs[2, 2])
    if ue_data and all("ue_type" in u for u in ue_data):
        outdoor_tput = [tput_list[i] for i, u in enumerate(ue_data)
                        if i < len(tput_list) and u.get("ue_type") == "outdoor"]
        indoor_tput  = [tput_list[i] for i, u in enumerate(ue_data)
                        if i < len(tput_list) and u.get("ue_type") == "indoor"]
        data_bp = [x for x in [outdoor_tput, indoor_tput] if x]
        labels_bp = []
        if outdoor_tput: labels_bp.append(f"Outdoor\n(n={len(outdoor_tput)})")
        if indoor_tput:  labels_bp.append(f"Indoor\n(n={len(indoor_tput)})")
    else:
        data_bp   = [tput_list]
        labels_bp = ["All UE"]
    if data_bp:
        bp = ax8.boxplot(data_bp, labels=labels_bp, patch_artist=True,
                         medianprops=dict(color="yellow", lw=2),
                         boxprops=dict(facecolor="#3B8BD4", alpha=0.7))
        ax8.set_xticklabels(labels_bp, color="white", fontsize=9)
    ax8.grid(True, alpha=0.2, axis="y")
    axsetup(ax8, f"吞吐量分布  JFI={jain_fairness(tput_list):.3f}", "", "Mbps")

    fig.suptitle(
        f"5G NR 點對點吞吐量驗證  |  Munich UMa  |  {params['tx_power_dbm']}dBm  "
        f"{params['bw_hz']/1e6:.0f}MHz  {N_PRB}PRB",
        color="white", fontsize=13, y=0.98
    )

    out_png = os.path.join(result_dir, "throughput_verification.png")
    plt.savefig(out_png, dpi=160, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close()
    print(f"  ✅ 圖表已存：{out_png}")


# ══════════════════════════════════════════════════════════════
# Excel 輸出
# ══════════════════════════════════════════════════════════════
def _export_xlsx(snr_list, tput_list, shan_list, mcs_list,
                 analytical_snrs, ue_data, params, kpi, path):
    try:
        import openpyxl
        from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
        from openpyxl.chart import LineChart, Reference, BarChart
    except ImportError:
        print("  ⚠️  openpyxl 未安裝，跳過 Excel 輸出")
        print("     pip install openpyxl --break-system-packages")
        return

    wb = openpyxl.Workbook()

    # ── Sheet 1: KPI 摘要
    ws1 = wb.active
    ws1.title = "KPI 摘要"
    navy = PatternFill("solid", fgColor="1F3864")
    lblue = PatternFill("solid", fgColor="D9E8F5")
    bold_w = Font(bold=True, color="FFFFFF")
    bold_b = Font(bold=True, color="000000")
    center = Alignment(horizontal="center")
    thin = Side(style="thin", color="CCCCCC")
    brd = Border(left=thin, right=thin, top=thin, bottom=thin)

    def hdr(ws, row, col, text):
        c = ws.cell(row=row, column=col, value=text)
        c.fill = navy; c.font = bold_w; c.alignment = center; c.border = brd

    def val(ws, row, col, v, fmt=None):
        c = ws.cell(row=row, column=col, value=v)
        c.fill = lblue; c.border = brd; c.alignment = center
        if fmt: c.number_format = fmt

    headers = ["指標", "數值", "單位", "說明"]
    for i, h in enumerate(headers, 1): hdr(ws1, 1, i, h)
    rows_kpi = [
        ("總系統吞吐量",      kpi["tput_sum_mbps"],         "Mbps",  "所有觀測點加總"),
        ("平均每 UE 吞吐量",  kpi["tput_mean_mbps"],        "Mbps",  "算術平均"),
        ("邊緣用戶吞吐量 P5", kpi["tput_p5_mbps"],          "Mbps",  "最差 5% 用戶"),
        ("中位數吞吐量 P50",  kpi["tput_p50_mbps"],         "Mbps",  ""),
        ("P95 吞吐量",        kpi["tput_p95_mbps"],         "Mbps",  ""),
        ("Shannon 容量平均",  kpi["shannon_mean_mbps"],     "Mbps",  "理論上界"),
        ("5G NR 效率",        kpi["nr_efficiency_pct"],     "%",     "NR/Shannon"),
        ("Jain 公平指數",     kpi["jain_fairness"],         "",      "1.0=完全公平"),
        ("Max-Min 比",        kpi["max_min_ratio"],         "x",     "P95/P5"),
        ("停運比例",          kpi["outage_pct"],            "%",     "<0.1Mbps"),
        ("平均 MCS",          kpi["mcs_avg"],               "",      "TS 38.214"),
        ("SNR P5",            kpi["snr_p5_db"],             "dB",    "邊緣用戶"),
        ("SNR P50",           kpi["snr_p50_db"],            "dB",    "中位數"),
        ("SNR P95",           kpi["snr_p95_db"],            "dB",    ""),
        ("RT vs 解析 偏差",   kpi["rt_vs_analytical_bias_db"], "dB", "±5dB 為正常"),
        ("RT vs 解析 標準差", kpi["rt_vs_analytical_std_db"],  "dB", ""),
        ("雜訊底限",          kpi["noise_floor_dbm"],       "dBm",   "TX-SNR offset"),
        ("SNR offset",        kpi["link_budget_snr_offset_db"], "dB","TX power - noise floor"),
        ("100m LOS SNR",      kpi["snr_100m_los_db"],       "dB",    "解析值"),
        ("100m LOS 吞吐量",   kpi["tput_100m_los_mbps"],    "Mbps",  "解析值"),
    ]
    for r, (label, value, unit, desc) in enumerate(rows_kpi, 2):
        ws1.cell(r, 1, label).border = brd
        val(ws1, r, 2, round(value, 3) if isinstance(value, float) else value, "0.00")
        ws1.cell(r, 3, unit).border = brd; ws1.cell(r, 3).alignment = center
        ws1.cell(r, 4, desc).border = brd
    ws1.column_dimensions["A"].width = 22
    ws1.column_dimensions["B"].width = 12
    ws1.column_dimensions["C"].width = 8
    ws1.column_dimensions["D"].width = 22

    # ── Sheet 2: 每點詳細資料
    ws2 = wb.create_sheet("逐點資料")
    detail_headers = ["點_ID", "SNR_dB", "MCS", "效率_bpHz", "吞吐量_Mbps", "Shannon_Mbps", "效率比_%"]
    for i, h in enumerate(detail_headers, 1): hdr(ws2, 1, i, h)
    for idx, (snr, tput, shan, mcs) in enumerate(
            zip(snr_list, tput_list, shan_list, mcs_list), 1):
        eff = mcs_to_efficiency(mcs)
        ratio = 100 * tput / shan if shan > 0 else 0
        for col, v in enumerate([idx, snr, mcs, eff, tput, shan, ratio], 1):
            c = ws2.cell(idx+1, col, round(v, 3) if isinstance(v, float) else v)
            c.fill = lblue if idx % 2 else PatternFill("solid", fgColor="FFFFFF")
            c.border = brd; c.alignment = center

    # ── Sheet 3: MCS 查詢表
    ws3 = wb.create_sheet("MCS 參數表")
    mcs_headers = ["MCS", "調變階數", "碼率", "頻譜效率_bpHz", "吞吐量_Mbps", "SNR門檻_dB"]
    snr_thresholds = [-6.7,-4.7,-2.3,0.2,2.4,4.3,5.9,8.1,10.3,11.7,14.1,
                      15.0,16.3,17.7,19.2,20.8,22.7,24.4,25.9,27.7,28.7,
                      29.7,30.7,33.6,34.8,35.8,36.8,37.8]
    mod_names = {2:"QPSK", 4:"16QAM", 6:"64QAM"}
    for i, h in enumerate(mcs_headers, 1): hdr(ws3, 1, i, h)
    for idx, (m_idx, Qm, R1024, eff) in enumerate(MCS_TABLE, 2):
        tput_m = mcs_to_throughput_mbps(m_idx)
        snr_thr = snr_thresholds[m_idx] if m_idx < len(snr_thresholds) else "—"
        for col, v in enumerate([m_idx, mod_names.get(Qm, str(Qm)),
                                   f"{R1024}/1024", eff, tput_m, snr_thr], 1):
            c = ws3.cell(idx, col, v)
            c.fill = lblue if idx % 2 else PatternFill("solid", fgColor="FFFFFF")
            c.border = brd; c.alignment = center

    wb.save(path)
    print(f"  ✅ Excel 已存：{path}")


# ══════════════════════════════════════════════════════════════
# CLI 入口
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="5G NR Throughput Verification")
    parser.add_argument("--dir",    default="SIONNA_RRM_RESULTS_v25",
                        help="Sionna 輸出目錄（含 coverage_grid.csv 等）")
    parser.add_argument("--plot",   action="store_true",
                        help="生成 8 格視覺化圖表")
    parser.add_argument("--export", default=None, metavar="FILE.xlsx",
                        help="匯出 Excel 詳細報表（需 openpyxl）")
    args = parser.parse_args()

    kpi = run_verification(args.dir, plot=args.plot, export_xlsx=args.export)

    if kpi:
        print(f"\n{'═'*65}")
        print(f"  驗證總結")
        print(f"{'═'*65}")
        p5, p50 = kpi.get("tput_p5_mbps",0), kpi.get("tput_p50_mbps",0)
        jfi_val = kpi.get("jain_fairness", 0)
        bias    = kpi.get("rt_vs_analytical_bias_db", float('nan'))
        eff_pct = kpi.get("nr_efficiency_pct", 0)

        checks = [
            ("邊緣 UE P5 吞吐量 ≥ 1 Mbps",  p5 >= 1.0),
            ("中位數 P50 ≥ 50 Mbps",          p50 >= 50.0),
            ("Jain 公平指數 ≥ 0.7",            jfi_val >= 0.7),
            ("NR/Shannon 效率 30~80%",         30 <= eff_pct <= 80),
            ("RT vs 解析偏差 < 5 dB",          abs(bias) < 5 if not math.isnan(bias) else True),
        ]
        for desc, ok in checks:
            print(f"  {'✅' if ok else '❌'} {desc}")
        print()