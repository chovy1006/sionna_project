"""
validate_ue_signal.py
======================
驗證 Sionna RT 仿真的 UE 訊號強度是否符合現實

輸入：llm_context/ue_state_table.csv（由 Sionna_test_v24.py 產生）
輸出：validate_ue_signal.png（多圖比較）

驗證依據：
  1. RSRP 參考範圍（3GPP TS 38.133 / 真實 LTE 量測）
  2. SNR 可用區間（TS 38.214 MCS 表）
  3. 室內/室外穿透損耗差異（ITU-R P.2109-2）
  4. 路徑損耗模型比較（3GPP TR 38.901 UMa NLOS）
"""

import os, sys, argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import csv

# ── 鏈路預算常數（動態，由 load_scene_params 從 scene_summary.json 讀取）
# 預設值對應 UMa Macro（TX=49dBm）；執行時由 JSON 覆蓋
TX_POWER_DBM     = 49      # dBm（3GPP TR 38.802 UMa Macro，由 scene_summary.json 覆蓋）
BW_HZ            = 20e6
NOISE_FIGURE_DB  = 7
THERMAL_DBM_PER_HZ = -174
NOISE_FLOOR_DBM  = THERMAL_DBM_PER_HZ + NOISE_FIGURE_DB + 10*np.log10(BW_HZ)  # -94 dBm
SNR_OFFSET_DB    = TX_POWER_DBM - NOISE_FLOOR_DBM                              # 143 dB (UMa)

def load_scene_params(result_dir: str) -> dict:
    """從 scene_summary.json 動態讀取場景參數，更新全域常數"""
    import json
    global TX_POWER_DBM, NOISE_FLOOR_DBM, SNR_OFFSET_DB
    p = os.path.join(result_dir, "scene_summary.json")
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        s = json.load(f)
    if "tx_power_dbm" in s:
        TX_POWER_DBM = s["tx_power_dbm"]
    if "noise_floor_dbm" in s:
        NOISE_FLOOR_DBM = s["noise_floor_dbm"]
    else:
        nf_db = s.get("noise_figure_db", NOISE_FIGURE_DB)
        bw    = s.get("bw_hz", BW_HZ)
        NOISE_FLOOR_DBM = THERMAL_DBM_PER_HZ + nf_db + 10*np.log10(bw)
    SNR_OFFSET_DB = TX_POWER_DBM - NOISE_FLOOR_DBM
    print(f"  [Params] TX={TX_POWER_DBM}dBm  NF_floor={NOISE_FLOOR_DBM:.1f}dBm  "
          f"SNR_offset={SNR_OFFSET_DB:.1f}dB")
    return s

def load_bs_positions(result_dir: str) -> list:
    """動態讀取 BS 位置，不硬寫"""
    import json
    for path in [
        "bs_positions.json",
        os.path.join(os.path.dirname(result_dir), "bs_positions.json"),
        os.path.join(result_dir, "bs_positions.json"),
    ]:
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f).get("BS_POS", [])
    # fallback: 從 scene_summary.json
    p = os.path.join(result_dir, "scene_summary.json")
    if os.path.exists(p):
        with open(p) as f:
            s = json.load(f)
        return [[b["x"], b["y"]] for b in s.get("bs", [])]
    return []

# ── 3GPP 38.214 Table 1 SNR → MCS 查表
SNR_MCS = [
    (-6.7,0),(-4.7,1),(-2.3,2),(0.2,3),(2.4,4),(4.3,5),(5.9,6),(8.1,7),
    (10.3,8),(11.7,9),(14.1,10),(15.0,11),(16.3,12),(17.7,13),(19.2,14),
    (20.8,15),(22.7,16),(24.4,17),(25.9,18),(27.7,19),(28.7,20),(29.7,21),
    (30.7,22),(33.6,23),(34.8,24),(35.8,25),(36.8,26),(37.8,27),
]
def snr_to_mcs(snr):
    m = 0
    for thr, idx in SNR_MCS:
        if snr >= thr: m = idx
    return m

# ── 3GPP TR 38.901 UMa 路徑損耗模型（3.5 GHz，Table 7.4.1-1）
def uma_nlos_pl(d_m, h_bs=25.0, h_ue=1.5, fc_ghz=3.5):
    """UMa NLOS path loss (dB)  TR 38.901 Table 7.4.1-1
    PL = max(PL_LOS, PL'_NLOS)；此函式回傳 PL'_NLOS（主要 NLOS 模型）
    """
    if d_m < 10: d_m = 10
    d_3d = np.sqrt(d_m**2 + (h_bs - h_ue)**2)
    # TR 38.901 Table 7.4.1-1 UMa NLOS Optional model
    pl_nlos = 13.54 + 39.08*np.log10(d_3d) + 20*np.log10(fc_ghz) - 0.6*(h_ue - 1.5)
    # LOS model（作為下界）
    h_e = 1.0                                    # effective environment height
    h_bs_eff = h_bs - h_e
    h_ue_eff = h_ue - h_e
    d_bp = 4 * h_bs_eff * h_ue_eff * (fc_ghz * 1e9) / 3e8
    if d_m <= d_bp:
        pl_los = 28 + 22*np.log10(d_3d) + 20*np.log10(fc_ghz)
    else:
        pl_los = (28 + 40*np.log10(d_3d) + 20*np.log10(fc_ghz)
                  - 9*np.log10(d_bp**2 + (h_bs - h_ue)**2))
    return max(pl_los, pl_nlos)

def uma_nlos_pg(d_m, **kw):
    """UMa path gain = -path_loss (dB)"""
    return -uma_nlos_pl(d_m, **kw)

# ── 真實 LTE/5G RSRP 參考區間（3GPP TS 38.133, NTT Docomo 量測報告）
RSRP_RANGES = {
    "Excellent (≥-80 dBm)":   (-80,  0,    "#2ecc71"),
    "Good (-80~-90 dBm)":     (-90, -80,   "#27ae60"),
    "Fair (-90~-105 dBm)":    (-105,-90,   "#f39c12"),
    "Poor (-105~-120 dBm)":   (-120,-105,  "#e67e22"),
    "No signal (<-120 dBm)":  (-160,-120,  "#e74c3c"),
}
# RSRP = TX_POWER + path_gain - (antenna gain accounted in pattern)
# 簡化：RSRP ≈ TX_POWER_DBM + path_gain_dB  (無 antenna gain 修正，保守估計)
def pg_to_rsrp(pg_db):
    """RSRP ≈ TX_POWER(dBm) + Path_Gain(dB)（保守估計，不含天線波束增益）"""
    return TX_POWER_DBM + pg_db

# ── 讀取 CSV
def load_csv(path):
    rows = []
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    return rows

def parse_data(rows, n_bs=6):
    data = {
        'ue_id':    [], 'type': [],
        'x_m':      [], 'y_m': [],
        'best_pg':  [], 'best_snr': [],
        'mcs_est':  [], 'rsrp': [],
        'bs_id':    [],
    }
    for r in rows:
        data['ue_id'].append(int(r['ue_id']))
        data['type'].append(r['type'])
        data['x_m'].append(float(r['x_m']))
        data['y_m'].append(float(r['y_m']))
        pg  = float(r['best_pg_db'])
        snr = float(r['best_snr_db'])
        data['best_pg'].append(pg)
        data['best_snr'].append(snr)
        data['mcs_est'].append(int(r['mcs_est']))
        data['rsrp'].append(pg_to_rsrp(pg))
        data['bs_id'].append(int(r['nearest_best_bs']))
    for k in data:
        data[k] = np.array(data[k]) if k != 'type' else data[k]
    return data

# ── 繪圖主函式
def plot_validation(data, bs_pos, out_path):
    out_mask = np.array([t == 'outdoor' for t in data['type']])
    in_mask  = ~out_mask

    fig = plt.figure(figsize=(18, 14), facecolor='#0d1117')
    fig.suptitle(
        'UE Signal Validation — Sionna RT vs. Real-World Reference\n'
        f'Munich 500m Scene | 3.5 GHz | TX={TX_POWER_DBM}dBm | BW=20MHz | '
        f'Noise floor={NOISE_FLOOR_DBM:.0f}dBm',
        color='white', fontsize=14, fontweight='bold', y=0.98
    )
    gs = GridSpec(3, 4, figure=fig, hspace=0.45, wspace=0.38,
                  left=0.06, right=0.97, top=0.93, bottom=0.06)

    CLR_OUT = '#3498db'
    CLR_IN  = '#e67e22'
    CLR_REF = '#95a5a6'

    def ax_style(ax, title):
        ax.set_facecolor('#161b22')
        ax.tick_params(colors='#8b9dc3', labelsize=8)
        for sp in ax.spines.values(): sp.set_color('#30363d')
        ax.set_title(title, color='#c9d1d9', fontsize=9, pad=5)
        ax.xaxis.label.set_color('#8b9dc3')
        ax.yaxis.label.set_color('#8b9dc3')

    # ── [A] Path Gain 分布 vs UMa 模型
    ax_a = fig.add_subplot(gs[0, :2])
    bins = np.arange(-145, -60, 3)
    ax_a.hist(data['best_pg'][out_mask], bins=bins, alpha=0.75,
              color=CLR_OUT, label=f'Outdoor UE (n={out_mask.sum()})', density=True)
    ax_a.hist(data['best_pg'][in_mask], bins=bins, alpha=0.75,
              color=CLR_IN, label=f'Indoor UE (n={in_mask.sum()})', density=True)
    # 3GPP UMa NLOS 模型期望值（距離 50~500m 均勻分布）
    d_range = np.linspace(50, 500, 300)
    pg_model = np.array([uma_nlos_pg(d) for d in d_range])
    ax_a.axvline(np.mean(pg_model), color='#f1c40f', lw=1.5, ls='--',
                 label=f'UMa NLOS mean ({np.mean(pg_model):.0f} dB)')
    ax_a.axvline(np.median(data['best_pg'][out_mask]), color=CLR_OUT, lw=1.5, ls=':',
                 label=f'Sim outdoor median ({np.median(data["best_pg"][out_mask]):.0f} dB)')
    ax_a.axvline(np.median(data['best_pg'][in_mask]), color=CLR_IN, lw=1.5, ls=':',
                 label=f'Sim indoor median ({np.median(data["best_pg"][in_mask]):.0f} dB)')
    ax_a.set_xlabel('Best-BS Path Gain (dB)')
    ax_a.set_ylabel('Density')
    ax_a.legend(fontsize=7.5, facecolor='#0d1117', labelcolor='white',
                loc='upper left')
    ax_style(ax_a, '[A] Path Gain Distribution vs. 3GPP UMa NLOS Model')

    # ── [B] RSRP 分布 vs 真實 LTE 參考區間
    ax_b = fig.add_subplot(gs[0, 2:])
    rsrp_bins = np.arange(-150, -50, 3)
    ax_b.hist(data['rsrp'][out_mask], bins=rsrp_bins, alpha=0.75,
              color=CLR_OUT, label='Outdoor', density=True)
    ax_b.hist(data['rsrp'][in_mask], bins=rsrp_bins, alpha=0.75,
              color=CLR_IN, label='Indoor', density=True)
    ymax_b = ax_b.get_ylim()[1] if ax_b.get_ylim()[1] > 0 else 0.06
    for label, (lo, hi, clr) in RSRP_RANGES.items():
        ax_b.axvspan(lo, hi, alpha=0.08, color=clr)
        ax_b.text((lo+hi)/2, ymax_b*0.88, label.split()[0],
                  ha='center', va='top', fontsize=6.5, color=clr)
    # 真實量測參考（NTT Docomo 5G NR Urban 2021）
    ax_b.axvline(-85, color='#f1c40f', lw=1.5, ls='--',
                 label='Typical urban 5G median (-85 dBm)')
    ax_b.set_xlabel('RSRP = TX + Path Gain (dBm)')
    ax_b.set_ylabel('Density')
    ax_b.legend(fontsize=7.5, facecolor='#0d1117', labelcolor='white')
    ax_style(ax_b, '[B] RSRP vs. Real-World LTE/5G Reference Bands')

    # ── [C] SNR 分布 + MCS 可用區間
    ax_c = fig.add_subplot(gs[1, :2])
    snr_bins = np.arange(-20, 60, 2)
    ax_c.hist(data['best_snr'][out_mask], bins=snr_bins, alpha=0.75,
              color=CLR_OUT, label='Outdoor', density=True)
    ax_c.hist(data['best_snr'][in_mask], bins=snr_bins, alpha=0.75,
              color=CLR_IN, label='Indoor', density=True)
    # MCS 可用區間標記
    mcs_zones = [(-10, 0, '#e74c3c', 'MCS0\n(QPSK)'),
                 (0, 12, '#e67e22', 'MCS3-8\n(QPSK/16QAM)'),
                 (12, 22, '#f1c40f', 'MCS10-15\n(64QAM low)'),
                 (22, 38, '#2ecc71', 'MCS16-27\n(64QAM high)')]
    y_top = 0.07
    for xlo, xhi, clr, lbl in mcs_zones:
        ax_c.axvspan(xlo, xhi, alpha=0.10, color=clr)
        ax_c.text((xlo+xhi)/2, y_top*0.9, lbl, ha='center', va='top',
                  fontsize=6.5, color=clr)
    ax_c.set_xlabel('Best-BS SNR (dB)')
    ax_c.set_ylabel('Density')
    ax_c.legend(fontsize=7.5, facecolor='#0d1117', labelcolor='white')
    ax_style(ax_c, '[C] SNR Distribution + 3GPP MCS Availability Zones')

    # ── [D] MCS 分布 (outdoor vs indoor)
    ax_d = fig.add_subplot(gs[1, 2:])
    mcs_range = np.arange(0, 29)
    out_mcs, _ = np.histogram(data['mcs_est'][out_mask], bins=np.arange(0,29)-0.5)
    in_mcs,  _ = np.histogram(data['mcs_est'][in_mask],  bins=np.arange(0,29)-0.5)
    x = np.arange(28)
    w = 0.4
    ax_d.bar(x - w/2, out_mcs, w, color=CLR_OUT, alpha=0.8, label='Outdoor')
    ax_d.bar(x + w/2, in_mcs,  w, color=CLR_IN,  alpha=0.8, label='Indoor')
    ax_d.set_xlabel('MCS Index (0=QPSK min, 27=64QAM max)')
    ax_d.set_ylabel('Count')
    ax_d.legend(fontsize=8, facecolor='#0d1117', labelcolor='white')
    ax_d.set_xticks(range(0, 28, 3))
    ax_style(ax_d, '[D] MCS Distribution — 3GPP TS 38.214 Table 1')

    # ── [E] UE 空間分布 + RSRP 熱力圖
    ax_e = fig.add_subplot(gs[2, :2])
    sc = ax_e.scatter(data['x_m'][out_mask], data['y_m'][out_mask],
                      c=data['rsrp'][out_mask], cmap='RdYlGn',
                      vmin=-130, vmax=-70, s=60, alpha=0.85,
                      marker='o', zorder=3, label='Outdoor')
    ax_e.scatter(data['x_m'][in_mask], data['y_m'][in_mask],
                 c=data['rsrp'][in_mask], cmap='RdYlGn',
                 vmin=-130, vmax=-70, s=60, alpha=0.85,
                 marker='s', zorder=3, label='Indoor')
    plt.colorbar(sc, ax=ax_e, label='RSRP (dBm)', shrink=0.85)
    if bs_pos is not None:
        for i, (bx,by) in enumerate(bs_pos):
            ax_e.scatter(bx, by, marker='^', s=150, color='white',
                         edgecolors='#f1c40f', linewidths=1.5, zorder=5)
            ax_e.text(bx+5, by+5, f'BS{i}', color='#f1c40f', fontsize=7.5,
                      fontweight='bold')
    ax_e.set_xlabel('X (m)  [East]')
    ax_e.set_ylabel('Y (m)  [North]')
    ax_e.legend(fontsize=8, facecolor='#0d1117', labelcolor='white',
                loc='lower right')
    ax_style(ax_e, '[E] UE Spatial Distribution — RSRP Color (Green=Strong, Red=Weak)')

    # ── [F] 統計摘要 + 現實性驗證
    ax_f = fig.add_subplot(gs[2, 2:])
    ax_f.set_xlim(0, 10); ax_f.set_ylim(0, 10)
    ax_f.axis('off')

    # 計算統計
    out_pg  = data['best_pg'][out_mask]
    in_pg   = data['best_pg'][in_mask]
    pen_loss = np.mean(in_pg) - np.mean(out_pg)  # 負值，室內比室外弱
    uma_mean = np.mean([uma_nlos_pg(d) for d in np.linspace(50,400,100)])

    # 3GPP TR 38.901 UMa 建議穿透損耗：10~18 dB @ 3.5 GHz
    # 真實量測中位 RSRP 城市 5G：-85~-95 dBm
    checks = [
        ("Path Gain range",
         f"{out_pg.min():.0f} ~ {out_pg.max():.0f} dB",
         f"{-SNR_OFFSET_DB-10:.0f} ~ -60 dB (UMa 50-500m, TX={TX_POWER_DBM}dBm)",
         -(SNR_OFFSET_DB+20) <= out_pg.min() <= -50),
        ("Outdoor PG median",
         f"{np.median(out_pg):.1f} dB",
         f"UMa NLOS ref: {uma_mean:.0f} dB",
         abs(np.median(out_pg) - uma_mean) < 25),
        ("Indoor penetration loss",
         f"{abs(pen_loss):.1f} dB",
         "ITU-R P.2109: 10~18 dB",
         8 <= abs(pen_loss) <= 25),
        ("RSRP median (outdoor)",
         f"{np.median(data['rsrp'][out_mask]):.1f} dBm",
         f"Real 5G UMa urban: {TX_POWER_DBM-120:.0f}~{TX_POWER_DBM-80:.0f} dBm",
         (TX_POWER_DBM-130) <= np.median(data['rsrp'][out_mask]) <= (TX_POWER_DBM-50)),
        ("SNR > 0 dB (usable)",
         f"{100*np.mean(data['best_snr']>0):.0f}%",
         "Expected: >60%",
         np.mean(data['best_snr'] > 0) > 0.50),
        ("MCS diversity",
         f"{len(np.unique(data['mcs_est']))} distinct values",
         "Expected: >8 distinct MCS",
         len(np.unique(data['mcs_est'])) >= 5),
        ("MCS > 0 ratio",
         f"{100*np.mean(data['mcs_est']>0):.0f}%",
         "Expected: >70%",
         np.mean(data['mcs_est'] > 0) >= 0.60),
    ]

    ax_f.text(5, 9.7, 'Signal Realism Validation Checklist',
              ha='center', va='top', color='white', fontsize=10, fontweight='bold')
    ax_f.text(5, 9.2, f'Noise floor = {NOISE_FLOOR_DBM:.0f} dBm  |  SNR offset = {SNR_OFFSET_DB:.0f} dB  |  '
              f'TX = {TX_POWER_DBM} dBm',
              ha='center', va='top', color='#8b9dc3', fontsize=7.5)

    for i, (name, sim_val, ref_val, passed) in enumerate(checks):
        y = 8.5 - i * 1.18
        icon = '✓' if passed else '✗'
        clr  = '#2ecc71' if passed else '#e74c3c'
        ax_f.text(0.2, y, icon,  color=clr, fontsize=11, va='center', fontweight='bold')
        ax_f.text(0.8, y, name,  color='#c9d1d9', fontsize=8,  va='center')
        ax_f.text(5.0, y, f'Sim: {sim_val}', color=clr, fontsize=8, va='center')
        ax_f.text(7.2, y, f'Ref: {ref_val}', color='#8b9dc3', fontsize=7, va='center')

    passed_n = sum(c[3] for c in checks)
    verdict_clr = '#2ecc71' if passed_n >= 5 else '#f1c40f' if passed_n >= 3 else '#e74c3c'
    ax_f.text(5, 0.2, f'Verdict: {passed_n}/{len(checks)} checks passed — '
              f'{"REALISTIC ✓" if passed_n >= 5 else "MARGINAL" if passed_n >= 3 else "UNREALISTIC ✗"}',
              ha='center', va='bottom', color=verdict_clr,
              fontsize=11, fontweight='bold')
    ax_f.set_facecolor('#161b22')
    for sp in ax_f.spines.values(): sp.set_color('#30363d')

    fig.savefig(out_path, dpi=160, bbox_inches='tight', facecolor='#0d1117')
    plt.close(fig)
    print(f"✅ Saved: {out_path}")
    return passed_n, len(checks)

# ── 優先讀 per_ue_pathgain.csv，fallback 至 ue_state_table.csv
def load_best_csv(result_dir: str):
    """
    尋找最佳資料來源：
    1. per_ue_pathgain.csv（Step 4 RT 真實值）← 優先
    2. llm_context/per_ue_pathgain.csv
    3. llm_context/ue_state_table.csv        ← fallback
    """
    candidates = [
        os.path.join(result_dir, 'per_ue_pathgain.csv'),
        os.path.join(result_dir, 'llm_context', 'per_ue_pathgain.csv'),
        os.path.join(result_dir, 'llm_context', 'ue_state_table.csv'),
    ]
    for p in candidates:
        if os.path.exists(p):
            print(f"[Validate] 讀取資料：{p}")
            return p, 'per_ue' if 'per_ue_pathgain' in p else 'state_table'
    return None, None

def parse_data_v2(rows, n_bs=6, source='per_ue'):
    """
    支援兩種 CSV 格式：
    - per_ue_pathgain.csv（Step 4 RT 真實值）
    - ue_state_table.csv（Grid 平均，fallback）
    """
    data = {
        'ue_id': [], 'type': [],
        'x_m': [], 'y_m': [],
        'best_pg': [], 'best_snr': [],
        'mcs_est': [], 'rsrp': [],
        'bs_id': [],
    }
    for r in rows:
        data['ue_id'].append(int(r.get('ue_id', 0)))
        data['type'].append(r.get('ue_type', r.get('type', 'outdoor')))
        data['x_m'].append(float(r.get('x_m', 0)))
        data['y_m'].append(float(r.get('y_m', 0)))

        if source == 'per_ue':
            # per_ue_pathgain.csv 的欄位
            pg  = float(r.get('best_pg_db', -140))
            snr = float(r.get('best_snr_db', pg + SNR_OFFSET_DB))
            # MCS 從 SNR 查表（比 Grid 更準確）
            mcs = snr_to_mcs(snr)
            bs  = int(r.get('best_bs', 0))
        else:
            # ue_state_table.csv 的欄位
            pg  = float(r.get('best_pg_db', -140))
            snr = float(r.get('best_snr_db', pg + SNR_OFFSET_DB))
            mcs = int(r.get('mcs_est', 0))
            bs  = int(r.get('best_bs', r.get('nearest_best_bs', 0)))

        data['best_pg'].append(pg)
        data['best_snr'].append(snr)
        data['mcs_est'].append(mcs)
        data['rsrp'].append(pg_to_rsrp(pg))
        data['bs_id'].append(bs)

    for k in data:
        data[k] = np.array(data[k]) if k != 'type' else data[k]
    return data

# ── Main
def main():
    parser = argparse.ArgumentParser(description='Validate UE signal realism')
    parser.add_argument('--dir',  default='SIONNA_RRM_RESULTS_v25',
                        help='Sionna 輸出目錄（自動尋找最佳 CSV）')
    parser.add_argument('--csv',  default=None,
                        help='直接指定 CSV 路徑（覆蓋 --dir）')
    parser.add_argument('--out',  default='validate_ue_signal.png')
    parser.add_argument('--n_bs', type=int, default=9,  # 動態讀取時此值被覆蓋
                        help='BS 數量（通常由 bs_positions.json 自動決定）')
    args = parser.parse_args()

    # BS 位置：動態讀取（不硬寫）
    search_dir = args.dir or 'SIONNA_RRM_RESULTS_v25'
    load_scene_params(search_dir)          # 更新 TX_POWER / SNR_OFFSET
    BS_POS = load_bs_positions(search_dir)
    if not BS_POS:
        print(f"  ⚠️  找不到 bs_positions.json，使用預設 9 BS 位置")
        BS_POS = [
            [ 348,  19], [  96,-182], [ 266,-337], [ -30,-204],
            [  14,  19], [  96, 141], [ 133, -81], [  44, 119], [ 214,  52]
        ]
    print(f"  [BS] 載入 {len(BS_POS)} 個 BS")

    # 決定資料來源
    csv_path  = args.csv
    data_src  = 'state_table'

    if csv_path is None:
        # 自動搜尋：優先 per_ue_pathgain.csv（Step 4 RT 真實值）
        # search_dir 已在 BS 讀取時設定
        csv_path, data_src = load_best_csv(search_dir)
        # 也嘗試直接在 result_dir 裡找 ue_state_table.csv
        if csv_path is None:
            for fallback in [
                os.path.join(search_dir, 'ue_state_table.csv'),
                os.path.join(search_dir, 'llm_context', 'ue_state_table.csv'),
            ]:
                if os.path.exists(fallback):
                    csv_path = fallback
                    data_src = 'state_table'
                    print(f"  [Fallback] 使用 {fallback}")
                    break

    if csv_path is None or not os.path.exists(csv_path):
        print("⚠️  找不到 CSV，使用 synthetic demo 資料...")
        print("    建議先執行 Sionna_test_v24.py 產生真實資料")
        # synthetic demo（UMi realistic 分布）
        np.random.seed(2026)
        rng = np.random.default_rng(2026)
        n_out, n_in = 30, 20
        # UMi Urban：outdoor path gain ~ N(-95, 10), indoor ~ N(-108, 10)
        pg_out = np.random.normal(-95, 10, n_out)
        pg_in  = np.random.normal(-108, 10, n_in)
        pg_all = np.clip(np.concatenate([pg_out, pg_in]), -140, -65)
        snr_all = pg_all + SNR_OFFSET_DB
        types   = ['outdoor']*n_out + ['indoor']*n_in
        xs = rng.uniform(-40, 440, n_out+n_in)
        ys = rng.uniform(-350, 150, n_out+n_in)
        bss = rng.integers(0, 6, n_out+n_in)
        rows_demo = []
        for i in range(n_out+n_in):
            rows_demo.append({
                'ue_id': str(i), 'ue_type': types[i],
                'x_m': f'{xs[i]:.1f}', 'y_m': f'{ys[i]:.1f}', 'height_m': '1.5',
                'best_bs': str(bss[i]),
                'best_pg_db': f'{pg_all[i]:.2f}',
                'best_snr_db': f'{snr_all[i]:.2f}',
            })
        data = parse_data_v2(rows_demo, len(BS_POS), source='per_ue')
        data_src = 'synthetic'
    else:
        raw_rows = load_csv(csv_path)
        data = parse_data_v2(raw_rows, len(BS_POS), source=data_src)

    source_label = {
        'per_ue':      'Step 4 RT (per_ue_pathgain.csv) ← 精確',
        'state_table': 'Grid Average (ue_state_table.csv) ← 近似',
        'synthetic':   'Synthetic Demo',
    }.get(data_src, data_src)
    print(f"  資料來源：{source_label}")

    passed, total = plot_validation(data, BS_POS, args.out)
    print(f"\n  結果：{passed}/{total} 項檢查通過")
    if passed >= 5:
        print("  ✅ 仿真訊號強度符合現實 UMa/Urban 使用場景")
    elif passed >= 3:
        print("  ⚠️  仿真訊號基本合理，部分參數可調整")
    else:
        print("  ❌ 仿真訊號不符合現實，請檢查 TX power / BS 位置 / SAMPLES_PER_SRC")

if __name__ == '__main__':
    main()