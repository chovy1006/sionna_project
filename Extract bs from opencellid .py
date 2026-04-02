"""
extract_bs_from_opencellid.py
==============================
從 OpenCelliD CSV（德國，MCC=262）中篩選出
Sionna Munich 場景範圍內的真實 LTE 基地台位置。

使用方式：
    python extract_bs_from_opencellid.py --csv 262.csv [--mode macro|all]

輸出：
    bs_positions.json   → 可直接貼入 Sionna_test.py 的 BS_POS
    bs_positions.csv    → 完整欄位，含 GPS、場景座標、eNB 資訊

OpenCelliD CSV 欄位（無 header）：
    radio, mcc, net, area, cell, unit, lon, lat,
    range, samples, changeable, created, updated, averageSignal

參考：
    場景原點（mesh AABB 反推）：48.13773°N, 11.57541°E
      → 對應 Neues Rathaus / Marienplatz，Vienna
      → 實測：scene.objects 中 Neues_Rathaus-itu_marble 中心在 (11.2, -26.0)
      → 反推公式：origin = GPS(Neues_Rathaus) - scene_center/m_per_deg
    場景 AABB（實測）：x=[-805.6, +669.9]  y=[-688.6, +517.0]
"""

import csv
import json
import math
import argparse
import os
from datetime import datetime


# ─────────────────────────────────────────────
# 場景參數（由 mesh 實測確認）
# ─────────────────────────────────────────────
ORIGIN_LAT = 48.13773   # 場景原點緯度（Neues Rathaus 附近，mesh 反推）
ORIGIN_LON = 11.57541   # 場景原點經度
M_PER_DEG_LAT = 111320  # 每度緯度距離（m）
M_PER_DEG_LON = 74150   # 每度經度距離（m，@ 48.14°N）

# [v25] 500×500m，原點(0,0)=Neues Rathaus/Marienplatz
# [v24d] 500×520m 子場景（四角各有真實 eNB）
SCENE_X_MIN, SCENE_X_MAX = -50.0, 450.0
SCENE_Y_MIN, SCENE_Y_MAX = -360.0, 160.0

SCENE_MARGIN = 5.0   # 邊界安全緩衝（m）←20m 會把邊界 BS 排除，5m 足夠

# OpenCelliD MNC → 電信商名稱（德國 MCC=262）
MNC_NAME = {
    '1':  'Deutsche Telekom',
    '2':  'Vodafone',
    '3':  'Telefónica (O2)',
    '7':  'Telefónica (O2)',
    '10': 'DB Telematik',
    '23': 'Flextel',
    '72': 'Netzquadrat',
}

# CSV 欄位名稱（OpenCelliD 標準，無 header）
CSV_COLS = [
    'radio', 'mcc', 'net', 'area', 'cell', 'unit',
    'lon', 'lat', 'range', 'samples', 'changeable',
    'created', 'updated', 'averageSignal'
]


def gps_to_scene(lat: float, lon: float):
    """GPS 座標 → Sionna 場景座標（公尺）"""
    x = (lon - ORIGIN_LON) * M_PER_DEG_LON
    y = (lat - ORIGIN_LAT) * M_PER_DEG_LAT
    return round(x, 1), round(y, 1)


def isd_m(bs1, bs2):
    """兩基站場景座標間的直線距離（m）"""
    return math.sqrt((bs1['sx'] - bs2['sx'])**2 +
                     (bs1['sy'] - bs2['sy'])**2)


def load_and_filter(csv_path: str,
                    radio: str = 'LTE',
                    mnc: str = '1',
                    min_samples: int = 1) -> list:
    """
    讀取 OpenCelliD CSV，篩選條件：
      - radio 類型（預設 LTE）
      - MNC 電信商（預設 1 = Telekom）
      - 場景範圍內
      - samples >= min_samples
    回傳 list of dict，每個 dict 代表一個 cell 紀錄。
    """
    lat_min = ORIGIN_LAT + (SCENE_Y_MIN + SCENE_MARGIN) / M_PER_DEG_LAT
    lat_max = ORIGIN_LAT + (SCENE_Y_MAX - SCENE_MARGIN) / M_PER_DEG_LAT
    lon_min = ORIGIN_LON + (SCENE_X_MIN + SCENE_MARGIN) / M_PER_DEG_LON
    lon_max = ORIGIN_LON + (SCENE_X_MAX - SCENE_MARGIN) / M_PER_DEG_LON

    results = []
    with open(csv_path, newline='', encoding='utf-8') as f:
        for row in csv.reader(f):
            if len(row) < 14:
                continue
            d = dict(zip(CSV_COLS, row))

            # 條件 ① radio 類型
            if d['radio'] != radio:
                continue

            # 條件 ② MNC 電信商（'all' = 不限電信商）
            if mnc != 'all' and d['net'] != mnc:
                continue

            # 條件 ③ 經緯度解析
            try:
                lat = float(d['lat'])
                lon = float(d['lon'])
                samp = int(d['samples'])
                rng = int(d['range'])
            except ValueError:
                continue

            # 條件 ④ 在場景範圍內
            if not (lat_min <= lat <= lat_max and lon_min <= lon <= lon_max):
                continue

            # 條件 ⑤ samples 最低門檻
            if samp < min_samples:
                continue

            # LTE Cell ID 解碼
            cell_id = int(d['cell'])
            enb_id  = cell_id >> 8      # 高位 = eNB（實體基站）
            sector  = cell_id & 0xFF    # 低位 = 扇區（0/1/2）

            # 場景座標換算
            sx, sy = gps_to_scene(lat, lon)

            # 最後更新時間
            try:
                updated_dt = datetime.utcfromtimestamp(
                    int(d['updated'])).strftime('%Y-%m-%d')
            except Exception:
                updated_dt = 'unknown'

            results.append({
                'radio':      d['radio'],
                'mnc':        d['net'],
                'operator':   MNC_NAME.get(d['net'], f"MNC={d['net']}"),
                'cell_id':    cell_id,
                'enb_id':     enb_id,
                'sector':     sector,
                'lat':        lat,
                'lon':        lon,
                'sx':         sx,
                'sy':         sy,
                'range_m':    rng,
                'samples':    samp,
                'updated':    updated_dt,
            })

    return results


def group_by_enb(cells: list) -> list:
    """
    將 cell 列表按 eNB_ID 分組，每個 eNB 選樣本數最多的 cell 作為代表位置。
    回傳 list of dict，每個 dict 代表一個實體基站。
    """
    enb_map = {}
    for c in cells:
        enb_map.setdefault(c['enb_id'], []).append(c)

    enb_list = []
    for enb_id, group in enb_map.items():
        total_samples = sum(g['samples'] for g in group)
        best = max(group, key=lambda g: g['samples'])
        enb_list.append({
            'enb_id':       enb_id,
            'n_sectors':    len(group),
            'total_samples': total_samples,
            'lat':          best['lat'],
            'lon':          best['lon'],
            'sx':           best['sx'],
            'sy':           best['sy'],
            'range_m':      best['range_m'],
            'operator':     best['operator'],
            'updated':      best['updated'],
            'sectors':      sorted([g['sector'] for g in group]),
        })

    # 按 total_samples 降序
    enb_list.sort(key=lambda e: -e['total_samples'])
    return enb_list


def select_bs(enb_list: list, mode: str = 'macro') -> list:
    """
    從 eNB 列表中選出適合放入 Sionna 場景的基站。

    Bug 修正（v2）：
      原版用 samples≥20 做 'reliable' 門檻，導致 samples<20 的站台
      （如 eNB 106188 s=13、eNB 118039 s=9）永遠不被考慮。
      現在改為：
        mode='all'   → 回傳場景內全部 eNB（按 total_samples 降序）
        mode='macro' → 同 all，但用 ISD 下限做空間篩選，確保分布均勻

    ISD 門檻選擇依據：
      場景 500m×520m，目標 6 BS
      min ISD 約為 500m / sqrt(6) ≈ 200m 的 1/2 = 保守取 50m
      避免同一物理位置的重複站（如 eNB103573 與 eNB129207 相距 14m）
    """
    if not enb_list:
        return []

    if mode == 'all':
        # 全部回傳，讓使用者自行決定
        return list(enb_list)

    # macro 模式：greedy，以 samples 為優先，ISD≥50m 避免同一物理站重複
    # [v2] 移除 6BS 上限 → 場景內有多少合法站就放多少
    selected = [enb_list[0]]   # 先選 samples 最多的

    for e in enb_list[1:]:
        min_d = min(isd_m(e, s) for s in selected)
        if min_d >= 50:        # ISD≥50m：排除同址重複紀錄（如相距 14m 的 eNB）
            selected.append(e)
        # 不再設上限 → 場景內有多少放多少

    return selected


def export_json(bs_list: list, path: str):
    """輸出 bs_positions.json（可直接貼入 Sionna_test.py）"""
    out = {
        'meta': {
            'origin_gps': {'lat': ORIGIN_LAT, 'lon': ORIGIN_LON},
            'origin_note': 'Neues Rathaus / Marienplatz (mesh AABB 反推)',
            'coordinate_system': 'x=East(m), y=North(m)',
            'source': 'OpenCelliD (MCC=262, LTE)',
            'n_bs': len(bs_list),
        },
        'BS_POS': [[e['sx'], e['sy']] for e in bs_list],
        'bs_detail': bs_list,
    }
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"  ✅ {path}")


def export_csv(bs_list: list, path: str):
    """輸出完整 CSV"""
    fieldnames = ['enb_id', 'n_sectors', 'total_samples', 'lat', 'lon',
                  'sx', 'sy', 'range_m', 'operator', 'updated', 'sectors']
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames,
                           extrasaction='ignore')
        w.writeheader()
        for e in bs_list:
            row = dict(e)
            row['sectors'] = str(e['sectors'])
            w.writerow(row)
    print(f"  ✅ {path}")


def main():
    parser = argparse.ArgumentParser(
        description='Extract real LTE BS positions from OpenCelliD CSV')
    parser.add_argument('--csv',    default='262.csv',
                        help='OpenCelliD CSV 路徑（預設 262.csv）')
    parser.add_argument('--radio',  default='LTE',
                        help='Radio 類型（預設 LTE）')
    parser.add_argument('--mnc',    default='1',
                        help='MNC 電信商（1=Telekom,2=Vodafone,3=O2；all=全部）')
    parser.add_argument('--min-samples', type=int, default=1,
                        help='最低 samples 門檻（預設 1）')
    parser.add_argument('--mode',   default='macro',
                        choices=['macro', 'all'],
                        help='macro=Urban Macro 4~6個BS，all=全部可信站台')
    parser.add_argument('--out-dir', default='.',
                        help='輸出目錄（預設當前目錄）')
    args = parser.parse_args()

    print("=" * 60)
    print(f"  OpenCelliD BS Extractor for Sionna Munich Scene")
    print("=" * 60)
    print(f"  CSV     : {args.csv}")
    print(f"  Radio   : {args.radio}  MNC={args.mnc} ({MNC_NAME.get(args.mnc,'?')})")
    print(f"  Mode    : {args.mode}")
    print(f"  Min samples: {args.min_samples}")
    print("=" * 60)

    # 1. 篩選 cell
    cells = load_and_filter(args.csv, args.radio, args.mnc, args.min_samples)
    print(f"\n[1] 場景內符合條件的 cell: {len(cells)} 個")

    # 2. 分組 eNB
    enb_list = group_by_enb(cells)
    print(f"[2] 對應實體基站 (eNB):   {len(enb_list)} 個")

    # 3. 列印所有 eNB
    print(f"\n{'eNB ID':>10} {'扇':>3} {'sx':>7} {'sy':>7} {'samples':>7} "
          f"{'range':>6}  可信度")
    print("-" * 60)
    for e in enb_list:
        q = ('✅ 高' if e['total_samples'] >= 20 else
             '⚠️ 中' if e['total_samples'] >= 8  else '❌ 低')
        print(f"{e['enb_id']:>10} {e['n_sectors']:>3}扇 "
              f"{e['sx']:>7.0f} {e['sy']:>7.0f} "
              f"{e['total_samples']:>7} {e['range_m']:>5}m  {q}")

    # 4. 選出最終 BS
    selected = select_bs(enb_list, mode=args.mode)
    print(f"\n[3] 選出 BS ({args.mode} 模式): {len(selected)} 個")
    print()

    # ISD 統計
    if len(selected) >= 2:
        isds = [isd_m(selected[i], selected[j])
                for i in range(len(selected))
                for j in range(i+1, len(selected))]
        print(f"  ISD: min={min(isds):.0f}m  mean={sum(isds)/len(isds):.0f}m  max={max(isds):.0f}m")

    # Sionna 貼入格式 + ISD 統計
    print()
    print(f"  ── 場景內全部合法 BS（共 {len(selected)} 個，ISD≥50m）──")
    print("  BS_POS = [")
    for i, e in enumerate(selected):
        print(f"      [{e['sx']:>6.0f}, {e['sy']:>6.0f}],  "
              f"# BS{i}  eNB {e['enb_id']}  samples={e['total_samples']}")
    print("  ]")
    print()
    print(f"  Sionna_test.py 已可自動從 bs_positions.json 載入，無需手動貼入。")

    # 5. 輸出檔案
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"\n[4] 輸出檔案:")
    export_json(selected,
                os.path.join(args.out_dir, 'bs_positions.json'))
    export_csv(selected,
               os.path.join(args.out_dir, 'bs_positions.csv'))


if __name__ == '__main__':
    main()