"""
ScenarioGenerator_Sionna_v2.py
================================
相較於 Standalone 版，新增：
  1. 讀取 llm_context/ 資料夾（scene_summary.json, ue_state_table.csv）
  2. ue_type (indoor/outdoor) 傳入生成的場景資料
  3. 每個 TTI 的 rrm_snapshot.json 供 LLM agent 即時決策
  4. 保留原有 traffic / MCS CSV 匯入邏輯不變

架構：
  Sionna_test.py
    → SIONNA_RRM_RESULTS_v17/
        ├── MCS_Sionna_BS1~4_UE50.csv   ← MCS 時序
        ├── scenario_layout.json        ← BS/UE 座標 + ue_type
        └── llm_context/
            ├── scene_summary.json      ← 場景整體摘要（LLM system prompt）
            ├── coverage_grid.csv       ← 格點 path gain 數值表
            ├── ue_state_table.csv      ← 每 UE 的訊號狀態
            ├── coverage_grid_matrix.txt← ASCII 覆蓋矩陣
            └── snr_grid_matrix.txt     ← SNR 數值矩陣
  ↓
  ScenarioGenerator_Sionna_v2.py
    → Scenario_final/
        ├── Sionna_Scenario_5000_1.txt  ← 原有格式（RL agent 用）
        ├── Sionna_Scenario_5000_1_meta.json ← [NEW] 含 ue_type 的 meta
        └── rrm_context_s1.json        ← [NEW] LLM agent 的完整 context
"""

import numpy as np
import math
import random
import csv
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import TimeGenerator as tg
import ShowProcess as sp

# ============================================================
# 參數設定（與 Standalone 版一致）
# ============================================================

TRAFFIC_TYPES = {
    0: {'name': 'Voice',      'latency': 100,  'data_rate': 160,  'packet_size': 1600,  'mean_packet_arrival': 10,  'gbr': 80},
    1: {'name': 'Video',      'latency': 150,  'data_rate': 1000, 'packet_size': 10000, 'mean_packet_arrival': 10,  'gbr': 500},
    2: {'name': 'OnlineGame', 'latency': 50,   'data_rate': 800,  'packet_size': 4000,  'mean_packet_arrival': 5,   'gbr': 560},
    3: {'name': 'ARVR',       'latency': 10,   'data_rate': 2000, 'packet_size': 10000, 'mean_packet_arrival': 5,   'gbr': 0},
    4: {'name': 'Normal',     'latency': 100,  'data_rate': 1000, 'packet_size': 10000, 'mean_packet_arrival': 10,  'gbr': 0},
    5: {'name': 'FTP',        'latency': 300,  'data_rate': 4000, 'packet_size': 10000, 'mean_packet_arrival': 2.5, 'gbr': 0},
}

TRAFFIC_TYPE_NUM = 6
BS_NUM = 4

TRAFFIC_RATIOS = {
    1: [10, 15, 20, 25, 15, 15],
    2: [5,  10, 15, 40, 20, 10],
    3: [20, 25, 10, 10, 20, 15],
    4: [15, 20, 15, 20, 15, 15],
}

MEAN_ARRIVAL_INTERVALS = {1: 15.0, 2: 20.0, 3: 25.0, 4: 18.0}
TOTAL_SIM_TIME   = 5000
SLOT_PER_SUBFRAME = 1000


# ============================================================
# 載入函式
# ============================================================

def load_sionna_layout(json_path):
    """從 scenario_layout.json 讀取 BS/UE 座標 + ue_type"""
    with open(json_path) as f:
        layout = json.load(f)
    ue_coords = []
    for ue in layout['ue']:
        ue_coords.append({
            'id':      ue['id'],
            'x':       ue['x'],
            'y':       ue['y'],
            'z':       ue['z'],
            'ue_type': ue.get('ue_type', 'outdoor'),   # [v2] indoor/outdoor
        })
    bs_coords = layout.get('bs', [])
    meta      = layout.get('meta', {})
    return ue_coords, bs_coords, meta


def load_llm_context(llm_dir):
    """
    載入 llm_context/ 資料夾中的所有結構化資料。

    回傳 dict：
      scene_summary  : dict（scene_summary.json 內容）
      coverage_grid  : list of dict（coverage_grid.csv 每行）
      ue_state_table : list of dict（ue_state_table.csv 每行）
      coverage_matrix: str（coverage_grid_matrix.txt 純文字）
      snr_matrix     : str（snr_grid_matrix.txt 純文字）
    """
    context = {}

    # scene_summary.json
    summary_path = os.path.join(llm_dir, "scene_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path, encoding="utf-8") as f:
            context["scene_summary"] = json.load(f)
        print(f"  ✅ scene_summary.json loaded")
    else:
        print(f"  ⚠️  scene_summary.json not found in {llm_dir}")
        context["scene_summary"] = {}

    # coverage_grid.csv → list of dicts
    grid_path = os.path.join(llm_dir, "coverage_grid.csv")
    if os.path.exists(grid_path):
        with open(grid_path) as f:
            reader = csv.DictReader(f)
            context["coverage_grid"] = [
                {k: (float(v) if k not in ("best_bs", "mcs_est") else int(v))
                 for k, v in row.items()}
                for row in reader
            ]
        print(f"  ✅ coverage_grid.csv loaded  ({len(context['coverage_grid'])} cells)")
    else:
        context["coverage_grid"] = []

    # ue_state_table.csv → list of dicts
    ue_table_path = os.path.join(llm_dir, "ue_state_table.csv")
    if os.path.exists(ue_table_path):
        with open(ue_table_path) as f:
            reader = csv.DictReader(f)
            context["ue_state_table"] = list(reader)
        print(f"  ✅ ue_state_table.csv loaded  ({len(context['ue_state_table'])} UEs)")
    else:
        context["ue_state_table"] = []

    # coverage_grid_matrix.txt → str（直接嵌入 LLM prompt）
    matrix_path = os.path.join(llm_dir, "coverage_grid_matrix.txt")
    if os.path.exists(matrix_path):
        with open(matrix_path) as f:
            context["coverage_matrix"] = f.read()
        print(f"  ✅ coverage_grid_matrix.txt loaded  ({len(context['coverage_matrix'])} chars)")
    else:
        context["coverage_matrix"] = ""

    # snr_grid_matrix.txt → str
    snr_path = os.path.join(llm_dir, "snr_grid_matrix.txt")
    if os.path.exists(snr_path):
        with open(snr_path) as f:
            context["snr_matrix"] = f.read()
        print(f"  ✅ snr_grid_matrix.txt loaded")
    else:
        context["snr_matrix"] = ""

    return context


# ============================================================
# RRM Context 生成（供 LLM agent 使用）
# ============================================================

def build_rrm_context(scenario_num, ue_coords, bs_coords, llm_context,
                      mcs_data, traffic_data):
    """
    [v2 新增] 組裝 LLM RRM agent 所需的完整 context。

    這個 dict 可以：
      1. 直接序列化為 rrm_context_sN.json
      2. 作為 LLM prompt 的結構化輸入（observation space）
      3. 在每個 decision epoch 更新部分欄位後重新傳給 LLM

    結構：
      system_context : 場景靜態資訊（只需讀一次）
      ue_snapshot    : 每個 UE 的即時狀態
      bs_snapshot    : 每個 BS 的負載狀態
      coverage_info  : 結構化覆蓋資訊（ASCII 矩陣 + CSV）
      rrm_prompt     : 給 LLM 的文字 prompt 範本
    """

    n_ue = len(ue_coords)
    n_bs = len(bs_coords) if bs_coords else BS_NUM

    # ── 計算每個 UE 的即時 MCS 統計
    ue_snapshots = []
    for ue in ue_coords:
        uid = ue["id"]
        # 從 ue_state_table 找對應行
        state_row = next(
            (r for r in llm_context.get("ue_state_table", [])
             if int(r.get("ue_id", -1)) == uid),
            {}
        )

        # MCS 統計（取前 100 TTI 均值作為「初始 MCS 估計」）
        mcs_per_bs = []
        for b in range(n_bs):
            if b < len(mcs_data) and uid < len(mcs_data[b]):
                mcs_vals = mcs_data[b][uid][:100]
                mcs_mean = float(np.mean(mcs_vals)) if mcs_vals else 0.0
            else:
                mcs_mean = 0.0
            mcs_per_bs.append(round(mcs_mean, 2))

        best_bs_mcs = int(np.argmax(mcs_per_bs))

        ue_snapshots.append({
            "ue_id":       uid,
            "ue_type":     ue.get("ue_type", "outdoor"),
            "x_m":         round(ue["x"], 1),
            "y_m":         round(ue["y"], 1),
            "height_m":    round(ue["z"], 1),
            # 從 ue_state_table
            "nearest_best_bs":  int(state_row.get("nearest_best_bs", -1)) if state_row else -1,
            "path_gain_db":     float(state_row.get("best_pg_db", -140)) if state_row else -140.0,
            "snr_db":           float(state_row.get("best_snr_db", -140)) if state_row else -140.0,
            "mcs_est":          int(state_row.get("mcs_est", 0)) if state_row else 0,
            # MCS 歷史統計
            "mcs_per_bs":       mcs_per_bs,
            "recommended_bs":   best_bs_mcs,
            # 流量資訊（從 traffic_data，若有）
            "traffic_type":     traffic_data.get(uid, {}).get("traffic_name", "Unknown"),
            "latency_req_ms":   traffic_data.get(uid, {}).get("latency", -1),
            "gbr_kbps":         traffic_data.get(uid, {}).get("gbr", 0),
        })

    # ── BS 負載統計（按 recommended_bs 統計）
    bs_load = {b: 0 for b in range(n_bs)}
    for snap in ue_snapshots:
        b = snap["recommended_bs"]
        if 0 <= b < n_bs:
            bs_load[b] += 1

    bs_snapshots = []
    for b in range(n_bs):
        bs_info = bs_coords[b] if b < len(bs_coords) else {}
        bs_snapshots.append({
            "bs_id":        b,
            "x_m":          float(bs_info.get("x", 0)),
            "y_m":          float(bs_info.get("y", 0)),
            "height_m":     float(bs_info.get("z", 22.0)),
            "connected_ues":bs_load[b],
            "load_pct":     round(100.0 * bs_load[b] / max(1, n_ue), 1),
        })

    # ── LLM Prompt 範本
    rrm_prompt = _build_rrm_prompt(scenario_num, ue_snapshots, bs_snapshots,
                                    llm_context.get("scene_summary", {}))

    return {
        "version":         "v2",
        "scenario_num":    scenario_num,
        "system_context":  llm_context.get("scene_summary", {}),
        "ue_snapshot":     ue_snapshots,
        "bs_snapshot":     bs_snapshots,
        "coverage_info": {
            "coverage_matrix": llm_context.get("coverage_matrix", ""),
            "snr_matrix":      llm_context.get("snr_matrix", ""),
            "note": (
                "coverage_matrix: each cell = best BS index (0~3) or '.' (no coverage). "
                "snr_matrix: each cell = estimated SNR in dB at that 10m grid point. "
                "Grid origin at top-left, x increases right (East), y increases down (South)."
            ),
        },
        "rrm_prompt": rrm_prompt,
    }


def _build_rrm_prompt(scenario_num, ue_snapshots, bs_snapshots, scene_summary):
    """
    建立給 LLM RRM agent 的結構化 prompt。

    此 prompt 設計原則：
      1. System 部分：場景靜態資訊（短，精練）
      2. Observation 部分：當前 UE/BS 狀態（結構化 JSON 片段）
      3. Task 部分：明確要求 LLM 輸出 RRM 決策
    """
    n_ue = len(ue_snapshots)
    n_bs = len(bs_snapshots)

    # ── System prompt（靜態）
    rf = scene_summary.get("rf_parameters", {})
    system_str = (
        f"You are a 5G NR Radio Resource Management (RRM) agent for Munich Altstadt. "
        f"Scene: {scene_summary.get('description', 'Munich 5G NR ray-tracing scene')}. "
        f"RF: carrier={rf.get('carrier_freq_ghz','3.5')}GHz, "
        f"TX={rf.get('tx_power_dbm',26)}dBm, "
        f"SNR(dB) = path_gain_db + {rf.get('snr_offset_db',123)}. "
        f"MCS range: 0~27 (higher=better throughput). "
        f"UE types: outdoor (row 0~{sum(1 for u in ue_snapshots if u['ue_type']=='outdoor')-1}, h=1.5m) "
        f"and indoor (remaining, h=3.0m; ~10-18 dB lower SNR due to wall penetration)."
    )

    # ── 當前狀態摘要（observation）
    bs_load_str = "  ".join(
        f"BS{b['bs_id']}({b['connected_ues']} UEs, {b['load_pct']}%)"
        for b in bs_snapshots
    )
    outdoor_ues = [u for u in ue_snapshots if u["ue_type"] == "outdoor"]
    indoor_ues  = [u for u in ue_snapshots if u["ue_type"] == "indoor"]
    avg_snr_out = np.mean([u["snr_db"] for u in outdoor_ues]) if outdoor_ues else 0
    avg_snr_in  = np.mean([u["snr_db"] for u in indoor_ues])  if indoor_ues  else 0
    avg_mcs_out = np.mean([u["mcs_est"] for u in outdoor_ues]) if outdoor_ues else 0
    avg_mcs_in  = np.mean([u["mcs_est"] for u in indoor_ues])  if indoor_ues  else 0

    observation_str = (
        f"Current state (Scenario {scenario_num}, {n_ue} UEs, {n_bs} BSs):\n"
        f"  BS loads: {bs_load_str}\n"
        f"  Outdoor UEs ({len(outdoor_ues)}): avg SNR={avg_snr_out:.1f}dB, avg MCS={avg_mcs_out:.1f}\n"
        f"  Indoor UEs ({len(indoor_ues)}): avg SNR={avg_snr_in:.1f}dB, avg MCS={avg_mcs_in:.1f}\n"
        f"  Low-SNR UEs (<10dB): "
        f"{sum(1 for u in ue_snapshots if u['snr_db']<10)}/{n_ue}"
    )

    # ── Task（決策要求）
    task_str = (
        "Based on the UE snapshot and coverage matrices, make RRM decisions:\n"
        "1. HANDOVER: For each UE, which BS maximizes SNR? "
        "   Consider load balancing (don't overload one BS).\n"
        "2. PRIORITY: Indoor UEs with SNR<10dB need priority scheduling.\n"
        "3. OUTPUT FORMAT:\n"
        "   {\"handover\": [{\"ue_id\": 0, \"assigned_bs\": 1}, ...],\n"
        "    \"priority_ues\": [ue_ids with low SNR],\n"
        "    \"reasoning\": \"brief explanation\"}"
    )

    return {
        "system":      system_str,
        "observation": observation_str,
        "task":        task_str,
        "note": (
            "Full UE details available in ue_snapshot list. "
            "Full coverage map available in coverage_info.coverage_matrix. "
            "Full SNR map available in coverage_info.snr_matrix."
        ),
    }


# ============================================================
# 主要生成函數
# ============================================================

def generate_with_sionna_v2(scenario_num, sionna_layout_path,
                              sionna_mcs_dir, llm_dir=None):
    """
    [v2] 使用 Sionna 資料 + LLM context 生成場景

    新增參數：
      llm_dir : llm_context/ 目錄路徑（可為 None，不生成 RRM context）
    """
    # ── 載入 MCS CSV
    print(f"\n[INFO] Loading MCS from: {sionna_mcs_dir}")
    mcs_list = [
        f'{sionna_mcs_dir}/MCS_Sionna_BS{b+1}_UE50.csv'
        for b in range(BS_NUM)
    ]
    mcs = []
    for bs_file in mcs_list:
        with open(bs_file, newline='') as f:
            rows = list(csv.reader(f, delimiter=','))
            mcs.append([[int(x) for x in row] for row in rows])
    print(f"✅ MCS shape: {np.shape(mcs)}  (BS × UE × TTI)")

    # ── 載入座標 + ue_type
    print(f"[INFO] Loading layout from: {sionna_layout_path}")
    ue_coords, bs_coords, layout_meta = load_sionna_layout(sionna_layout_path)
    print(f"✅ {len(ue_coords)} UEs  "
          f"({sum(1 for u in ue_coords if u['ue_type']=='outdoor')} outdoor, "
          f"{sum(1 for u in ue_coords if u['ue_type']=='indoor')} indoor)")

    # ── 載入 LLM context（若有）
    llm_context = {}
    if llm_dir and os.path.exists(llm_dir):
        print(f"[INFO] Loading LLM context from: {llm_dir}")
        llm_context = load_llm_context(llm_dir)
    else:
        print("[INFO] No LLM context dir — skipping LLM data load")

    # ── 生成 UE 到達時間序列
    lamda = 1 / MEAN_ARRIVAL_INTERVALS[scenario_num]
    now   = 0
    ue_access_time = []
    while now < TOTAL_SIM_TIME:
        now += tg.get_arrival_time(lamda)
        ue_access_time.append(math.ceil(now))
    print(f"✅ {len(ue_access_time)} UE arrival events")

    # ── Traffic type 分佈
    traffic_ratio = TRAFFIC_RATIOS[scenario_num]
    type_number   = [t for t, r in enumerate(traffic_ratio) for _ in range(r)]

    # ── 主迴圈（與 Standalone 版相同）
    data        = []
    ue_counter  = 0
    ue_idx_pool = list(range(len(ue_coords)))
    random.shuffle(ue_idx_pool)
    traffic_data = {}   # [v2] 記錄每個 UE 的流量資訊

    process_bar = sp.ShowProcess(len(ue_access_time))

    for access_time in ue_access_time:
        if len(data) <= access_time:
            data.extend([[] for _ in range(access_time - len(data) + 1)])

        if ue_counter >= len(ue_idx_pool):
            ue_idx_pool = list(range(len(ue_coords)))
            random.shuffle(ue_idx_pool)
            ue_counter = 0

        sionna_ue_idx = ue_idx_pool[ue_counter]
        ue_counter   += 1
        ue_info       = ue_coords[sionna_ue_idx]
        traffic_type  = random.choice(type_number)
        traffic_info  = TRAFFIC_TYPES[traffic_type]

        # 封包到達時間序列
        arrival_time = [0]
        duration_time = 0
        mean_pkt = traffic_info['mean_packet_arrival']
        while duration_time < SLOT_PER_SUBFRAME:
            nxt = tg.get_arrival_time(1 / (mean_pkt * SLOT_PER_SUBFRAME))
            duration_time += nxt
            if duration_time < SLOT_PER_SUBFRAME:
                arrival_time.append(int(duration_time))
        duration = int(duration_time)

        tti_ue_data = {
            'traffic':             traffic_type,
            'latency':             traffic_info['latency'],
            'data_rate':           traffic_info['data_rate'],
            'packet_size':         traffic_info['packet_size'],
            'arrival_time':        arrival_time,
            'mean_arrival_period': mean_pkt * SLOT_PER_SUBFRAME,
            'GBR':                 traffic_info['gbr'],
            'duration':            duration,
            'crowd':               -1,
            'crowd_num':           1,
            'Pos_X':               [ue_info['x']] * duration,
            'Pos_Y':               [ue_info['y']] * duration,
            'sionna_ue_id':        sionna_ue_idx,
            'ue_type':             ue_info['ue_type'],   # [v2] indoor/outdoor
        }

        # MCS 時序
        ue_mcs_t = np.array([mcs[b][sionna_ue_idx] for b in range(BS_NUM)])
        tti_ue_data['mcs'] = ue_mcs_t[:, :duration].tolist()

        data[access_time].append(tti_ue_data)

        # 記錄流量資訊供 RRM context 用
        traffic_data[sionna_ue_idx] = {
            "traffic_name": traffic_info["name"],
            "latency":      traffic_info["latency"],
            "gbr":          traffic_info["gbr"],
        }

        process_bar.show_process()

    print(f"\n✅ Total UEs generated: {ue_counter}")

    # ── 儲存原有格式 JSON
    output_dir = 'Scenario_final'
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f'Sionna_Scenario_{TOTAL_SIM_TIME}_{scenario_num}.txt')
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=4)
    print(f"✅ Saved scenario: {output_path}")

    # ── [v2 新增] 儲存帶 ue_type 的 meta JSON
    meta_path = output_path.replace(".txt", "_meta.json")
    meta_out  = {
        "scenario_num":   scenario_num,
        "sionna_version": layout_meta.get("version", "v16"),
        "total_sim_time": TOTAL_SIM_TIME,
        "bs_num":         BS_NUM,
        "ue_num":         len(ue_coords),
        "outdoor_ue_num": sum(1 for u in ue_coords if u["ue_type"] == "outdoor"),
        "indoor_ue_num":  sum(1 for u in ue_coords if u["ue_type"] == "indoor"),
        "traffic_ratio":  {TRAFFIC_TYPES[i]["name"]: r
                           for i, r in enumerate(traffic_ratio)},
        "ue_types":       {u["id"]: u["ue_type"] for u in ue_coords},
        "bs_positions":   bs_coords,
    }
    with open(meta_path, "w") as f:
        json.dump(meta_out, f, indent=2)
    print(f"✅ Saved meta:     {meta_path}")

    # ── [v2 新增] 儲存 RRM context（若有 LLM context）
    if llm_context:
        rrm_ctx = build_rrm_context(
            scenario_num, ue_coords, bs_coords, llm_context,
            mcs, traffic_data
        )
        rrm_path = os.path.join(output_dir, f'rrm_context_s{scenario_num}.json')
        with open(rrm_path, "w", encoding="utf-8") as f:
            json.dump(rrm_ctx, f, indent=2, ensure_ascii=False)
        print(f"✅ Saved RRM ctx:  {rrm_path}  "
              f"({os.path.getsize(rrm_path)//1024+1} KB)")

    return output_path


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    print("=" * 65)
    print("Sionna Scenario Generator v2  (with LLM RRM Context)")
    print("=" * 65)

    # ── 路徑設定（請依實際路徑修改）
    RESULTS_DIR         = '/home/jheng-sin-en/0221/DDPG/Scenario_Generator/SIONNA_RRM_RESULTS_v17'
    SIONNA_LAYOUT_PATH  = f'{RESULTS_DIR}/scenario_layout.json'
    SIONNA_MCS_DIR      = RESULTS_DIR
    LLM_CONTEXT_DIR     = f'{RESULTS_DIR}/llm_context'   # [v2] LLM context 目錄

    # 路徑檢查
    for path, label in [
        (SIONNA_LAYOUT_PATH, "scenario_layout.json"),
        (f'{SIONNA_MCS_DIR}/MCS_Sionna_BS1_UE50.csv', "MCS CSV"),
    ]:
        if not os.path.exists(path):
            print(f"❌ Cannot find {label}: {path}")
            print(f"   Please run Sionna_test.py (v17) first!")
            sys.exit(1)

    llm_exists = os.path.exists(LLM_CONTEXT_DIR)
    if not llm_exists:
        print(f"⚠️  LLM context dir not found: {LLM_CONTEXT_DIR}")
        print(f"   Will generate scenario without LLM context.")

    # ── 生成 4 個場景
    for scenario_num in [1, 2, 3, 4]:
        print(f"\n{'='*65}")
        print(f"Scenario {scenario_num}  |  Traffic: {TRAFFIC_RATIOS[scenario_num]}")
        print("="*65)
        generate_with_sionna_v2(
            scenario_num        = scenario_num,
            sionna_layout_path  = SIONNA_LAYOUT_PATH,
            sionna_mcs_dir      = SIONNA_MCS_DIR,
            llm_dir             = LLM_CONTEXT_DIR if llm_exists else None,
        )

    print("\n" + "="*65)
    print("✅ All scenarios generated!")
    print("="*65)
    print("\n📂 Output files:")
    for i in [1, 2, 3, 4]:
        print(f"  Scenario_final/Sionna_Scenario_5000_{i}.txt      ← RL agent 用（原格式）")
        print(f"  Scenario_final/Sionna_Scenario_5000_{i}_meta.json ← ue_type + BS 資訊")
        print(f"  Scenario_final/rrm_context_s{i}.json              ← LLM agent prompt 用")
    print("\n📝 LLM RRM agent 使用方式：")
    print("  1. 讀 rrm_context_s1.json['rrm_prompt']['system']  → LLM system prompt")
    print("  2. 讀 rrm_context_s1.json['rrm_prompt']['observation'] → 當前狀態")
    print("  3. 讀 rrm_context_s1.json['coverage_info']['snr_matrix'] → SNR 地圖")
    print("  4. 把以上三者合併送給 LLM，要求輸出 handover 決策 JSON")