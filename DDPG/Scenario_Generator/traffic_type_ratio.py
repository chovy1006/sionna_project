"""
traffic_type_ratio.py
==============================================================
12 個場景的 traffic 比例與 UE 到達率設定

6 種 traffic type（對應 Traffic.py）：
  0: Voice       (VoIP)         - 低頻寬、低延遲容忍
  1: Video       (視訊會議)      - 中頻寬、中延遲容忍
  2: OnlineGame  (線上遊戲)      - 中頻寬、嚴格低延遲
  3: ARVR        (AR/VR)         - 高頻寬、最嚴格低延遲
  4: Normal      (一般串流)      - 中頻寬、高延遲容忍
  5: FTP         (大檔傳輸)      - 高頻寬、最高延遲容忍

SCENARIO_CONFIGS 格式：
  'name'  : 場景描述
  'ratio' : [T0, T1, T2, T3, T4, T5] 各 traffic type 的相對比例（整數）
  'mean'  : UE 到達間隔平均值（單位：slot）
            mean 越小 → UE 到達越頻繁 → 場景負載越高
            mean=15 -> ~333 UEs，mean=25 -> ~200 UEs（5000 TTI內）

訓練 (S1~S6)：多樣化環境，中高負載
測試 (S7~S12)：與訓練相同場景類型，但不同負載（驗證泛化能力）
==============================================================
"""

# ============================================================
# 12 個場景設定（可自行調整比例與 mean）
# ============================================================
SCENARIO_CONFIGS = {

    # --------------------------------------------------------
    # 訓練用場景 S1 ~ S6
    # --------------------------------------------------------
    1: {
        'name':  'VR體驗館（訓練）',
        'desc':  'AR/VR 體驗館：玩家以 ARVR 串流為主，少量語音與遊戲',
        #          T0  T1  T2  T3  T4  T5
        'ratio': [ 1,  1,  2,  8,  1,  1],   # ARVR 57%
        'mean':  15.0,   # 高負載（~333 UE）-> 被 cap 截到 300
    },
    2: {
        'name':  '電競咖啡廳（訓練）',
        'desc':  '電競場館：線上遊戲為主，少量視訊與 VR',
        #          T0  T1  T2  T3  T4  T5
        'ratio': [ 1,  2,  7,  2,  1,  1],   # Game 50%
        'mean':  18.0,   # 中高負載（~278 UE）
    },
    3: {
        'name':  '企業辦公室（訓練）',
        'desc':  '辦公環境：大量 FTP 檔案傳輸與視訊會議',
        #          T0  T1  T2  T3  T4  T5
        'ratio': [ 2,  3,  1,  1,  2,  5],   # FTP 36% + Video 21%
        'mean':  20.0,   # 中負載（~250 UE）
    },
    4: {
        'name':  '購物中心（訓練）',
        'desc':  '購物中心：一般網頁瀏覽與語音通話為主',
        #          T0  T1  T2  T3  T4  T5
        'ratio': [ 3,  2,  2,  1,  4,  2],   # Normal 29% + Voice 21%
        'mean':  17.0,   # 中高負載（~294 UE）
    },
    5: {
        'name':  '演唱會場館（訓練）',
        'desc':  '大型活動場館：語音通話與直播串流爆量',
        #          T0  T1  T2  T3  T4  T5
        'ratio': [ 4,  2,  1,  1,  4,  2],   # Voice + Normal 各 29%
        'mean':  15.0,   # 高負載（~333 UE）-> cap 截到 300
    },
    6: {
        'name':  '均衡混合（訓練）',
        'desc':  '各類 traffic 均等分佈，基準場景',
        #          T0  T1  T2  T3  T4  T5
        'ratio': [ 2,  2,  2,  2,  2,  2],   # 各 17%
        'mean':  20.0,   # 中負載（~250 UE）
    },

    # --------------------------------------------------------
    # 測試用場景 S7 ~ S12（與 S1~S6 相同 traffic 類型，但負載不同）
    # 目的：驗證訓練好的模型在不同負載等級下的泛化能力
    # --------------------------------------------------------
    7: {
        'name':  'VR體驗館（測試，低負載）',
        'desc':  '與 S1 相同 traffic 類型，但 UE 到達較稀疏',
        #          T0  T1  T2  T3  T4  T5
        'ratio': [ 1,  1,  2,  8,  1,  1],   # 同 S1
        'mean':  25.0,   # 低負載（~200 UE）
    },
    8: {
        'name':  '電競咖啡廳（測試，低負載）',
        'desc':  '與 S2 相同 traffic 類型，但 UE 到達較稀疏',
        #          T0  T1  T2  T3  T4  T5
        'ratio': [ 1,  2,  7,  2,  1,  1],   # 同 S2
        'mean':  28.0,   # 低負載（~179 UE）
    },
    9: {
        'name':  '企業辦公室（測試，低負載）',
        'desc':  '與 S3 相同 traffic 類型，但 UE 到達較稀疏',
        #          T0  T1  T2  T3  T4  T5
        'ratio': [ 2,  3,  1,  1,  2,  5],   # 同 S3
        'mean':  30.0,   # 低負載（~167 UE）
    },
    10: {
        'name':  '購物中心（測試，高負載）',
        'desc':  '與 S4 相同 traffic 類型，但假日人潮爆滿',
        #          T0  T1  T2  T3  T4  T5
        'ratio': [ 3,  2,  2,  1,  4,  2],   # 同 S4
        'mean':  12.0,   # 高負載（~417 UE）-> cap 截到 300
    },
    11: {
        'name':  '演唱會場館（測試，高負載）',
        'desc':  '與 S5 相同 traffic 類型，但開演前人潮湧入',
        #          T0  T1  T2  T3  T4  T5
        'ratio': [ 4,  2,  1,  1,  4,  2],   # 同 S5
        'mean':  12.0,   # 高負載（~417 UE）-> cap 截到 300
    },
    12: {
        'name':  '均衡混合（測試，低負載）',
        'desc':  '與 S6 相同 traffic 類型，離峰時段',
        #          T0  T1  T2  T3  T4  T5
        'ratio': [ 2,  2,  2,  2,  2,  2],   # 同 S6
        'mean':  30.0,   # 低負載（~167 UE）
    },
}

# ============================================================
# 場景分組
# ============================================================
TRAIN_SCENARIOS = [1, 2, 3, 4, 5, 6]    # -> S1_test ~ S6_test
TEST_SCENARIOS  = [7, 8, 9, 10, 11, 12]  # -> S7_test ~ S12_test


# ============================================================
# 若直接執行：印出設定摘要
# ============================================================
if __name__ == '__main__':
    print("=" * 65)
    print("  Scenario Configs（traffic_type_ratio.py）")
    print("=" * 65)
    traffic_names = ['Voice', 'Video', 'Game', 'ARVR', 'Normal', 'FTP']
    print(f"{'ID':>3}  {'Folder':<16} {'Name':<26} {'mean':>5}")
    print("-" * 65)
    for sid, cfg in SCENARIO_CONFIGS.items():
        folder = f"S{sid}_test"
        tag = 'TRAIN' if sid <= 6 else 'TEST '
        print(f"[{tag}] {sid:>2}  {folder:<16} {cfg['name']:<26} {cfg['mean']:>5.1f}")
        total = sum(cfg['ratio'])
        ratio_pct = [f"{cfg['ratio'][i]/total*100:.0f}%" for i in range(6)]
        print(f"           ratio: {cfg['ratio']}  ({', '.join(f'T{i}={p}' for i,p in enumerate(ratio_pct))})")
    print("=" * 65)
    print(f"訓練場景：{TRAIN_SCENARIOS}")
    print(f"測試場景：{TEST_SCENARIOS}")
    print()
    print("Traffic type 對應：")
    for i, n in enumerate(traffic_names):
        print(f"  T{i} = {n}")