# ============================================================
# Sionna_test.py  v24  — 真實 OpenCelliD BS + 全場景範圍
# ============================================================
#
# [v16] 改動說明
#
#   ① 室內/室外 UE 分類
#      N_INDOOR_UE  = 20（40%）: h=3.0m，模擬建築1樓室內
#      N_OUTDOOR_UE = 30（60%）: h=1.5m，模擬室外行人
#      總數 NUM_UE=50 不變
#      JSON 新增 "ue_type" 欄位供 RL agent 區分
#      物理依據：ITU-R P.2109-2 室外→室內穿透損耗中位數
#        現代玻璃建築  ~10 dB   (itu_glass)
#        傳統磚造建築  ~18 dB   (itu_brick / itu_concrete)
#        石造教堂      ~30 dB   (itu_marble)
#
#   ② 材質設定精簡
#      保留：教堂 marble/metal（Frauenkirche 是場景中心，必須保留）
#      移除：no-name-1~4 glass/brick 改回預設（concrete ~20 dB，影響有限）
#
#   ③ 渲染全部關閉（ENABLE_RENDER = False）
#      需要時改 True，或之後傳圖給 LLM 時再開
#
# ★ 程式總覽（此檔案在做什麼）★
# ─────────────────────────────────────────────────────────────
# 本程式利用 NVIDIA Sionna 射線追蹤（Ray Tracing, RT）引擎，
# 在慕尼黑（Munich）3D 城市場景中模擬 4G/5G NR 無線電通道，
# 最終產生供 RRM-DDPG 強化學習訓練使用的 MCS 時序 CSV 檔案。
#
# ──────────────── 五個執行階段 ────────────────
#
# [Step 0] 場景初始化
#   - 載入 Sionna 內建慕尼黑場景（3D 建築模型）
#   - 設定載波頻率（3.5 GHz）、天線陣列（1×1 全向天線）
#   - [v9 新增] 將建築材質由預設混凝土改為 ITU 玻璃（itu_glass）
#     → 穿透損耗從 ~25 dB 降至 ~3 dB，模擬現代玻璃幕牆都市環境
#   - 在場景中放置 6 個基站（BS0~BS5）作為 Transmitter
#
# [Step 1] 最佳 BS 覆蓋格點計算（best-BS grid）
#   - 以 10m 為間隔掃描整個場景（675 個格點）
#   - 每個格點放一個虛擬接收機，計算來自 6 個 BS 的路徑增益
#   - 找出每格點的「最佳 BS」（路徑增益最大者）
#   - [v13] MAX_DEPTH=5 + diffraction=True：室內格點有訊號
#   - 輸出：best_bs_region_pathgain.png（覆蓋地圖）、best_bs_grid.npy
#
# [Step 2] UE 位置初始化（coverage-aware placement）
#   - 優先把 70% UE 放在可同時看見 ≥2 個 BS 的格點
#     → 讓 RL 訓練有足夠的 handover 場景
#   - 剩餘 30% UE 放在單一 BS 覆蓋格點
#   - 輸出：scenario_layout.json（BS/UE 座標）、topology_bs_ue.png
#
# [Step 3] 場景渲染（3 個視角）
#   - View 1：正上方俯視（bird's-eye）
#   - View 2：西南方斜角（建築 + BS + UE 均可見）
#   - View 3：同斜角 + 射線追蹤路徑疊加
#   - 輸出：view1_birdseye.png / view2_oblique.png / view3_oblique_RT.png
#
# [Step 4] MCS 時序生成（三層衰落模型）
#   核心物理模型：
#     SNR(t) = TX_power(26dBm)
#            + PG_dB(t)     ← 大尺度：RT 插值路徑增益（UE 移動軌跡）
#            + shadow(t)    ← 中尺度：AR(1) 對數常態陰影衰落（去相關距離 20m）
#            + rayleigh(t)  ← 小尺度：Jakes 模型 Rayleigh 衰落（fd=16.3 Hz）
#            - noise_floor(-97 dBm)
#
#   [v13] RT 加入 diffraction=True + MAX_DEPTH=5：
#     室內路徑（穿牆後再反射）得以被找到
#     繞射路徑讓建築背面陰影區也有訊號（比 LOS 低 10~20 dB）
#
#   計算流程（每個 UE）：
#     1. 產生 5000 步隨機漫步軌跡（1.4 m/s 行人，TTI=0.5ms）
#     2. 在 20 個等間距路點（waypoints）執行 Sionna RT，取得路徑增益
#     3. 在 dB 域做線性插值，得到 5000 TTI 的完整路徑增益序列
#     4. 疊加 AR(1) 陰影衰落（ρ≈0.99993）
#     5. 疊加 Jakes Rayleigh 衰落（Tc≈30 TTI）
#     6. 用 3GPP TS 38.214 Table 5.2.2.1-3 查表轉換 SNR → MCS（0~27）
#     7. 存 checkpoint（可中斷後續跑）
#
#   輸出：
#     MCS_Sionna_BS1~6_UE50.csv（50×5000，每 BS 一個檔）
#     ue_trajectories.png（前 20 個 UE 的移動軌跡）
#     mcs_distribution.png（MCS 分布直方圖）
#
# ──────────────── 輸出檔案清單 ────────────────
#   SIONNA_RRM_RESULTS_v10/
#   ├── best_bs_region_pathgain.png  ← Step 1 覆蓋地圖
#   ├── best_bs_grid.npy             ← Step 1 格點資料（numpy）
#   ├── scenario_layout.json         ← Step 2 BS/UE 座標
#   ├── topology_bs_ue.png           ← Step 2 拓撲圖
#   ├── view1_birdseye.png           ← Bird's-eye
#   ├── view2~7_*.png                ← 7 個相機視角
#   ├── ue_trajectories.png          ← Step 4 UE 移動軌跡
#   ├── mcs_distribution.png         ← Step 4 MCS 分布
#   ├── MCS_Sionna_BS1_UE50.csv      ← Step 4 最終輸出
#   ├── MCS_Sionna_BS2_UE50.csv
#   ├── MCS_Sionna_BS3_UE50.csv
#   ├── MCS_Sionna_BS4_UE50.csv
#   ├── MCS_Sionna_BS5_UE50.csv
#   ├── MCS_Sionna_BS6_UE50.csv
#   └── mcs_checkpoint/              ← 每個 UE 算完後存檔（斷點續跑）
#       ├── ue_000.npy
#       └── traj_000.npy  ...
#
# ──────────────── v1→v16 版本演進 ────────────────
#   v8     : 移動 UE + Jakes 衰落
#   v9     : itu_glass 建材，Grid 覆蓋 72→83%
#   v10    : 個別建築材質 + 真實 BS 坐標
#   v11    : 4→6 BS Dense Urban Micro
#   v12    : 7 相機視角 + 論文引述
#   v13    : MAX_DEPTH 3→5 + diffraction=True（室內覆蓋）
#   v14    : [棄用] RadioMapSolver + 9BS（API錯誤）
#   v15    : 4BS 現實地理位置（GPS查證）
#   v16    : [此版本] 室內/室外 UE 分類 + 精簡材質 + 渲染開關
# ============================================================

import os, json
import numpy as np

import sionna.rt
# load_scene     : 載入內建/自訂場景（Munich 為內建）
# PlanarArray    : 天線陣列（1×1 全向天線）
# Transmitter    : 基站（TX）
# Receiver       : 用戶設備（RX/UE）
# PathSolver     : 射線追蹤求解器（計算多路徑）
# ITURadioMaterial: ITU-R P.2040-3 標準建材（有頻率相關的 εr/σ）
# RadioMaterial  : 自訂建材（固定 εr/σ）
from sionna.rt import load_scene, PlanarArray, Transmitter, Receiver, PathSolver
from sionna.rt import ITURadioMaterial, RadioMaterial

# Camera 在部分 Sionna 版本為選用套件，以 try/except 保護
try:
    from sionna.rt import Camera
    _HAS_CAMERA = True
except ImportError:
    _HAS_CAMERA = False

import matplotlib
matplotlib.use('Agg')   # 無 GUI 模式，避免在 SSH/server 環境報錯
import matplotlib.pyplot as plt

# 相容新舊版 matplotlib 的 colormap 取得方式
try:
    import matplotlib.colormaps as _mcm
    def _get_cmap(name, n): return _mcm.get_cmap(name, n)
except Exception:
    def _get_cmap(name, n): return plt.cm.get_cmap(name, n)   # matplotlib < 3.7


# ==============================================================
# 工具函式（Helpers）
# ==============================================================

def f3(x, y, z):
    """將座標轉為 float list，Sionna API 要求 position 為 [float, float, float]。"""
    return [float(x), float(y), float(z)]

def safe_remove(scene, name):
    """安全移除 Transmitter/Receiver，若不存在則忽略（避免 KeyError）。"""
    try:
        scene.remove(name)
    except Exception:
        pass

def list_tx(scene):
    """列出目前場景中所有 Transmitter 的名稱。"""
    try:
        return list(scene.transmitters.keys())
    except Exception:
        return []

def list_rx(scene):
    """列出目前場景中所有 Receiver 的名稱。"""
    try:
        return list(scene.receivers.keys())
    except Exception:
        return []

def paths_has_segments(paths):
    """
    防禦性檢查：paths 物件是否有可渲染的路徑。
    某些 TX/RX 組合下 RT 回傳 0 條路徑，直接渲染會 crash。
    """
    if paths is None:
        return False
    try:
        a, _ = paths.cir(out_type="numpy")
        return a.size > 0
    except Exception:
        return False

def make_camera(cam_pos, look_at):
    """
    嘗試多種 Camera() 建構子簽名，兼容不同 Sionna 版本。
    若所有版本都失敗則回傳 None（渲染步驟會自行跳過）。
    """
    for ctor in [
        lambda: Camera(cam_pos, look_at=look_at),
        lambda: Camera(position=cam_pos, look_at=look_at),
        lambda: Camera(cam_pos),
    ]:
        try:
            return ctor()
        except TypeError:
            continue
    return None


# ==============================================================
# [Step 4 輔助] 移動 UE 軌跡生成
# ==============================================================
def generate_trajectory(start_xy, covered_xys, rng, n_steps, speed_ms, dt=0.5e-3):
    """
    為單一 UE 產生隨機漫步（Random Walk）軌跡。

    物理意義：
      模擬行人在都市環境中的移動，每個 TTI（0.5ms）移動一小步，
      方向隨機偏轉 ±15°，遇到覆蓋範圍邊界時反彈。

    參數：
      start_xy   : UE 初始位置 (x, y)，單位公尺
      covered_xys: Step 1 計算的覆蓋格點集合，用於設定邊界
      rng        : numpy 亂數生成器
      n_steps    : 總步數 = TIME_STEPS = 5000
      speed_ms   : 移動速度（m/s），預設 1.4 m/s（3GPP 行人速度）
      dt         : 每步時間間隔（s），TTI = 0.5ms = 0.0005s

    回傳：
      traj: shape (n_steps, 2)，每個 TTI 的 (x, y) 座標
    """
    traj = np.zeros((n_steps, 2))
    traj[0] = start_xy
    dist_per_step = speed_ms * dt   # 每 TTI 移動距離：1.4 × 0.0005 = 0.0007 m = 0.7mm

    # [v23] 使用真實場景安全邊界（不依賴 covered_xys 大小）
    # 避免 covered_xys 過少時 UE 被鎖在 10m 小框 → RT crash
    xmin = SCENE_XMIN + SCENE_MARGIN
    xmax = SCENE_XMAX - SCENE_MARGIN
    ymin = SCENE_YMIN + SCENE_MARGIN
    ymax = SCENE_YMAX - SCENE_MARGIN

    heading = rng.uniform(0, 2*np.pi)   # 初始方向角（隨機）
    for t in range(1, n_steps):
        # 每步方向隨機偏轉 ±15°（高斯擾動，std=15°）
        heading += rng.normal(0, np.radians(15))
        dx = dist_per_step * np.cos(heading)
        dy = dist_per_step * np.sin(heading)
        nx = traj[t-1, 0] + dx
        ny = traj[t-1, 1] + dy
        # 邊界反彈：超出範圍時鏡射方向
        if nx < xmin or nx > xmax:
            heading = np.pi - heading   # X 軸反彈
            nx = np.clip(nx, xmin, xmax)
        if ny < ymin or ny > ymax:
            heading = -heading          # Y 軸反彈
            ny = np.clip(ny, ymin, ymax)
        traj[t] = [nx, ny]
    return traj


# ==============================================================
# [Step 4 輔助] Jakes 小尺度 Rayleigh 衰落
# ==============================================================
def jakes_fading(n_samples, fd_hz, fs_hz, rng, n_sinusoids=20):
    """
    Clarke/Jakes 模型：產生小尺度 Rayleigh 衰落包絡（功率，線性尺度）。

    物理意義：
      都市環境中，來自多個方向的散射波疊加形成 Rayleigh 衰落。
      Jakes 模型用 N 個餘弦波疊加近似此效應，每個波有隨機相位。
      Doppler 頻率 fd = v/λ 決定衰落快慢（相干時間 Tc ≈ 1/(4fd)）。

    參數：
      n_samples  : 總取樣數（= TIME_STEPS = 5000）
      fd_hz      : Doppler 頻率（Hz）= v/λ = 1.4/(3e8/3.5e9) = 16.3 Hz
      fs_hz      : 取樣率（Hz）= 1/TTI = 1/0.0005 = 2000 Hz
      rng        : numpy 亂數生成器
      n_sinusoids: 疊加正弦波數量，20 個已足夠逼近 Rayleigh 分布

    回傳：
      envelope: shape (n_samples,)，歸一化功率衰落因子（均值=1）
    """
    t = np.arange(n_samples) / fs_hz    # 時間軸（秒）

    fading_i = np.zeros(n_samples)      # 同相分量（In-phase）
    fading_q = np.zeros(n_samples)      # 正交分量（Quadrature）

    # N 個隨機相位的正弦波（模擬來自不同方向的散射）
    alphas = rng.uniform(0, 2*np.pi, n_sinusoids)
    thetas = rng.uniform(0, 2*np.pi, n_sinusoids)
    for n in range(n_sinusoids):
        # 第 n 個散射波的 Doppler 頻移（cos 分布模擬等向散射）
        fn = fd_hz * np.cos(2*np.pi*n / n_sinusoids)
        fading_i += np.cos(2*np.pi*fn*t + thetas[n])
        fading_q += np.sin(2*np.pi*fn*t + alphas[n])

    # Rayleigh 包絡（I² + Q²）/ N → 歸一化使均值功率 = 1
    envelope = (fading_i**2 + fading_q**2) / n_sinusoids
    envelope = envelope / np.mean(envelope)
    return envelope


# ==============================================================
# ★ v9 → v12 論文引述（Paper Citations）★
# ==============================================================
#
# ┌─────────────────────────────────────────────────────────────┐
# │ [v9] Layer 1 — 大尺度路徑損耗（Ray Tracing 插值）            │
# ├─────────────────────────────────────────────────────────────┤
# │ 依據：                                                       │
# │   Hoydis, J., Ait Aoudia, F., Cammerer, S., Nimier-David,  │
# │   M., Binder, N., Marcus, G., & Keller, A. (2023).         │
# │   "Sionna RT: Differentiable Ray Tracing for Radio          │
# │   Propagation Modeling."                                    │
# │   arXiv preprint arXiv:2303.11103.                          │
# │                                                             │
# │   Sionna RT 使用 Mitsuba 3 射線追蹤引擎，支援鏡面反射、      │
# │   diffuse scattering 及一階繞射，能計算 CIR 對材質參數        │
# │   (εr, σ)、天線方向、位置等的可微梯度。本程式利用 RT          │
# │   取得每個移動 waypoint 的路徑增益，再做 dB 域插值。          │
# └─────────────────────────────────────────────────────────────┘
#
# ┌─────────────────────────────────────────────────────────────┐
# │ [v9] Layer 2 — 中尺度陰影衰落（AR(1) log-normal）           │
# ├─────────────────────────────────────────────────────────────┤
# │ 依據：                                                       │
# │   3GPP TR 38.901 V17.0.0, "Study on Channel Model for       │
# │   Frequencies from 0.5 to 100 GHz," Table 7.5-6, 2022.     │
# │   → UMi-Street Canyon NLOS：σ_SF = 4.0 dB                  │
# │                                                             │
# │   ITU-R Rec. P.1816, "The prediction of the time and the   │
# │   spatial profile for broadband land mobile services using  │
# │   UHF and SHF bands."                                       │
# │   → 空間自相關函式：R(Δx) = exp(−Δx / d_cor)               │
# │     d_cor = 20m（UMi 行人速度場景）                          │
# │                                                             │
# │   AR(1) 係數：ρ = exp(−Δx_step / d_cor) ≈ 0.99993          │
# │   Δx_step = UE_SPEED × TTI = 1.4 m/s × 0.5 ms = 0.0007 m  │
# └─────────────────────────────────────────────────────────────┘
#
# ┌─────────────────────────────────────────────────────────────┐
# │ [v9] Layer 3 — 小尺度 Rayleigh 衰落（Jakes 模型）           │
# ├─────────────────────────────────────────────────────────────┤
# │ 依據：                                                       │
# │   Jakes, W.C. (1974). "Microwave Mobile Communications."   │
# │   IEEE Press, New York.                                     │
# │   → Clarke/Jakes 模型：多個同等功率散射體，均勻到達角分布    │
# │   → 多普勒頻率：fd = v/λ = 1.4/0.0857 ≈ 16.3 Hz            │
# │   → 相干時間：Tc ≈ 0.423/fd ≈ 26 ms ≈ 31 TTI（@TTI=0.5ms）  │
# └─────────────────────────────────────────────────────────────┘
#
# ┌─────────────────────────────────────────────────────────────┐
# │ [v9] SNR → MCS 查表                                         │
# ├─────────────────────────────────────────────────────────────┤
# │ 依據：                                                       │
# │   3GPP TS 38.214 V17.3.0, Table 5.2.2.1-3, 2022.          │
# │   "NR Physical layer procedures for data."                  │
# │   → 64QAM MCS 0~27，對應 CQI 1~15                           │
# └─────────────────────────────────────────────────────────────┘
#
# ┌─────────────────────────────────────────────────────────────┐
# │ [v10] 個別建築材質 — ITU-R P.2040 電磁特性                  │
# ├─────────────────────────────────────────────────────────────┤
# │ 依據：                                                       │
# │   ITU-R Rec. P.2040-3, "Effects of building materials and  │
# │   structures on radiowave propagation above about 100 MHz." │
# │   International Telecommunication Union, 2023.             │
# │   → 每種材質在 3.5 GHz 的穿透損耗：                         │
# │       marble（0.6m）：~30 dB → 教堂（Frauenkirche 等）      │
# │       metal（0.01m）：~40 dB → 教堂金屬頂                   │
# │       glass（0.1m） ：~3 dB  → 現代商辦（no-name-1/3）      │
# │       brick（0.3m） ：~15 dB → 老磚造建築（no-name-2/4）    │
# │                                                             │
# │   驗證標準：                                                 │
# │   3GPP TR 38.901, Table 7.4.3-1, "O2I Building Penetration │
# │   Loss — High loss model (IRR glass + concrete)."           │
# └─────────────────────────────────────────────────────────────┘
#
# ┌─────────────────────────────────────────────────────────────┐
# │ [v11] 6 BS Dense Urban Micro 密度                           │
# ├─────────────────────────────────────────────────────────────┤
# │ 依據：                                                       │
# │   3GPP TR 36.873 V12.7.0, "Study on 3D channel model for   │
# │   LTE," Table 6-1, 2017.                                    │
# │   → 3D-UMi：19 micro sites, ISD target = 200m             │
# │   → Dense Urban 允許 ISD 縮至 100m                          │
# │   本版 mean ISD = 127m，min = 74m → Dense Urban Micro ✅   │
# │                                                             │
# │   BS 高度 22m：                                             │
# │   Munich Altstadt 建築高度法規：建築物高度上限 = 兩座        │
# │   Frauenkirche 塔頂（99m）以下，大多數屋頂高度 ≤ 25m。      │
# └─────────────────────────────────────────────────────────────┘
#
# ┌─────────────────────────────────────────────────────────────┐
# │ [v12] 場景真實度提升方向（未來工作）                         │
# ├─────────────────────────────────────────────────────────────┤
# │ 1. 3GPP TR 38.901 散射模型（diffuse scattering）            │
# │    → 目前使用 diffuse_reflection=True，可增加 S 參數調整     │
# │      粗糙表面散射強度（Sionna RT scattering_coefficient）   │
# │ 2. 扇型天線（Sectored Antenna Pattern）                     │
# │    → 3GPP TR 38.901 3D 天線模型，±65° 半功率波束寬          │
# │    → 可改用 Sionna PlanarArray(pattern="3gpp_38.901_tr")    │
# │ 3. 植被衰落（Foliage Attenuation）                          │
# │    → ITU-R P.833-9：葉叢衰減 0.2 dB/m @ 3.5 GHz           │
# │ 4. O2I 穿透損耗（Outdoor-to-Indoor）                        │
# │    → 3GPP TR 38.901 Table 7.4.3-1 High/Low loss model      │
# │    → 可在 UE 進入建築時動態增加 10~20 dB 損耗               │
# │ 5. 3 扇區化（3 sectors per BS）                             │
# │    → 6 BS × 3 sectors = 18 TX → 更真實的 sectored 覆蓋    │
# └─────────────────────────────────────────────────────────────┘
#
# ==============================================================
# 參數設定（Parameters）
# ==============================================================

# ── 亂數種子（固定確保結果可重現）
RNG_SEED        = 2026
CARRIER_FREQ_HZ = 3.5e9    # 載波頻率：3.5 GHz（5G NR Sub-6GHz 常用頻段）

# ── [v24] 基站位置（6 BS）
# 來源：OpenCelliD（MCC=262, MNC=1, LTE）由 extract_bs_from_opencellid.py 自動篩選
# 座標系：原點 = Neues Rathaus / Marienplatz（mesh AABB 反推）
#   x（東）= (lon - 11.57541) × 74150
#   y（北）= (lat - 48.13773) × 111320
#
# 選取條件：
#   ① radio=LTE, MNC=1（Deutsche Telekom）
#   ② 在場景 mesh AABB 範圍內（x:[-806,+670] y:[-689,+517]）
#   ③ samples≥20（高可信度，位置誤差 < 100m）
#   ④ Urban Macro 模式：ISD≥300m，greedy 選取空間均勻的 6 個
#
#   BS0  eNB 101509  Neuhauser Str.18（Oberpollinger）  samples=109  西北
#        → senderlistemuc.de 確認：Telekom 三扇區宏站
#
#   BS1  eNB 101505  Kaufingerstr.1-5（Galeria）        samples=102  東中
#        → senderlistemuc.de 確認：Telekom 三扇區宏站
#
#   BS2  eNB 105651  南部                               samples=65   南西
#   BS3  eNB 118705  東南                               samples=51   東南
#   BS4  eNB 129207  Sonnenstr.26 附近                  samples=50   西南
#        → senderlistemuc.de 確認：Telekom 三扇區宏站
#
#   BS5  eNB 117397  南中央                             samples=40   南
#
# [v25] 500×500m 子場景（中心 220,-185），四象限各一 BS，全圖有訊號
# 場景範圍: x=[-30,470]  y=[-435,65]
# 來源：extract_bs_from_opencellid.py，OpenCelliD LTE MNC=1 Telekom
#
#   BS0  eNB 101505  Galeria/Kaufingerstr.1-5  NE  samples=52  ← senderlistemuc.de ✅
#   BS1  eNB 121441  Tal 8 Hotel Schlicker      NW  samples=33  ← senderlistemuc.de ✅
#   BS2  eNB 118705  East-South                 SE  samples=41
#   BS3  eNB 133764  West                       SW  samples=18
#
BS_POS = [
    [  348,   19],  # BS0  eNB 101505  Galeria/Kaufingerstr  NE  samples=52 ✅
    [   96, -181],  # BS1  eNB 121441  Tal 8 Hotel Schlicker NW  samples=33 ✅
    [  266, -337],  # BS2  eNB 118705  East-South            SE  samples=41 ✅
    [  -30, -204],  # BS3  eNB 133764  West                  SW  samples=18 ✅
]
#   ISD min=128m  mean=302m  max=439m  → Urban Micro/Macro (3GPP TR 36.873) ✅
# [v24d] 6 BS — 場景內真實 OpenCelliD LTE Telekom eNB（僅用場景內 cells 選取）
# 來源：先跑 extract_bs_from_opencellid.py 確認，再手動核對 CSV
# 場景 x=[-50,450] y=[-360,160]，中心≈(200,-90)
#
#   eNB 101505  NE角  ( 348,  19)  samples=52  ✅  Galeria/Kaufingerstr (in-scene cells)
#   eNB 121441  SW    (  96,-182)  samples=33  ✅  Tal 8 Hotel Schlicker
#   eNB 118705  SE角  ( 266,-337)  samples=23  ✅  東南
#   eNB 133764  SW角  ( -30,-204)  samples=18  ✅  Isartor 附近
#   eNB 106188  NW中  (  14,  19)  samples=13  ⚠️  Marienstr 附近
#   eNB 118039  NW角  (  96, 141)  samples=9   ⚠️  北側
#
# ISD: min=128m  mean=310m  max=507m → Urban Micro/Macro
BS_POS = [
    [  348,   19],  # BS0  eNB 101505  NE  Galeria Kaufingerstr.    samples=52 ✅
    [   96, -182],  # BS1  eNB 121441  SW  Tal 8 Hotel Schlicker    samples=33 ✅
    [  266, -337],  # BS2  eNB 118705  SE  South-East               samples=23 ✅
    [  -30, -204],  # BS3  eNB 133764  SW  Isartor area             samples=18 ✅
    [   14,   19],  # BS4  eNB 106188  NW  Marienstr.               samples=13 ⚠️
    [   96,  141],  # BS5  eNB 118039  NW  North                    samples=9  ⚠️
]
#   ISD min=128m  max=507m  mean=310m  → Urban Micro/Macro (3GPP TR 36.873)
BS_HEIGHT         = 25.0    # [v24e] 25m（UMa 建議值，3GPP TR 36.873）
BS_DISPLAY_RADIUS = 3.0     # Sionna 渲染時 BS 圖示半徑（不影響 RT）
NUM_UE            = 50      # UE 總數（對應原專案 MCS_PPP_BS*_UE50.csv）
UE_HEIGHT         = 1.5     # 室外 UE 高度（公尺），模擬手持設備

# ── [v16] 室內/室外 UE 分類
# 物理依據：ITU-R P.2109-2「Building Entry Loss」
#   3.5 GHz 室外→室內穿透損耗中位數：
#     現代玻璃建築（低損耗）:  ~10 dB
#     傳統磚造建築（傳統損耗）: ~18 dB
#   → 室內 UE 不是沒有訊號，而是有額外 10~18 dB 衰減
#   Sionna 的 refraction=True + depth=5 自動計算穿牆路徑，
#   不需手動加衰減，只需給不同高度區分室內/室外
N_INDOOR_UE      = 20       # 室內 UE 數（40%）
N_OUTDOOR_UE     = 30       # 室外 UE 數（60%）
UE_HEIGHT_INDOOR = 3.0      # 室內 UE 高度（1樓室內，高於道路面）
# N_INDOOR_UE + N_OUTDOOR_UE 必須 = NUM_UE
assert N_INDOOR_UE + N_OUTDOOR_UE == NUM_UE, "Indoor+Outdoor UE 總數必須等於 NUM_UE"

# ── [v16] 渲染開關（False = 跳過所有渲染，加速計算）
# 需要圖片時改 True（例如要傳給 LLM 分析場景時）
ENABLE_RENDER    = True

# ──────────────────────────────────────────────────────────────
# [v10] 建築材質設定 — 改為個別建築各自指定
# ──────────────────────────────────────────────────────────────
# 不再用單一材質套用全部，而是依真實慕尼黑建築特性分別設定：
#
# 教堂（Frauenkirche/Heilig_Geist/St__Peter）：
#   → itu_marble（大理石/石灰岩，牆厚 0.6m）
#   → 穿透損耗 ~30 dB/牆，幾乎不穿透（15世紀石造教堂）
#   → 金屬頂部 itu_metal，幾乎完全反射
#
# 商業建築 no-name-1/3（Kaufingerstrasse 現代商辦）：
#   → itu_glass（玻璃幕牆，牆厚 0.1m）
#   → 穿透損耗 ~3 dB/牆（現代辦公樓）
#
# 商業建築 no-name-2/4（Altstadt 舊式磚造住宅/店面）：
#   → itu_brick（磚牆，牆厚 0.3m）
#   → 穿透損耗 ~15 dB/牆
#
# [v10 廢棄] BUILDING_MATERIAL 單一材質參數
# 改用 apply_building_material_realistic() 函式
BUILDING_MATERIAL = "realistic"  # v10: 使用個別材質設定

# ── 射線追蹤（RT）設定：MCS 計算用
# MAX_DEPTH     : 最多反射/折射次數
#   [v12] 3 → [v13] 5：室外BS→室內UE 需要 depth≥4~5 才能跑完完整路徑
#   典型室內路徑：BS→反射(1)→反射(2)→穿牆(3)→室內反射(4)→UE(5)
# SAMPLES_PER_SRC: 每個 TX 發射的射線數
#   [v12] 40000 → [v13] 100000：depth 增加後需要更多射線才能命中窄角入射
# USE_DIFFRACTION: [v13 新增] 繞射
#   建築邊角產生 Knife-edge 繞射波，讓陰影區（建築背面）有訊號
#   對應 ITU-R P.526 繞射模型
MAX_DEPTH       = 5
SAMPLES_PER_SRC = 100000
USE_LOS         = True
USE_SPECULAR    = True
USE_DIFFUSE     = False  # [v24e] 主實驗關閉 diffuse（減少計算量，LOS+Specular 為主）
USE_REFRACTION  = True      # v9 新增：允許訊號穿透建築物
USE_DIFFRACTION = True      # v13 新增：允許訊號繞過建築邊角（陰影區）

# ── [v23] 真實場景邊界（由 mesh AABB 確認）
# 執行方式：
#   for obj in scene.objects.values():
#       v = obj.mi_mesh.vertex_positions_buffer().numpy().reshape(-1,3)
#       xmin = min(xmin, v[:,0].min()) ...
# 結果：x=[-805.6, 669.9]  y=[-688.6, 517.0]
# [v25] 500×500m，中心=(0,0)=Neues Rathaus/Marienplatz
# GPS 原點: 48.13773°N 11.57541°E（Neues Rathaus mesh 反推）
# [v25] 500×500m 子場景（中心 220,-185，四象限各一 BS）
SCENE_XMIN, SCENE_XMAX =  -50.0, 450.0   # 500m 東西
SCENE_YMIN, SCENE_YMAX = -360.0, 160.0   # 520m 南北
SCENE_MARGIN = 10.0   # 邊界安全緩衝（m）

# ── 射線追蹤設定：Grid 覆蓋地圖用
# [v13] MAX_DEPTH_GRID 3→5、SAMPLES_PER_SRC_GRID 8000→50000
#   與 MCS 計算用相同物理設定，確保 Grid 覆蓋地圖與實際 MCS 一致
GRID_STEP_M          = 20.0     # [v24d] 20m×20m，500×520m → 25×26=650 格點全圖掃描
MAX_DEPTH_GRID       = 5        # [v24d] depth=6 會 OOM；depth=5 是上限
SAMPLES_PER_SRC_GRID = 15000   # [v24d] 6TX×15000；30000 會 OOM → 靜默全黑
USE_LOS_GRID         = True
USE_SPECULAR_GRID    = True
USE_DIFFUSE_GRID     = False  # [v24e] Grid 同步關閉 diffuse
USE_REFRACTION_GRID  = True
USE_DIFFRACTION_GRID = True     # v13 新增

# ── 鏈路預算（Link Budget）
# TX_POWER_DBM     : 發射功率（26 dBm ≈ 400mW，v6 從 20dBm 提升以增加覆蓋）
# BW               : 系統頻寬（10 MHz）
# NOISE_FIGURE_DB  : 接收機雜訊指數（7 dB，典型值）
# THERMAL_NOISE    : 熱雜訊功率密度（-174 dBm/Hz，室溫 300K）
# → 雜訊底限 = -174 + 7 + 10log(10e6) = -97 dBm
TX_POWER_DBM             = 38   # [v24e] 38 dBm（UMa BS power，3GPP TR 36.873 UMa 建議值）
BW                       = 20e6   # [v24e] 20 MHz（SCS=30kHz, 66 PRB）
NOISE_FIGURE_DB          = 7
THERMAL_NOISE_DBM_PER_HZ = -174  # dBm/Hz；BW=20MHz → floor=-174+7+73=-94dBm

# ──────────────────────────────────────────────────────────────
# [v8 新增] 移動 UE 三層衰落模型參數
# ──────────────────────────────────────────────────────────────
# 為什麼用移動 UE 而非固定 UE + AR(1)：
#   AR(1)：人工數學相關，沒有物理意義，UE 位置固定不變
#   移動 UE：幾何位置真正改變 → 路徑損耗自然連續變化 → 符合 Digital Twin 定義
#
# 速度計算：
#   1.4 m/s（3GPP TR 38.901 Table 7.2-1 行人速度）
#   TTI = 0.5ms → 每 TTI 移動 = 1.4 × 0.0005 = 0.7mm
#   5000 TTI（2.5秒）總位移 ≈ 3.5m
#
# Doppler 頻率：
#   λ = c/f = 3e8/3.5e9 = 0.0857m
#   fd = v/λ = 1.4/0.0857 = 16.3 Hz
#   相干時間 Tc ≈ 1/(4fd) = 15ms ≈ 30 TTI
#   → 相鄰 TTI 高度相關（lag-1 ACF ≈ 0.99）
#
# 計算量優化：
#   N_RT_WAYPOINTS = 20（每 UE 只在 20 個路點跑 RT，其他插值）
#   總 RT calls = 50 × 20 = 1000（v8 比 v6 快 5 倍）
UE_SPEED_MS        = 0.833   # [v24e] 0.833 m/s = 3 km/h（UMa 慢速行人，0-3 km/h）
N_RT_WAYPOINTS     = 20      # 每個 UE 的 RT 路點數（其餘 TTI 用插值）
SHADOW_FADING_STD_DB = 4.0   # dB，陰影衰落標準差（log-normal）
ENABLE_SMALL_SCALE = True    # 是否啟用 Jakes Rayleigh 小尺度衰落

TIME_STEPS   = 5000     # 每個 UE 的 MCS 時序長度（= 訓練 CSV 的欄數）

# [v6] 全零 MCS UE 的最大重試替換次數
MAX_REPLACE_ATTEMPTS = 10

# ── 輸出目錄
OUTPUT_DIR     = "SIONNA_RRM_RESULTS_v24e"  # v24e: UMa params, 8x4 tr38901, BW=20MHz
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "mcs_checkpoint")
os.makedirs(OUTPUT_DIR,     exist_ok=True)   # 確保目錄存在
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ── 渲染（Render）設定
RENDER_RESOLUTION  = (1920, 1080)
RENDER_SAMPLES     = 128           # 渲染取樣數（越高品質越好、越慢）
TXRX_DISPLAY_RADIUS = 3.0

# ──────────────────────────────────────────────────────────────
# [v24d] 7 相機視角設定
# 場景: x=[-50,450] y=[-360,160]，中心 (200,-90)，500×520m
# BS0(348,19)NE  BS1(96,-182)SW  BS2(266,-337)SE
# BS3(-30,-204)SW  BS4(14,19)NW  BS5(96,141)NW
# ──────────────────────────────────────────────────────────────
# 視角 1：Bird's-eye 正上方俯視（h=600m，FOV=60°，可見整個 500m 場景）
CAM1_POS     = [ 200.0,  -90.0, 600.0]
CAM1_LOOKAT  = [ 200.0,  -90.0,   0.0]
CAM1_FOV     = 60

# 視角 2：西南方斜角（從 SW 角往 NE 望，可見 BS3/BS1/BS0）
CAM2_POS     = [-200.0, -440.0, 280.0]
CAM2_LOOKAT  = [ 200.0,  -90.0,  20.0]
CAM2_FOV     = 55

# 視角 3：北側俯瞰（從北方往南看，可見 BS5/BS4/BS0）
CAM3_POS     = [ 200.0,  460.0, 200.0]
CAM3_LOOKAT  = [ 200.0,  -90.0,  10.0]
CAM3_FOV     = 50

# 視角 4：街道平視（Kaufingerstr 附近，從西向東，h=15m 避免全黑）
# 原 h=5m 在 Munich 3D mesh 中會被建築物正面擋住 → 全黑
# 改為 h=15m（2樓高度），視角可跨越一般建築
CAM4_POS     = [ -30.0,  -37.0,  15.0]
CAM4_LOOKAT  = [ 430.0,  -37.0,  15.0]
CAM4_FOV     = 75

# 視角 5：東南方斜角（從 SE 往 NW 望，可見 BS2/BS0/BS5）
CAM5_POS     = [ 600.0, -440.0, 280.0]
CAM5_LOOKAT  = [ 200.0,  -90.0,  20.0]
CAM5_FOV     = 55

# 視角 6：西南斜角 + RT 路徑疊加（同 View 2）
CAM6_POS     = [-200.0, -440.0, 280.0]
CAM6_LOOKAT  = [ 200.0,  -90.0,  20.0]
CAM6_FOV     = 55

# 視角 7：低空廣角鳥瞰（h=200m，6 個 BS 位置一目瞭然）
CAM7_POS     = [  50.0,   10.0, 200.0]
CAM7_LOOKAT  = [ 200.0,  -90.0,   0.0]
CAM7_FOV     = 85

SCENE_CENTER       = [200.0, -90.0]  # 場景中心（v24d: 500×520m）
BIRDSEYE_HEIGHT    = 600.0


# ==============================================================
# 3GPP TS 38.214 SNR → MCS 查找表
# ==============================================================
# 依據 3GPP TS 38.214 Table 5.2.2.1-3（64QAM，CQI → MCS 對應）
# 格式：(SNR 門限 dB, MCS 等級)
# 若 SNR ≥ 門限，則使用對應 MCS（查表取最大滿足門限）
# MCS 0 = QPSK 最低碼率；MCS 27 = 64QAM 最高碼率
SNR_TO_MCS_TABLE = [
    (-6.7,0),(-4.7,1),(-2.3,2),(0.2,3),(2.4,4),(4.3,5),(5.9,6),(8.1,7),
    (10.3,8),(11.7,9),(14.1,10),(15.0,11),(16.3,12),(17.7,13),(19.2,14),
    (20.8,15),(22.7,16),(24.4,17),(25.9,18),(27.7,19),(28.7,20),(29.7,21),
    (30.7,22),(33.6,23),(34.8,24),(35.8,25),(36.8,26),(37.8,27),
]


# ==============================================================
# [v10] 建築材質修改函式 — 每棟建築個別指定
# ==============================================================
def apply_building_material_realistic(scene):
    """
    [v16 精簡版] 只設定教堂材質，商業建築保持預設（concrete）。

    保留理由：
      Frauenkirche / Heilig_Geist / St__Peter 是場景中心大型遮蔽物，
      marble（穿透損耗 ~30 dB）vs 預設 concrete（~20 dB）差異達 10 dB，
      對 coverage map 影響顯著，必須保留。

    移除理由：
      no-name-1~4（商業建築）玻璃/磚牆 vs concrete 差異 <5~15 dB，
      但 pathgain 中位數已達 -87 dB（SNR ~36 dB），
      移除後 RL 訓練用的 MCS 分布影響有限，且可減少材質設定出錯風險。

    材質依據：ITU-R Recommendation P.2040-3 (2023)
      itu_marble @ 3.5 GHz: εr≈7.07, σ≈0.018 S/m, loss ~30 dB/60cm wall
      itu_metal  @ 3.5 GHz: σ≈1×10⁷ S/m,          loss ~40 dB（幾乎全反射）
    """
    mat_marble = ITURadioMaterial("mat_marble", itu_type="marble", thickness=0.6)
    mat_metal  = ITURadioMaterial("mat_metal",  itu_type="metal",  thickness=0.01)

    MATERIAL_MAP = {
        "Frauenkirche-itu_marble": mat_marble,
        "Frauenkirche-itu_metal":  mat_metal,
        "Heilig_Geist-itu_marble": mat_marble,
        "Heilig_Geist-itu_metal":  mat_metal,
        "St__Peter-itu_marble":    mat_marble,
        "St__Peter-itu_metal":     mat_metal,
        # no-name-1~4 intentionally omitted → 使用預設 concrete (~20 dB)
    }
    LOSS_DESC = {"mat_marble": "~30 dB/牆", "mat_metal": "~40 dB/牆"}

    objs = getattr(scene, "scene_objects", None) or getattr(scene, "_scene_objects", {})
    print("[v16 材質設定 — 教堂 only]")
    print(f"  {'物件名稱':<38} {'材質':<12} {'穿透損耗'}")
    print("  " + "-"*60)
    changed = 0
    for obj_name, obj in objs.items():
        if obj_name in MATERIAL_MAP:
            m = MATERIAL_MAP[obj_name]
            try:
                obj.radio_material = m
                changed += 1
                print(f"  ✅ {obj_name:<38} {m.name:<12} {LOSS_DESC.get(m.name,'')}")
            except Exception as e:
                print(f"  ❌ {obj_name:<38} 設定失敗: {e}")
        else:
            print(f"  ── {obj_name:<38} (預設 concrete ~20 dB)")
    print(f"  共修改 {changed} 個物件（其餘保留預設 concrete）")
    return changed


def verify_materials(scene):
    """[v16] 只驗教堂材質，no-name-1~4 不驗（已改回預設 concrete）"""
    EXPECTED = {
        "Frauenkirche-itu_marble": "mat_marble",
        "Frauenkirche-itu_metal":  "mat_metal",
        "Heilig_Geist-itu_marble": "mat_marble",
        "Heilig_Geist-itu_metal":  "mat_metal",
        "St__Peter-itu_marble":    "mat_marble",
        "St__Peter-itu_metal":     "mat_metal",
    }
    LOSS = {"mat_marble": "~30 dB/牆", "mat_metal": "~40 dB/牆"}
    objs = getattr(scene, "scene_objects", None) or getattr(scene, "_scene_objects", {})
    print("\n[材質驗證（教堂 only）]")
    ok = 0
    for name, exp in EXPECTED.items():
        obj = objs.get(name)
        if obj is None:
            print(f"  ⚠️  {name}: 物件不存在")
            continue
        mat_name = obj.radio_material.name if obj.radio_material else "None"
        if mat_name == exp:
            ok += 1
            print(f"  ✅ {name:<38} {mat_name:<12} {LOSS.get(mat_name,'')}")
        else:
            print(f"  ❌ {name:<38} 應為 {exp}，實際 {mat_name}")
    total = len(EXPECTED)
    print(f"  驗證：{ok}/{total}  {'✅ 全部通過' if ok==total else '❌ 有問題'}\n")


# ==============================================================
# SNR → MCS 轉換（3GPP TS 38.214 查表）
# ==============================================================
def snr_to_mcs(snr_db):
    """
    依據 3GPP TS 38.214 Table 5.2.2.1-3 將 SNR 轉換為 MCS 等級。
    採用線性掃描：SNR 越高，可使用的 MCS 越高（最大為 27）。
    """
    mcs = 0
    for thr, idx in SNR_TO_MCS_TABLE:
        if snr_db >= thr:
            mcs = idx
    return mcs


# ==============================================================
# 路徑增益計算（Path Gain）
# ==============================================================
def compute_path_gain(paths, bs_idx, ue_idx=0):
    """
    從 Sionna PathSolver 的輸出取出特定 BS 對特定 UE 的路徑增益。

    paths.cir() 回傳通道衝激響應（CIR）：
      a: shape [batch=1, num_rx, num_tx, num_rx_ant=1, num_paths, num_tx_ant=1]
    路徑增益 = 所有路徑的複數振幅模平方和 = Σ|a_l|²

    若 RT 失敗或無路徑存在，回傳 0.0（對應 SNR = -∞，MCS = 0）。
    """
    try:
        a, _ = paths.cir(out_type="numpy")
        if a.size == 0:
            return 0.0
        # a[batch, rx, tx, rx_ant, path, tx_ant]
        # [v24e] 8×4×2=64 tx_ant：對所有 paths × tx_ant 求總功率
        return float(np.sum(np.abs(a[0, ue_idx, bs_idx, 0, :, :]) ** 2))
    except Exception:
        return 0.0


# ==============================================================
# Step 1：最佳 BS 覆蓋格點計算 + Path Gain 熱力圖
# ==============================================================
def compute_best_bs_grid(scene, solver, bs_pos, out_png, out_npy):
    """
    [v16] 掃描整個場景，計算每個格點的最佳 BS 及 path gain。

    新增：
      - 儲存每格的最佳 BS path gain（dB）到 best_pg_db_grid.npy
      - 同時產生 path_gain_heatmap.png（與 best_bs_region_pathgain.png 相同範圍）
    """
    bs_xy = np.array(bs_pos, dtype=float)
    # [v24] Grid 掃描：每個 BS 250m 圓形範圍聯集
    #   → 只掃 BS 附近，排除 BS 間空曠死區，地圖幾乎全綠
    # [v24] 全場景掃描（700×700m，GRID_STEP=20m → 36×36=1296 格點）
    xmin = SCENE_XMIN + SCENE_MARGIN
    xmax = SCENE_XMAX - SCENE_MARGIN
    ymin = SCENE_YMIN + SCENE_MARGIN
    ymax = SCENE_YMAX - SCENE_MARGIN
    xs = np.arange(xmin, xmax + GRID_STEP_M, GRID_STEP_M)
    ys = np.arange(ymin, ymax + GRID_STEP_M, GRID_STEP_M)
    H, W = len(ys), len(xs)

    best        = np.full((H,W), -1, dtype=np.int8)
    bs_count    = np.zeros((H,W), dtype=np.int8)
    best_pg_lin = np.zeros((H,W), dtype=np.float32)   # [v16] 儲存最佳 BS path gain（線性）
    total = H*W; done = 0
    covered_xys = [];  multibs_xys = []

    safe_remove(scene, "rx_grid")
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            safe_remove(scene, "rx_grid")
            scene.add(Receiver(name="rx_grid", position=f3(x, y, UE_HEIGHT)))
            try:
                paths = solver(
                    scene=scene,
                    max_depth=MAX_DEPTH_GRID,
                    samples_per_src=SAMPLES_PER_SRC_GRID,
                    los=USE_LOS_GRID,
                    specular_reflection=USE_SPECULAR_GRID,
                    diffuse_reflection=USE_DIFFUSE_GRID,
                    refraction=USE_REFRACTION_GRID,
                    diffraction=USE_DIFFRACTION_GRID,
                    synthetic_array=True,
                    seed=RNG_SEED+2000+iy*100000+ix
                )
                gains     = [compute_path_gain(paths, b) for b in range(len(bs_pos))]
                n_covered = sum(g > 0 for g in gains)
                if n_covered > 0:
                    best_b          = int(np.argmax(gains))
                    best[iy,ix]     = best_b
                    bs_count[iy,ix] = n_covered
                    best_pg_lin[iy,ix] = gains[best_b]   # [v16] 記錄最佳 path gain
                    covered_xys.append([x, y])
                    if n_covered >= 2:
                        multibs_xys.append([x, y])
            except Exception:
                pass
            done += 1
        if (iy+1) % max(1, H//10) == 0:
            print(f"[Best-BS Grid] {done}/{total} ({100*done/total:.1f}%)")

    safe_remove(scene, "rx_grid")

    covered_xys = np.array(covered_xys, dtype=float) if covered_xys else np.zeros((0,2))
    multibs_xys = np.array(multibs_xys, dtype=float) if multibs_xys else np.zeros((0,2))

    # dB 轉換（0 → NaN 避免 -inf）
    with np.errstate(divide='ignore', invalid='ignore'):
        best_pg_db = np.where(best_pg_lin > 0,
                              10*np.log10(best_pg_lin), np.nan)

    np.save(out_npy, best)
    np.save(out_npy.replace(".npy","_pg_db.npy"), best_pg_db)   # [v16] 儲存 dB 值
    cov_pct = 100.0*len(covered_xys)/total
    print(f"✅ Saved grid: {out_npy}  shape={best.shape}")
    print(f"[Grid Coverage] {len(covered_xys)}/{total} = {cov_pct:.1f}%")
    print(f"[Multi-BS cells] {len(multibs_xys)} cells can see ≥2 BS  "
          f"({100*len(multibs_xys)/max(1,len(covered_xys)):.1f}% of covered)")
    if len(covered_xys) > 0:
        valid_pg = best_pg_db[~np.isnan(best_pg_db)]
        print(f"[Path Gain] median={np.median(valid_pg):.1f} dB  "
              f"10th={np.percentile(valid_pg,10):.1f} dB  "
              f"90th={np.percentile(valid_pg,90):.1f} dB")

    # ── 圖1：Best-BS 覆蓋地圖（彩色，哪個 BS 最強）
    cmap = _get_cmap("tab10", len(bs_pos))
    plot_data = np.ma.masked_where(best<0, best)
    fig, ax = plt.subplots(figsize=(10,9))
    ax.set_facecolor("#111122")
    im = ax.imshow(plot_data, origin="lower", extent=[xmin,xmax,ymin,ymax],
                   interpolation="nearest", cmap=cmap, vmin=0, vmax=len(bs_pos)-1)
    if len(multibs_xys)>0:
        ax.scatter(multibs_xys[:,0], multibs_xys[:,1], s=6, c="white",
                   alpha=0.4, label=f"≥2 BS visible ({len(multibs_xys)})", zorder=2)
    colors = ["C0","C1","C2","C3"]
    for i,(bx,by) in enumerate(bs_xy):
        ax.scatter([bx],[by], s=250, marker="^", color=colors[i%4],
                   zorder=5, edgecolors="white", linewidths=1.5)
        ax.text(bx+4,by+4,f"BS{i}", fontsize=11, fontweight="bold",
                color="white", bbox=dict(boxstyle="round,pad=0.2",fc="black",alpha=0.5))
    cbar = fig.colorbar(im, ax=ax, ticks=range(len(bs_pos)))
    cbar.set_ticklabels([f"BS{i}" for i in range(len(bs_pos))])
    ax.set_xlabel("X (m)  [East →]"); ax.set_ylabel("Y (m)  [North →]")
    ax.set_title(
        f"Best-BS Region Map | Munich | {CARRIER_FREQ_HZ/1e9:.1f}GHz\n"
        f"Coverage={cov_pct:.1f}%  Multi-BS={len(multibs_xys)} cells  (black=no signal)\n"
        f"6 BS (OpenCelliD LTE Telekom, 500m): BS0=NE BS2=SE BS3=SW BS5=NW")
    ax.legend(loc="lower left", fontsize=9)
    ax.set_aspect('auto')
    fig.tight_layout(); fig.savefig(out_png, dpi=200); plt.close(fig)
    print(f"✅ Saved best-BS map: {out_png}")

    # ── 圖2：[v16 新增] Path Gain 熱力圖（相同範圍，dB scale）
    out_heatmap = out_png.replace("best_bs_region_pathgain", "path_gain_heatmap")
    fig2, ax2 = plt.subplots(figsize=(10,9))
    ax2.set_facecolor("#050510")
    cmap_pg = plt.cm.plasma
    cmap_pg.set_bad(color="#050510")   # NaN（死角）= 深黑

    vmin_db = -130;  vmax_db = -50
    im2 = ax2.imshow(best_pg_db, origin="lower", extent=[xmin,xmax,ymin,ymax],
                     interpolation="bilinear", cmap=cmap_pg,
                     vmin=vmin_db, vmax=vmax_db)
    for i,(bx,by) in enumerate(bs_xy):
        ax2.scatter([bx],[by], s=250, marker="^", color=colors[i%4],
                    zorder=5, edgecolors="white", linewidths=1.5)
        ax2.text(bx+4,by+4,f"BS{i}", fontsize=11, fontweight="bold",
                 color="white", bbox=dict(boxstyle="round,pad=0.2",fc="black",alpha=0.5))
    cbar2 = fig2.colorbar(im2, ax=ax2, shrink=0.9)
    cbar2.set_label("Best-BS Path Gain (dB)", color="white", fontsize=10)
    cbar2.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar2.ax.yaxis.get_ticklabels(), color="white")
    ax2.set_xlabel("X (m)  [East →]", color="white")
    ax2.set_ylabel("Y (m)  [North →]", color="white")
    ax2.tick_params(colors="white")

    # 標注 SNR 等高線（TX=26dBm, NF=-97dBm → SNR = PG+123dB）
    snr_contour_vals = [0, 10, 20, 30]   # SNR 等高線（dB）
    pg_contour_vals  = [v-123 for v in snr_contour_vals]  # PG = SNR-123
    try:
        cs = ax2.contour(
            np.linspace(xmin,xmax,W), np.linspace(ymin,ymax,H),
            np.nan_to_num(best_pg_db, nan=-200),
            levels=pg_contour_vals,
            colors=["red","yellow","cyan","white"],
            linewidths=1.0, alpha=0.7
        )
        ax2.clabel(cs, fmt={v: f"SNR≥{s}dB" for v,s in zip(pg_contour_vals, snr_contour_vals)},
                   fontsize=8, colors="white")
    except Exception:
        pass

    valid_pg = best_pg_db[~np.isnan(best_pg_db)]
    med_snr  = float(np.median(valid_pg)) + 123 if len(valid_pg)>0 else 0
    ax2.set_title(
        f"Best-BS Path Gain Heatmap | Munich | {CARRIER_FREQ_HZ/1e9:.1f}GHz\n"
        f"Coverage={cov_pct:.1f}%  SNR_median≈{med_snr:.0f}dB  (black=no signal)\n"
        f"Contours: SNR=0/10/20/30 dB  (TX={TX_POWER_DBM}dBm, NF={NOISE_FIGURE_DB}dB)",
        color="white", fontsize=10)
    fig2.patch.set_facecolor("#050510")
    fig2.tight_layout()
    fig2.savefig(out_heatmap, dpi=200, facecolor="#050510")
    plt.close(fig2)
    print(f"✅ Saved path gain heatmap: {out_heatmap}")

    return best, covered_xys, multibs_xys, {
        "xmin": float(xmin), "xmax": float(xmax),
        "ymin": float(ymin), "ymax": float(ymax),
        "H": H, "W": W, "step": GRID_STEP_M,
        "xs": xs.tolist(), "ys": ys.tolist(),
        "best_pg_db": best_pg_db,   # shape (H,W), NaN=無覆蓋
        "best_bs":    best,          # shape (H,W), -1=無覆蓋
    }


# ==============================================================
# Step 2 輔助：UE 位置初始化（v16：室內/室外分類）
# ==============================================================
def build_ue_positions_from_coverage(covered_xys, multibs_xys, rng):
    """
    [v16] 將 UE 分為室外（Outdoor）和室內（Indoor）兩類。

    室外 UE（N_OUTDOOR_UE = 30，60%）：
      - 高度 h = UE_HEIGHT = 1.5m（行人持機）
      - 優先放在多 BS 可見區（70%）+ 一般覆蓋區（30%）
      - 代表廣場、步行街、室外公共空間的行人

    室內 UE（N_INDOOR_UE = 20，40%）：
      - 高度 h = UE_HEIGHT_INDOOR = 3.0m（建築1樓室內）
      - 從覆蓋格點均勻取樣（不特別優先多 BS 區）
      - 代表辦公室、商店、住宅內的 UE

    物理意義：
      Sionna refraction=True + depth=5 會自動計算穿牆路徑，
      室內 UE 自然接收到比室外弱 ~10~18 dB 的訊號（ITU-R P.2109-2）。
      不需要手動扣除穿透損耗，RT 已處理。

    回傳：
      ue_positions : np.ndarray (NUM_UE, 3)  [x, y, z]
      ue_types     : list of str ("outdoor"/"indoor")，長度 NUM_UE
    """
    # [v24] covered_xys=[] 時（Grid OOM），fallback 到 SCENE_BOUNDS 均勻取樣
    if len(covered_xys) == 0:
        print("  ⚠️  covered_xys 空，改用 SCENE_BOUNDS 均勻取樣 UE")
        ue = np.zeros((NUM_UE, 3))
        ue[:N_OUTDOOR_UE, 0] = rng.uniform(SCENE_XMIN+SCENE_MARGIN, SCENE_XMAX-SCENE_MARGIN, N_OUTDOOR_UE)
        ue[:N_OUTDOOR_UE, 1] = rng.uniform(SCENE_YMIN+SCENE_MARGIN, SCENE_YMAX-SCENE_MARGIN, N_OUTDOOR_UE)
        ue[:N_OUTDOOR_UE, 2] = UE_HEIGHT
        ue[N_OUTDOOR_UE:, 0] = rng.uniform(SCENE_XMIN+SCENE_MARGIN, SCENE_XMAX-SCENE_MARGIN, N_INDOOR_UE)
        ue[N_OUTDOOR_UE:, 1] = rng.uniform(SCENE_YMIN+SCENE_MARGIN, SCENE_YMAX-SCENE_MARGIN, N_INDOOR_UE)
        ue[N_OUTDOOR_UE:, 2] = UE_HEIGHT_INDOOR
        ue_types = ["outdoor"]*N_OUTDOOR_UE + ["indoor"]*N_INDOOR_UE
        print(f"  UE (fallback): {N_OUTDOOR_UE} outdoor + {N_INDOOR_UE} indoor")
        return ue, ue_types

    jitter = GRID_STEP_M * 0.4

    def sample_from(pool, n):
        replace = len(pool) < n
        idx = rng.choice(len(pool), size=n, replace=replace)
        pts = pool[idx].copy()
        pts[:, 0] += rng.uniform(-jitter, jitter, size=n)
        pts[:, 1] += rng.uniform(-jitter, jitter, size=n)
        return pts

    # ── 室外 UE：70% 多 BS 區，30% 一般覆蓋區
    n_out_multi  = min(int(N_OUTDOOR_UE * 0.7), len(multibs_xys)) if len(multibs_xys) > 0 else 0
    n_out_single = N_OUTDOOR_UE - n_out_multi

    out_parts = []
    if n_out_multi  > 0: out_parts.append(sample_from(multibs_xys, n_out_multi))
    if n_out_single > 0: out_parts.append(sample_from(covered_xys, n_out_single))
    outdoor_xy = np.vstack(out_parts)

    # ── 室內 UE：均勻分布於覆蓋格點
    indoor_xy = sample_from(covered_xys, N_INDOOR_UE)

    # ── 合併（前 N_OUTDOOR_UE 個為室外，後 N_INDOOR_UE 個為室內）
    ue = np.zeros((NUM_UE, 3))
    ue[:N_OUTDOOR_UE, :2] = outdoor_xy
    ue[:N_OUTDOOR_UE,  2] = UE_HEIGHT          # 1.5m 室外高度

    ue[N_OUTDOOR_UE:, :2] = indoor_xy
    ue[N_OUTDOOR_UE:,  2] = UE_HEIGHT_INDOOR   # 3.0m 室內高度

    ue_types = ["outdoor"] * N_OUTDOOR_UE + ["indoor"] * N_INDOOR_UE

    print(f"  UE placement: {N_OUTDOOR_UE} outdoor (h={UE_HEIGHT}m) + "
          f"{N_INDOOR_UE} indoor (h={UE_HEIGHT_INDOOR}m)")
    print(f"  Outdoor: {n_out_multi} in multi-BS zones + {n_out_single} in single-BS zones")
    return ue, ue_types


# ==============================================================
# 輸出輔助函式
# ==============================================================
def export_llm_context(bs_pos, ue_positions, ue_types,
                        grid_meta, out_dir):
    """
    [v16] 產生供 LLM RRM Agent 直接讀取的結構化場景資料。

    輸出三種格式（互補，不重複）：

    ① scene_summary.json — 場景整體摘要（LLM system prompt 用）
       小巧、精練，約 50~100 行，描述場景結構與統計。
       LLM 用途：理解場景規模、BS 位置、覆蓋率。

    ② coverage_grid.csv — 10m 格點的 path gain 數值矩陣
       每行一個格點：x, y, best_bs, path_gain_db, snr_db, mcs_estimate
       LLM 用途：查詢特定位置的訊號強度，做精確 RRM 決策。

    ③ ue_state_table.csv — 每個 UE 的當前狀態表格
       每行一個 UE：ue_id, type, x, y, best_bs, pg_db_per_bs...
       LLM 用途：RRM agent 的輸入觀察（observation space）。
    """
    os.makedirs(out_dir, exist_ok=True)

    bs_arr   = np.array(bs_pos, dtype=float)
    n_bs     = len(bs_pos)
    n_ue     = len(ue_positions)
    bs_names = [f"BS{i}" for i in range(n_bs)]

    # ─────────────────────────────────────────────
    # 從 grid_meta 取資料
    # ─────────────────────────────────────────────
    xmin, xmax   = grid_meta["xmin"], grid_meta["xmax"]
    ymin, ymax   = grid_meta["ymin"], grid_meta["ymax"]
    step         = grid_meta["step"]
    xs, ys       = np.array(grid_meta["xs"]), np.array(grid_meta["ys"])
    H, W         = grid_meta["H"], grid_meta["W"]
    best_pg_db   = grid_meta["best_pg_db"]   # (H,W), NaN=死角
    best_bs_grid = grid_meta["best_bs"]      # (H,W), -1=死角

    # SNR = PG + TX_POWER - NOISE_FLOOR
    noise_floor = THERMAL_NOISE_DBM_PER_HZ + NOISE_FIGURE_DB + 10*np.log10(BW)
    snr_offset  = TX_POWER_DBM - noise_floor   # = 26 - (-97) = 123 dB

    valid_pg    = best_pg_db[~np.isnan(best_pg_db)]
    covered_n   = int(np.sum(~np.isnan(best_pg_db)))
    total_n     = H * W
    cov_pct     = 100.0 * covered_n / total_n
    multi_bs_n  = int(np.sum(best_bs_grid >= 0))   # 近似值

    # ── 估算每個 UE 最接近格點的 path gain
    def nearest_pg(ux, uy):
        """找最近格點的 path gain dB（用於 UE state table）"""
        ix = int(np.clip(round((ux - xmin) / step), 0, W-1))
        iy = int(np.clip(round((uy - ymin) / step), 0, H-1))
        val = best_pg_db[iy, ix]
        return float(val) if not np.isnan(val) else -140.0

    def nearest_best_bs(ux, uy):
        ix = int(np.clip(round((ux - xmin) / step), 0, W-1))
        iy = int(np.clip(round((uy - ymin) / step), 0, H-1))
        v  = int(best_bs_grid[iy, ix])
        return v if v >= 0 else -1

    # ═══════════════════════════════════════════════════
    # ① scene_summary.json
    # ═══════════════════════════════════════════════════
    isd_vals = [float(np.linalg.norm(bs_arr[i]-bs_arr[j]))
                for i in range(n_bs) for j in range(i+1, n_bs)]

    scene_summary = {
        "description": (
            "Munich Altstadt 5G NR ray-tracing scene. "
            "Origin = Frauenkirche (48.1386N, 11.5736E). "
            "x=East(m), y=North(m). "
            "Path gain computed via Sionna RT (depth=5, diffraction=True, refraction=True). "
            "SNR(dB) = path_gain_db + 123  [TX=26dBm, NF=7dB, BW=10MHz]."
        ),
        "coordinate_system": {
            "origin_landmark": "Frauenkirche",
            "origin_gps": "48.1386N, 11.5736E",
            "x_axis": "East (metres)",
            "y_axis": "North (metres)",
        },
        "rf_parameters": {
            "carrier_freq_ghz": CARRIER_FREQ_HZ / 1e9,
            "tx_power_dbm":     TX_POWER_DBM,
            "noise_floor_dbm":  round(noise_floor, 1),
            "snr_offset_db":    round(snr_offset, 1),
            "bandwidth_mhz":    BW / 1e6,
            "mcs_range":        "0~27 (3GPP TS 38.214 Table 5.2.2.1-3)",
        },
        "rt_settings": {
            "max_depth":    MAX_DEPTH,
            "diffraction":  bool(USE_DIFFRACTION),
            "refraction":   bool(USE_REFRACTION),
            "samples":      SAMPLES_PER_SRC,
        },
        "base_stations": [
            {
                "id":     i,
                "name":   bs_names[i],
                "x_m":    float(bs_arr[i, 0]),
                "y_m":    float(bs_arr[i, 1]),
                "height_m": float(BS_HEIGHT),
            }
            for i in range(n_bs)
        ],
        "isd_stats_m": {
            "min":  round(min(isd_vals), 1),
            "max":  round(max(isd_vals), 1),
            "mean": round(float(np.mean(isd_vals)), 1),
            "type": "Urban Macro (3GPP TR 36.873)",
        },
        "coverage_grid": {
            "grid_step_m":    step,
            "x_range_m":      [xmin, xmax],
            "y_range_m":      [ymin, ymax],
            "grid_shape":     [H, W],
            "total_cells":    total_n,
            "covered_cells":  covered_n,
            "coverage_pct":   round(cov_pct, 1),
            "path_gain_stats_db": {
                "median": round(float(np.median(valid_pg)), 1) if len(valid_pg) else None,
                "p10":    round(float(np.percentile(valid_pg, 10)), 1) if len(valid_pg) else None,
                "p90":    round(float(np.percentile(valid_pg, 90)), 1) if len(valid_pg) else None,
                "min":    round(float(np.min(valid_pg)), 1) if len(valid_pg) else None,
                "max":    round(float(np.max(valid_pg)), 1) if len(valid_pg) else None,
            },
            "snr_stats_db": {
                "median": round(float(np.median(valid_pg))+snr_offset, 1) if len(valid_pg) else None,
                "p10":    round(float(np.percentile(valid_pg,10))+snr_offset, 1) if len(valid_pg) else None,
            },
        },
        "ue_config": {
            "total":         n_ue,
            "outdoor_count": int(sum(1 for t in ue_types if t=="outdoor")),
            "indoor_count":  int(sum(1 for t in ue_types if t=="indoor")),
            "outdoor_height_m":  UE_HEIGHT,
            "indoor_height_m":   UE_HEIGHT_INDOOR,
            "note": (
                "Row 0~{} = outdoor UEs (h={}m). "
                "Row {}~{} = indoor UEs (h={}m). "
                "Indoor UEs receive ~10-18 dB lower SNR due to building penetration loss (ITU-R P.2109-2)."
            ).format(N_OUTDOOR_UE-1, UE_HEIGHT,
                     N_OUTDOOR_UE, n_ue-1, UE_HEIGHT_INDOOR),
        },
        "how_to_use_for_rrm": (
            "1. Read coverage_grid.csv to know which cells are covered and their SNR. "
            "2. Read ue_state_table.csv to get each UE's current position, type, and estimated SNR per BS. "
            "3. Assign each UE to the BS with highest SNR (or balance load). "
            "4. Indoor UEs typically have lower MCS; prioritize higher-MCS BSs for them. "
            "5. UE CSV rows: outdoor=0~{}, indoor={}~{}.".format(
                N_OUTDOOR_UE-1, N_OUTDOOR_UE, n_ue-1)
        ),
    }

    summary_path = os.path.join(out_dir, "scene_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(scene_summary, f, indent=2, ensure_ascii=False)
    print(f"  ✅ scene_summary.json  ({os.path.getsize(summary_path)//1024+1} KB)")

    # ═══════════════════════════════════════════════════
    # ② coverage_grid.csv
    # ═══════════════════════════════════════════════════
    # 格式：x_m, y_m, best_bs, path_gain_db, snr_db, mcs_est
    # 只輸出有覆蓋的格點（黑色死角不輸出）
    grid_rows = []
    grid_rows.append("x_m,y_m,best_bs,path_gain_db,snr_db,mcs_est")
    for iy in range(H):
        for ix in range(W):
            pg  = best_pg_db[iy, ix]
            if np.isnan(pg):
                continue   # 死角不輸出
            bs  = int(best_bs_grid[iy, ix])
            snr = pg + snr_offset
            mcs = snr_to_mcs(snr)
            grid_rows.append(
                f"{xs[ix]:.1f},{ys[iy]:.1f},{bs},{pg:.2f},{snr:.2f},{mcs}"
            )

    grid_path = os.path.join(out_dir, "coverage_grid.csv")
    with open(grid_path, "w") as f:
        f.write("\n".join(grid_rows))
    n_grid_rows = len(grid_rows) - 1  # 扣掉 header
    print(f"  ✅ coverage_grid.csv   ({n_grid_rows} covered cells, "
          f"{os.path.getsize(grid_path)//1024+1} KB)")

    # ═══════════════════════════════════════════════════
    # ③ ue_state_table.csv
    # ═══════════════════════════════════════════════════
    # 格式：ue_id, type, x_m, y_m, height_m, nearest_best_bs,
    #        pg_db_bs0, pg_db_bs1, ..., best_pg_db, best_snr_db, mcs_est
    header_cols = (["ue_id", "type", "x_m", "y_m", "height_m", "nearest_best_bs"] +
                   [f"pg_db_bs{b}" for b in range(n_bs)] +
                   ["best_pg_db", "best_snr_db", "mcs_est"])
    ue_rows = [",".join(header_cols)]

    for i, (pos, utype) in enumerate(zip(ue_positions, ue_types)):
        ux, uy, uz = float(pos[0]), float(pos[1]), float(pos[2])
        best_b = nearest_best_bs(ux, uy)
        pg     = nearest_pg(ux, uy)
        snr    = pg + snr_offset
        mcs    = snr_to_mcs(snr)

        # 各 BS 的 path gain（每個 BS 單獨查最近格點）
        # 簡化：用 best_pg_db 代表最佳 BS，其他 BS 設為 -140（代表無法估計）
        # 完整版本需要存每個 BS 的 path gain（計算量×N_BS 倍）
        pg_per_bs = [pg if b == best_b else -140.0 for b in range(n_bs)]

        row = ([str(i), utype,
                f"{ux:.1f}", f"{uy:.1f}", f"{uz:.1f}", str(best_b)] +
               [f"{v:.1f}" for v in pg_per_bs] +
               [f"{pg:.1f}", f"{snr:.1f}", str(mcs)])
        ue_rows.append(",".join(row))

    ue_path = os.path.join(out_dir, "ue_state_table.csv")
    with open(ue_path, "w") as f:
        f.write("\n".join(ue_rows))
    print(f"  ✅ ue_state_table.csv  ({n_ue} UEs, "
          f"{os.path.getsize(ue_path)//1024+1} KB)")

    # ═══════════════════════════════════════════════════
    # ④ coverage_grid_matrix.txt  ← 2D ASCII 矩陣（可直接貼入 LLM prompt）
    # ═══════════════════════════════════════════════════
    # 格式：每格顯示最佳 BS（0~3）或 .（死角），Y 軸從北到南
    # 行首附座標標籤，方便 LLM 定位
    matrix_lines = []
    matrix_lines.append(
        f"# Munich 5G Coverage Matrix | {CARRIER_FREQ_HZ/1e9:.1f}GHz | "
        f"Grid={step:.0f}m | y:North↑ x:East→"
    )
    matrix_lines.append(
        f"# Cell value: best BS index (0~{n_bs-1}) | '.': no coverage"
    )
    matrix_lines.append(
        f"# BS positions: " + "  ".join(f"BS{i}({bs_arr[i,0]:.0f},{bs_arr[i,1]:.0f})" for i in range(n_bs))
    )
    matrix_lines.append(f"# Grid: x=[{xmin:.0f},{xmax:.0f}]  y=[{ymin:.0f},{ymax:.0f}]")
    matrix_lines.append("")

    # x 軸標籤
    x_labels = "     " + "".join(f"{int(x):>4}" for x in xs)
    matrix_lines.append(x_labels)
    matrix_lines.append("     " + "-" * (4*W))

    # 矩陣本體（y 從大到小，符合「上=北」直覺）
    for iy in range(H-1, -1, -1):
        row_str = f"{int(ys[iy]):>4}|"
        for ix in range(W):
            b = int(best_bs_grid[iy, ix])
            row_str += f"  {b if b>=0 else '.':>1} "
        matrix_lines.append(row_str)

    matrix_path = os.path.join(out_dir, "coverage_grid_matrix.txt")
    with open(matrix_path, "w") as f:
        f.write("\n".join(matrix_lines))
    print(f"  ✅ coverage_grid_matrix.txt  ({H}×{W} ASCII matrix)")

    # ═══════════════════════════════════════════════════
    # ⑤ snr_grid_matrix.txt  ← SNR 數值矩陣（整數 dB）
    # ═══════════════════════════════════════════════════
    snr_lines = []
    snr_lines.append(
        f"# Munich 5G SNR Matrix (dB) | TX={TX_POWER_DBM}dBm NF={NOISE_FIGURE_DB}dB BW=10MHz"
    )
    snr_lines.append(f"# SNR = path_gain_db + {snr_offset:.0f}  |  '---': no coverage")
    snr_lines.append(
        f"# BS positions: " + "  ".join(f"BS{i}({bs_arr[i,0]:.0f},{bs_arr[i,1]:.0f})" for i in range(n_bs))
    )
    snr_lines.append(f"# Grid: x=[{xmin:.0f},{xmax:.0f}]  y=[{ymin:.0f},{ymax:.0f}]  step={step:.0f}m")
    snr_lines.append("")
    x_labels2 = "     " + "".join(f"{int(x):>5}" for x in xs)
    snr_lines.append(x_labels2)
    snr_lines.append("     " + "-" * (5*W))

    for iy in range(H-1, -1, -1):
        row_str = f"{int(ys[iy]):>4}|"
        for ix in range(W):
            pg = best_pg_db[iy, ix]
            if np.isnan(pg):
                row_str += "  ---"
            else:
                snr_val = int(round(pg + snr_offset))
                row_str += f" {snr_val:>4}"
        snr_lines.append(row_str)

    snr_path = os.path.join(out_dir, "snr_grid_matrix.txt")
    with open(snr_path, "w") as f:
        f.write("\n".join(snr_lines))
    print(f"  ✅ snr_grid_matrix.txt  ({H}×{W} SNR matrix, unit=dB)")

    return {
        "scene_summary":  summary_path,
        "coverage_grid":  grid_path,
        "ue_state_table": ue_path,
        "coverage_matrix": matrix_path,
        "snr_matrix":     snr_path,
    }


def export_scenario_layout(bs_pos, ue_positions, out_path, ue_types=None):
    """
    將場景配置（BS/UE 座標、系統參數）存成 JSON。
    [v16] 新增 ue_type 欄位，讓 RL agent 可區分室內/室外 UE。
    """
    if ue_types is None:
        ue_types = ["outdoor"] * len(ue_positions)
    data = {
        "meta": {
            "scene": "munich", "version": "v16",
            "freq_hz": CARRIER_FREQ_HZ,
            "rng_seed": int(RNG_SEED),
            "num_bs": int(len(bs_pos)),
            "num_ue": int(len(ue_positions)),
            "num_outdoor_ue": int(sum(1 for t in ue_types if t == "outdoor")),
            "num_indoor_ue":  int(sum(1 for t in ue_types if t == "indoor")),
            "bs_height": float(BS_HEIGHT),
            "ue_height_outdoor": float(UE_HEIGHT),
            "ue_height_indoor":  float(UE_HEIGHT_INDOOR),
            "time_steps": int(TIME_STEPS),
            "tx_power_dbm": float(TX_POWER_DBM),
            "shadow_fading_std_db": float(SHADOW_FADING_STD_DB),
            "building_material": BUILDING_MATERIAL,
            "max_depth": int(MAX_DEPTH),
            "diffraction": bool(USE_DIFFRACTION),
        },
        "bs": [{"id": i, "x": float(bx), "y": float(by), "z": float(BS_HEIGHT)}
               for i, (bx, by) in enumerate(bs_pos)],
        "ue": [{"id": i, "x": float(p[0]), "y": float(p[1]), "z": float(p[2]),
                "ue_type": ue_types[i]}
               for i, p in enumerate(ue_positions)],
    }
    with open(out_path,"w") as f:
        json.dump(data, f, indent=2)
    print(f"✅ Saved layout: {out_path}")


def export_topology(bs_pos, ue_positions, covered_xys, multibs_xys, out_path, ue_types=None):
    """[v16] 拓撲圖，室外 UE 藍色，室內 UE 橘色"""
    if ue_types is None:
        ue_types = ["outdoor"] * len(ue_positions)
    fig, ax = plt.subplots(figsize=(9, 9))
    if len(covered_xys) > 0:
        ax.scatter(covered_xys[:, 0], covered_xys[:, 1], s=5, c="lightblue",
                   alpha=0.2, label="single-BS coverage", zorder=1)
    if len(multibs_xys) > 0:
        ax.scatter(multibs_xys[:, 0], multibs_xys[:, 1], s=5, c="lightgreen",
                   alpha=0.35, label="≥2 BS coverage", zorder=2)

    ue_xy = ue_positions[:, :2]
    outdoor_mask = np.array([t == "outdoor" for t in ue_types])
    indoor_mask  = ~outdoor_mask
    ax.scatter(ue_xy[outdoor_mask, 0], ue_xy[outdoor_mask, 1], s=28, c="royalblue",
               alpha=0.9, label=f"Outdoor UE ({outdoor_mask.sum()})", zorder=4)
    ax.scatter(ue_xy[indoor_mask, 0],  ue_xy[indoor_mask, 1],  s=28, c="orange",
               alpha=0.9, label=f"Indoor UE ({indoor_mask.sum()})",   zorder=4, marker="s")

    for i, (bx, by) in enumerate(np.array(bs_pos)):
        ax.scatter([bx], [by], s=300, marker="^", color=f"C{i}", zorder=5)
        ax.text(bx + 5, by + 5, f"BS{i}", fontsize=11, fontweight="bold")
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    ax.set_title(f"Munich v24 | Outdoor(blue)={N_OUTDOOR_UE} Indoor(orange)={N_INDOOR_UE}\n"
                 f"TX={TX_POWER_DBM}dBm | depth={MAX_DEPTH} | diffraction={USE_DIFFRACTION}")
    ax.legend(); ax.grid(True, alpha=0.3); ax.set_aspect("equal", adjustable="box")
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"✅ Saved topology: {out_path}")


# ==============================================================
# Step 3：場景渲染（7 個視角）[v12]
# ==============================================================
def render_all_views(scene, solver, ue_positions):
    """
    [v16] ENABLE_RENDER=False 時直接跳過所有渲染（節省時間）。
    需要傳給 LLM 分析時，將 ENABLE_RENDER 改為 True。
    """
    if not ENABLE_RENDER:
        print("[Step 3] 渲染已停用（ENABLE_RENDER=False），跳過。")
        return
    if not _HAS_CAMERA:
        print("[Rendering skipped: Camera not available]")
        return

    # 放置樣本 UE 用於 View 6 射線路徑視覺化
    sample_ue_idx = len(ue_positions) // 2
    rx_name = "rx_render"
    safe_remove(scene, rx_name)
    scene.add(Receiver(name=rx_name,
                       position=ue_positions[sample_ue_idx].tolist(),
                       display_radius=TXRX_DISPLAY_RADIUS))

    # 預先計算射線路徑（供 View 6 使用）
    render_paths = None
    try:
        render_paths = solver(
            scene=scene, max_depth=5, samples_per_src=50000,
            los=True, specular_reflection=True,
            diffuse_reflection=True, refraction=True,
            diffraction=True,                          # [v13] 繞射路徑視覺化
            synthetic_array=True, seed=RNG_SEED+55555)
        if not paths_has_segments(render_paths):
            render_paths = None
    except Exception as e:
        print(f"⚠️  RT path computation failed: {e}")

    def _render(cam_pos, look_at, filename, fov, tag, paths=None):
        """Helper：渲染一個視角，失敗時印出 warning 繼續。"""
        cam = make_camera(cam_pos, look_at)
        if cam is None:
            print(f"  ⚠️  {tag}: Camera creation failed")
            return
        out = os.path.join(OUTPUT_DIR, filename)
        try:
            kwargs = dict(camera=cam, filename=out, resolution=RENDER_RESOLUTION,
                          fov=fov, num_samples=RENDER_SAMPLES,
                          show_devices=True, show_orientations=False)
            if paths is not None and paths_has_segments(paths):
                kwargs["paths"] = paths
            scene.render_to_file(**kwargs)
            print(f"  ✅ {tag}: {out}")
        except Exception as e:
            print(f"  ⚠️  {tag} failed: {e}")

    print("[Step 3] Rendering 7 camera views (ENABLE_RENDER=True)...")

    # View 1：Bird's-eye 正上方俯視 500m
    _render(CAM1_POS, CAM1_LOOKAT, "view1_birdseye.png",        CAM1_FOV,
            "View1 Bird's-eye (500m)")

    # View 2：西南方斜角（主展示視角，Frauenkirche 正面）
    _render(CAM2_POS, CAM2_LOOKAT, "view2_sw_oblique.png",       CAM2_FOV,
            "View2 SW oblique (Frauenkirche front)")

    # View 3：北側俯瞰（Theatinerstrasse / Residenz 方向）
    _render(CAM3_POS, CAM3_LOOKAT, "view3_north.png",            CAM3_FOV,
            "View3 North look-down (Theatinerstr)")

    # View 4：街道平視（Kaufingerstrasse 行人視角，h=5m）
    _render(CAM4_POS, CAM4_LOOKAT, "view4_street_level.png",     CAM4_FOV,
            "View4 Street-level (Kaufingerstr east)")

    # View 5：東南方斜角（Marienplatz 廣場，BS2/3/4 可見）
    _render(CAM5_POS, CAM5_LOOKAT, "view5_se_oblique.png",       CAM5_FOV,
            "View5 SE oblique (Marienplatz)")

    # View 6：西南方斜角 + RT 多路徑疊加
    _render(CAM6_POS, CAM6_LOOKAT, "view6_sw_RT_paths.png",      CAM6_FOV,
            "View6 SW + RT multipath",
            paths=render_paths)

    # View 7：低空廣角鳥瞰（h=200m，6 BS 位置一目瞭然）
    _render(CAM7_POS, CAM7_LOOKAT, "view7_lowalt_wideangle.png", CAM7_FOV,
            "View7 Low-alt wide-angle (4 BS visible)")

    safe_remove(scene, rx_name)


# ==============================================================
# 主程式（Main）
# ==============================================================
def main():
    # ── 計算鏈路預算基本值
    noise_floor_dbm = THERMAL_NOISE_DBM_PER_HZ + NOISE_FIGURE_DB + 10*np.log10(BW)
    # 100m LOS 的近似 SNR（自由空間路徑損耗 @ 3.5GHz）
    snr_100m = TX_POWER_DBM - 83.3 - noise_floor_dbm

    print("="*65)
    print("  Sionna_test.py  v15 — 4BS 現實位置 + depth=5 + diffraction")
    print("="*65)
    print(f"  Carrier     : {CARRIER_FREQ_HZ/1e9:.1f} GHz")
    print(f"  TX power    : {TX_POWER_DBM} dBm")
    print(f"  Noise floor : {noise_floor_dbm:.1f} dBm")
    print(f"  SNR estimate: {snr_100m:.0f}dB @ 100m LOS → MCS {snr_to_mcs(snr_100m)}")
    print(f"  Building mat: realistic (marble/glass/brick per building)")
    print(f"  BS positions: 4 BS (現實 Munich Altstadt 屋頂, ITU-R P.2109-2)")
    print(f"  BS height   : {BS_HEIGHT} m  (Munich Altstadt building limit)")
    print(f"  RT depth    : {MAX_DEPTH} (室內覆蓋) | diffraction=True")
    print(f"  Speed       : {UE_SPEED_MS} m/s (pedestrian)")
    print(f"  RT waypoints: {N_RT_WAYPOINTS}/UE  total={NUM_UE*N_RT_WAYPOINTS} RT calls")
    print(f"  Shadow ±{SHADOW_FADING_STD_DB}dB | small-scale={'Jakes' if ENABLE_SMALL_SCALE else 'off'}")
    print("="*65)

    rng = np.random.default_rng(RNG_SEED)

    # ═══════════════════════════════════════════════════════════
    # Step 0：場景初始化
    # ═══════════════════════════════════════════════════════════
    # 載入 Sionna 內建慕尼黑場景（Blender 建模，包含建築 3D mesh）
    scene = load_scene(sionna.rt.scene.munich)

    # 設定載波頻率（影響 ITU 材質的 εr/σ 頻率更新）
    # 必須在材質設定前執行，ITURadioMaterial 才會用正確頻率計算 εr(f)/σ(f)
    scene.frequency = CARRIER_FREQ_HZ

    # [v24e] 天線陣列：
    #   BS TX: 8×4, pattern=tr38901（3GPP 38.901 方向圖），VH 雙極化
    #          → num_tx_ant = 8×4×2 = 64（synthetic_array=True 時合成為單一波束）
    #   UE RX: 1×1, dipole, V 單極化
    scene.tx_array = PlanarArray(num_rows=8, num_cols=4,
                                 pattern="tr38901", polarization="VH")
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1,
                                 pattern="dipole",  polarization="V")

    # [v24] 使用 XML 預設材質（不做任何修改）
    # → XML 已定義各建築的 ITU 材質（marble/metal/concrete），直接使用
    print("[v24] 材質：使用 XML 預設，不覆蓋")

    # 清除場景中可能殘留的舊設備（防止重複執行時命名衝突）
    for n in list_tx(scene)+list_rx(scene):
        safe_remove(scene, n)

    # [v24] 放置 6 個基站（OpenCelliD 真實 LTE Telekom eNB）
    BS_NAMES = [
        "Galeria(eNB101505)",        # BS0  NE  (348,19)
        "TalHotel(eNB121441)",       # BS1  SW  (96,-182)
        "SouthEast(eNB118705)",      # BS2  SE  (266,-337)
        "Isartor(eNB133764)",        # BS3  SW  (-30,-204)
        "Marienstr(eNB106188)",      # BS4  NW  (14,19)
        "North(eNB118039)",          # BS5  NW  (96,141)
    ]
    for i,(bx,by) in enumerate(BS_POS):
        scene.add(Transmitter(
            name=f"bs{i}",
            position=f3(bx, by, BS_HEIGHT),
            display_radius=BS_DISPLAY_RADIUS
        ))
    print(f"\n[BS 位置] 已放置 {len(BS_POS)} 個基站（現實 Munich Altstadt 屋頂）")
    for i,((bx,by),bname) in enumerate(zip(BS_POS, BS_NAMES)):
        print(f"  BS{i} ({bname:<20}) x={bx:+.0f}m  y={by:+.0f}m  h={BS_HEIGHT}m")
    bs_arr = np.array(BS_POS, dtype=float)
    isd_vals = []
    for i in range(len(BS_POS)):
        for j in range(i+1, len(BS_POS)):
            d = np.linalg.norm(bs_arr[i]-bs_arr[j])
            isd_vals.append(d)
    print(f"  ISD 範圍：min={min(isd_vals):.0f}m  max={max(isd_vals):.0f}m  mean={np.mean(isd_vals):.0f}m")
    print(f"  Urban Macro（3GPP TR 36.873）ISD 200~500m {'✅' if min(isd_vals)>100 else '⚠️'}")

    # 建立 PathSolver（射線追蹤求解器）
    solver = PathSolver()

    # ═══════════════════════════════════════════════════════════
    # Step 1：最佳 BS 覆蓋格點計算
    # ═══════════════════════════════════════════════════════════
    print("\n[Step 1] Best-BS grid...")
    _, covered_xys, multibs_xys, grid_meta = compute_best_bs_grid(
        scene, solver, BS_POS,
        out_png=os.path.join(OUTPUT_DIR, "best_bs_region_pathgain.png"),
        out_npy=os.path.join(OUTPUT_DIR, "best_bs_grid.npy"))
    if len(covered_xys) == 0:
        print("⚠️  No covered cells — UE will be placed uniformly in SCENE_BOUNDS")
        # 不 return，繼續執行：UE 改用 SCENE 邊界均勻取樣

    # ═══════════════════════════════════════════════════════════
    # Step 2：UE 位置初始化（v16：室內/室外分類）
    # ═══════════════════════════════════════════════════════════
    print(f"\n[Step 2] Placing {NUM_UE} UEs ({N_OUTDOOR_UE} outdoor + {N_INDOOR_UE} indoor)...")
    ue_positions, ue_types = build_ue_positions_from_coverage(covered_xys, multibs_xys, rng)
    print(f"  X=[{ue_positions[:,0].min():.0f},{ue_positions[:,0].max():.0f}]  "
          f"Y=[{ue_positions[:,1].min():.0f},{ue_positions[:,1].max():.0f}]")
    export_scenario_layout(BS_POS, ue_positions,
                           os.path.join(OUTPUT_DIR, "scenario_layout.json"),
                           ue_types=ue_types)
    export_topology(BS_POS, ue_positions, covered_xys, multibs_xys,
                    os.path.join(OUTPUT_DIR, "topology_bs_ue.png"),
                    ue_types=ue_types)

    # [v16] LLM Agent 結構化輸出
    print("\n[Step 2b] Exporting LLM-readable structured data...")
    llm_dir = os.path.join(OUTPUT_DIR, "llm_context")
    export_llm_context(BS_POS, ue_positions, ue_types, grid_meta, llm_dir)

    # ═══════════════════════════════════════════════════════════
    # Step 3：場景渲染（ENABLE_RENDER=False 則跳過）
    # ═══════════════════════════════════════════════════════════
    print("\n[Step 3] Rendering...")
    render_all_views(scene, solver, ue_positions)

    # ═══════════════════════════════════════════════════════════
    # Step 4：MCS 時序生成（三層衰落模型）
    # ═══════════════════════════════════════════════════════════
    # 初始化 MCS 矩陣：每個 BS 一個 (NUM_UE × TIME_STEPS) 矩陣
    mcs_series      = [np.zeros((NUM_UE, TIME_STEPS), dtype=np.int16) for _ in BS_POS]
    all_trajectories = np.zeros((NUM_UE, TIME_STEPS, 2))   # 儲存軌跡供視覺化

    # ── Checkpoint 機制：若上次中斷，載入已算完的 UE
    completed_ues = set()
    for ue_idx in range(NUM_UE):
        ckpt      = os.path.join(CHECKPOINT_DIR, f"ue_{ue_idx:03d}.npy")
        ckpt_traj = os.path.join(CHECKPOINT_DIR, f"traj_{ue_idx:03d}.npy")
        if os.path.exists(ckpt) and os.path.exists(ckpt_traj):
            saved = np.load(ckpt)
            if saved.shape == (len(BS_POS), TIME_STEPS):
                for bs_idx in range(len(BS_POS)):
                    mcs_series[bs_idx][ue_idx, :] = saved[bs_idx]
                all_trajectories[ue_idx] = np.load(ckpt_traj)
                completed_ues.add(ue_idx)

    print(f"\n[Checkpoint] "
          f"{'Loaded '+str(len(completed_ues))+' UEs' if completed_ues else 'Starting fresh.'}")

    # ── 計算小尺度衰落相關物理常數
    wavelength_m = 3e8 / CARRIER_FREQ_HZ        # 波長 λ = 0.0857m @ 3.5GHz
    fd_hz        = UE_SPEED_MS / wavelength_m   # Doppler 頻率 = 1.4/0.0857 = 16.3 Hz
    fs_hz        = 1.0 / 0.5e-3                 # 取樣率 = 1/TTI = 2000 Hz
    tc_tti       = 1.0 / (4*fd_hz) / 0.5e-3     # 相干時間（TTI 數）≈ 30 TTI

    print(f"\n[Step 4] Mobile UE MCS generation")
    print(f"  Speed      : {UE_SPEED_MS} m/s  →  {UE_SPEED_MS*2.5:.2f}m over 2.5s simulation")
    print(f"  Doppler fd : {fd_hz:.1f} Hz")
    print(f"  Coherence  : Tc ≈ {tc_tti:.0f} TTI = {tc_tti*0.5:.0f}ms")
    print(f"  RT waypoints: {N_RT_WAYPOINTS} per UE  (total={NUM_UE*N_RT_WAYPOINTS} RT calls)")

    # 使用獨立的亂數生成器讓軌跡/陰影衰落可獨立重現
    ue_rng     = np.random.default_rng(RNG_SEED + 88888)
    shadow_rng = np.random.default_rng(RNG_SEED + 77777)
    zero_ue_count = 0

    # 路點索引：在 5000 個 TTI 中均勻選 20 個位置執行 RT
    wp_indices = np.linspace(0, TIME_STEPS-1, N_RT_WAYPOINTS, dtype=int)

    # ── 主迴圈：每個 UE 的三層衰落計算
    for ue_idx in range(NUM_UE):
        if ue_idx in completed_ues:
            continue   # 已有 checkpoint，跳過

        # ══ Layer 1：大尺度路徑損耗（RT 插值）══
        # 1a. 產生隨機漫步軌跡（5000 步）
        start_xy = ue_positions[ue_idx, :2].copy()
        traj = generate_trajectory(start_xy, covered_xys, ue_rng,
                                   TIME_STEPS, UE_SPEED_MS)
        all_trajectories[ue_idx] = traj

        # [v16] 依 ue_type 決定 UE 高度（室外 1.5m，室內 3.0m）
        this_ue_height = UE_HEIGHT if ue_types[ue_idx] == "outdoor" else UE_HEIGHT_INDOOR

        # 1b. 在 20 個路點執行 Sionna RT，取得路徑增益
        wp_pg = np.zeros((N_RT_WAYPOINTS, len(BS_POS)))
        for wi, ti in enumerate(wp_indices):
            wp_pos  = [float(traj[ti, 0]), float(traj[ti, 1]), float(this_ue_height)]
            rx_name = f"rx_{ue_idx:03d}"
            safe_remove(scene, rx_name)
            scene.add(Receiver(name=rx_name, position=wp_pos))
            try:
                paths = solver(
                    scene=scene,
                    max_depth=MAX_DEPTH,
                    samples_per_src=SAMPLES_PER_SRC,
                    los=USE_LOS,
                    specular_reflection=USE_SPECULAR,
                    diffuse_reflection=USE_DIFFUSE,
                    refraction=USE_REFRACTION,
                    diffraction=USE_DIFFRACTION,        # [v13] 繞射：室內陰影區覆蓋
                    synthetic_array=True,
                    seed=RNG_SEED + ue_idx*N_RT_WAYPOINTS + wi   # 固定種子
                )
                for bs_idx in range(len(BS_POS)):
                    wp_pg[wi, bs_idx] = compute_path_gain(paths, bs_idx, ue_idx=0)
            except Exception as e:
                print(f"    ⚠️  RT failed UE{ue_idx} WP{wi}: {e}")
            safe_remove(scene, rx_name)

        # 1c. 在 dB 域做線性插值（dB scale 插值 = 對數域正確，符合路徑損耗物理）
        pg_db_wp   = 10.0 * np.log10(wp_pg + 1e-30)   # 轉 dB，+1e-30 防 log(0)
        all_t      = np.arange(TIME_STEPS)
        pg_db_full = np.zeros((TIME_STEPS, len(BS_POS)))
        for bs_idx in range(len(BS_POS)):
            pg_db_full[:, bs_idx] = np.interp(all_t, wp_indices, pg_db_wp[:, bs_idx])

        # ══ Layer 2：中尺度陰影衰落（AR(1) 對數常態）══
        # 去相關距離 d_corr = 20m（3GPP TR 36.873 Table 7.2-4）
        # ρ = exp(-Δd/d_corr)，行人 Δd = 0.7mm/TTI → ρ ≈ 0.99993
        d_corr       = 20.0
        dist_per_tti = UE_SPEED_MS * 0.5e-3
        rho_shadow   = np.exp(-dist_per_tti / d_corr)
        sigma_drive  = SHADOW_FADING_STD_DB * np.sqrt(1.0 - rho_shadow**2)

        shadow = np.zeros((TIME_STEPS, len(BS_POS)))
        for bs_idx in range(len(BS_POS)):
            # 初始值從全域陰影分布取樣
            shadow[0, bs_idx] = shadow_rng.normal(0, SHADOW_FADING_STD_DB)
            noise_seq = shadow_rng.normal(0, sigma_drive, size=TIME_STEPS)
            for t in range(1, TIME_STEPS):
                shadow[t, bs_idx] = rho_shadow * shadow[t-1, bs_idx] + noise_seq[t]

        # ══ Layer 3：小尺度 Rayleigh 衰落（Jakes 模型）══
        # 計算每個 BS 的完整 SNR 時序 → 查表 → MCS 時序
        ue_mcs_full = np.zeros((len(BS_POS), TIME_STEPS), dtype=np.int16)
        for bs_idx in range(len(BS_POS)):
            # 大尺度 SNR = TX功率 + 路徑增益(dB) + 陰影衰落(dB) - 雜訊底限
            large_scale_snr = (TX_POWER_DBM
                               + pg_db_full[:, bs_idx]
                               + shadow[:, bs_idx]
                               - noise_floor_dbm)

            if ENABLE_SMALL_SCALE:
                # 產生 Jakes Rayleigh 衰落包絡（線性功率）
                rayleigh    = jakes_fading(TIME_STEPS, fd_hz, fs_hz, ue_rng)
                rayleigh_db = 10.0 * np.log10(rayleigh + 1e-30)   # 轉 dB
                snr_series  = large_scale_snr + rayleigh_db
            else:
                snr_series  = large_scale_snr

            # SNR → MCS（3GPP TS 38.214 查表，限制在 [0, 27]）
            ue_mcs_full[bs_idx] = np.array(
                [np.clip(snr_to_mcs(s), 0, 27) for s in snr_series],
                dtype=np.int16)

        # ── 存 Checkpoint（每個 UE 算完即存，支援中斷續跑）
        np.save(os.path.join(CHECKPOINT_DIR, f"ue_{ue_idx:03d}.npy"),   ue_mcs_full)
        np.save(os.path.join(CHECKPOINT_DIR, f"traj_{ue_idx:03d}.npy"), traj)

        # 寫入主矩陣
        for bs_idx in range(len(BS_POS)):
            mcs_series[bs_idx][ue_idx, :] = ue_mcs_full[bs_idx]

        # 統計
        all_zero = all(ue_mcs_full[b].mean() == 0 for b in range(len(BS_POS)))
        if all_zero:
            zero_ue_count += 1
        best   = int(np.argmax([ue_mcs_full[b].mean() for b in range(len(BS_POS))]))
        bs_cov = sum(ue_mcs_full[b].mean() > 0 for b in range(len(BS_POS)))
        flag   = " ⚠️ ALL-ZERO" if all_zero else f" (BS_cov={bs_cov})"
        print(f"  UE {ue_idx+1:2d}/{NUM_UE} ({100*(ue_idx+1)/NUM_UE:.1f}%)  "
              f"MCS_mean [{' '.join(f'{ue_mcs_full[b].mean():.1f}' for b in range(len(BS_POS)))}]"
              f"  best=BS{best}{flag}")

    bs_series = mcs_series

    # ── UE 統計摘要圖（取代無意義的 3.5m 軌跡圖）
    # 軌跡長度 = 1.4m/s × 0.5ms × 5000步 = 3.5m，在 300m 地圖上完全不可見
    # → 改畫「每個 UE 的平均 MCS（最佳 BS）」，對 LLM agent 更有意義
    fig_t, axes_t = plt.subplots(1, 2, figsize=(14, 7))

    # 左圖：每個 UE 的平均 MCS（按 outdoor/indoor 分色）
    ax_left = axes_t[0]
    best_mcs_per_ue = np.array([
        max(bs_series[b][ue].mean() for b in range(len(BS_POS)))
        for ue in range(NUM_UE)
    ])
    colors_ue = ["royalblue" if ue_types[i]=="outdoor" else "orange"
                 for i in range(NUM_UE)]
    ax_left.bar(range(NUM_UE), best_mcs_per_ue, color=colors_ue, alpha=0.85)
    ax_left.axhline(best_mcs_per_ue[:N_OUTDOOR_UE].mean(), color="royalblue",
                    linewidth=2, linestyle="--",
                    label=f"Outdoor mean={best_mcs_per_ue[:N_OUTDOOR_UE].mean():.1f}")
    ax_left.axhline(best_mcs_per_ue[N_OUTDOOR_UE:].mean(), color="orange",
                    linewidth=2, linestyle="--",
                    label=f"Indoor  mean={best_mcs_per_ue[N_OUTDOOR_UE:].mean():.1f}")
    ax_left.axvline(N_OUTDOOR_UE-0.5, color="gray", linewidth=1.5, linestyle=":")
    ax_left.text(N_OUTDOOR_UE/2, ax_left.get_ylim()[1]*0.95 if best_mcs_per_ue.max()>0 else 1,
                 "Outdoor", ha="center", color="royalblue", fontsize=10)
    ax_left.text(N_OUTDOOR_UE + N_INDOOR_UE/2, ax_left.get_ylim()[1]*0.95 if best_mcs_per_ue.max()>0 else 1,
                 "Indoor", ha="center", color="orange", fontsize=10)
    ax_left.set_xlabel("UE Index"); ax_left.set_ylabel("Mean MCS (best BS)")
    ax_left.set_title(f"Per-UE Mean MCS | outdoor={N_OUTDOOR_UE} indoor={N_INDOOR_UE}\n"
                      f"(Indoor UEs typically have lower MCS)", fontsize=10)
    ax_left.legend(fontsize=9); ax_left.grid(alpha=0.3); ax_left.set_ylim(0, 28)

    # 右圖：UE 初始位置 + BS 位置（與 best_bs_region_pathgain 同範圍）
    ax_right = axes_t[1]
    out_mask_t = np.array([t=="outdoor" for t in ue_types])
    in_mask_t  = ~out_mask_t
    ax_right.scatter(ue_positions[out_mask_t,0], ue_positions[out_mask_t,1],
                     s=40, c="royalblue", alpha=0.8, label=f"Outdoor ({N_OUTDOOR_UE})", zorder=3)
    ax_right.scatter(ue_positions[in_mask_t,0],  ue_positions[in_mask_t,1],
                     s=40, c="orange",    alpha=0.8, label=f"Indoor ({N_INDOOR_UE})",
                     marker="s", zorder=3)
    for i,(bx,by) in enumerate(np.array(BS_POS)):
        ax_right.scatter([bx],[by], s=300, marker="^", color=f"C{i}", zorder=5,
                         edgecolors="black", linewidths=1)
        ax_right.text(bx+4, by+4, f"BS{i}", fontsize=10, fontweight="bold")
    ax_right.set_xlabel("X (m)  [East →]"); ax_right.set_ylabel("Y (m)  [North →]")
    ax_right.set_title(f"UE Initial Positions | Blue=Outdoor Orange=Indoor", fontsize=10)
    ax_right.legend(fontsize=9); ax_right.grid(alpha=0.3)
    ax_right.set_aspect("equal", adjustable="box")

    fig_t.suptitle(f"v24 UE Distribution & MCS Summary | depth={MAX_DEPTH} | diffraction={USE_DIFFRACTION}",
                   fontsize=12)
    fig_t.tight_layout()
    fig_t.savefig(os.path.join(OUTPUT_DIR, "ue_summary.png"), dpi=150)
    plt.close(fig_t)
    print(f"\n  ✅ UE summary: {os.path.join(OUTPUT_DIR, 'ue_summary.png')}")

    # ── 存 CSV（最終輸出）
    print(f"\n[Saving] CSV files...")
    noise_floor_dbm = THERMAL_NOISE_DBM_PER_HZ + NOISE_FIGURE_DB + 10*np.log10(BW)
    for bs_idx in range(len(BS_POS)):
        out = os.path.join(OUTPUT_DIR, f"MCS_Sionna_BS{bs_idx+1}_UE50.csv")
        np.savetxt(out, bs_series[bs_idx], fmt="%d", delimiter=",")
        d    = bs_series[bs_idx]
        cov  = 100.0 * np.mean(d > 0)
        unique = len(np.unique(d[d > 0]))
        acf1_list = []
        for ue in range(min(20, NUM_UE)):
            ts = d[ue].astype(float); ts -= ts.mean()
            if ts.std() > 0.1:
                acf = np.correlate(ts, ts, mode="full")
                acf = acf[len(acf)//2:]
                acf1_list.append(acf[1] / acf[0])
        acf1 = np.mean(acf1_list) if acf1_list else 0.0
        print(f"  BS{bs_idx+1}: mean={d.mean():.2f}  cov={cov:.1f}%  "
              f"distinct_MCS={unique}  lag-1_ACF={acf1:.3f}")

    # ── MCS 分布直方圖（室內/室外分開）
    fig, axes = plt.subplots(2, len(BS_POS), figsize=(len(BS_POS)*3+3, 7), sharey="row")
    out_mask = np.array([t == "outdoor" for t in ue_types])
    in_mask  = ~out_mask
    for bs_idx in range(len(BS_POS)):
        d = bs_series[bs_idx]
        for row, (mask, label, color) in enumerate([
            (out_mask, "Outdoor", "royalblue"),
            (in_mask,  "Indoor",  "orange"),
        ]):
            ax = axes[row][bs_idx]
            d_sub = d[mask].flatten()
            d_pos = d_sub[d_sub > 0]
            ax.hist(d_pos, bins=27, range=(1,27), color=color, alpha=0.8,
                    edgecolor="k", linewidth=0.3)
            ax.set_title(f"BS{bs_idx+1} {label}\nmean={d_sub.mean():.1f}  "
                         f"cov={100*np.mean(d_sub>0):.0f}%")
            ax.set_xlabel("MCS"); ax.set_xlim(0, 28)
            if bs_idx == 0: ax.set_ylabel("Count")
    fig.suptitle(f"MCS Distribution v24 | TX={TX_POWER_DBM}dBm | depth={MAX_DEPTH}\n"
                 f"Outdoor(blue) h={UE_HEIGHT}m  Indoor(orange) h={UE_HEIGHT_INDOOR}m  "
                 f"shadow +/-{SHADOW_FADING_STD_DB}dB", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "mcs_distribution.png"), dpi=150)
    plt.close(fig)

    # ── 最終摘要
    n_out_zero = sum(1 for i in range(NUM_UE)
                     if ue_types[i]=="outdoor" and
                     all(bs_series[b][i].mean()==0 for b in range(len(BS_POS))))
    n_in_zero  = sum(1 for i in range(NUM_UE)
                     if ue_types[i]=="indoor" and
                     all(bs_series[b][i].mean()==0 for b in range(len(BS_POS))))
    print(f"\n[Summary]")
    print(f"  All-zero UEs: {zero_ue_count}/{NUM_UE}  "
          f"(outdoor={n_out_zero}/{N_OUTDOOR_UE}  indoor={n_in_zero}/{N_INDOOR_UE})")
    print(f"  {'⚠️  Too many zero UEs' if zero_ue_count>10 else '✅  OK'}")
    print("\n" + "="*65)
    print("✅ All done!")
    print("="*65)
    print(f"\nOutput: {OUTPUT_DIR}/")
    print(f"  best_bs_region_pathgain.png  ← Step 1 覆蓋地圖（哪個 BS 最強）")
    print(f"  path_gain_heatmap.png        ← Step 1 Path Gain 熱力圖（dB）")
    print(f"  scenario_layout.json         ← Step 2 BS/UE座標 + ue_type")
    print(f"  topology_bs_ue.png           ← Step 2 拓撲圖（藍=室外 橘=室內）")
    print(f"  llm_context/                 ← Step 2b LLM Agent 結構化資料")
    print(f"    scene_summary.json         ← 場景摘要（system prompt 用）")
    print(f"    coverage_grid.csv          ← 覆蓋格點 path_gain/SNR/MCS 表")
    print(f"    ue_state_table.csv         ← UE 觀測狀態（observation space）")
    print(f"    coverage_grid_matrix.txt   ← ASCII Best-BS 矩陣（可貼入 prompt）")
    print(f"    snr_grid_matrix.txt        ← ASCII SNR 數值矩陣（可貼入 prompt）")
    print(f"  ue_summary.png               ← Step 4 每UE的MCS+位置摘要")
    print(f"  mcs_distribution.png         ← Step 4 MCS 分布（室內/室外分開）")
    print(f"  MCS_Sionna_BS1~4_UE50.csv    ← Step 4 訓練用（row 0~{N_OUTDOOR_UE-1}=outdoor, {N_OUTDOOR_UE}~{NUM_UE-1}=indoor）")


if __name__ == "__main__":
    main()