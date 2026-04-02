"""
test_sionna_model.py
測試已訓練的 DDPG 模型在 Sionna 場景上的表現

使用方法：
    python test_sionna_model.py
"""

import torch
import numpy as np
import os
import sys

# 加入專案路徑
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from env2 import RRMEnv
from Attention_DDPG_ori_local import DDPG
import Configurations as cfg

# ============================================================
# 配置參數（與訓練時一致）
# ============================================================

# 模型參數
LOAD_DDPG_PARAM = {
    'memory_size': '10000',
    'batch_size': '5000',
    'episode': '160',
    'max_time': '5000',
    'max_ues': '200'
}

# 環境參數
MAX_TIME = 5000
SLOT_FREQUENCY = int(MAX_TIME / cfg.SLOTS)  # 5000 / 20 = 250
ON_GROUP = True

# Sionna 測試場景
SIONNA_SCENARIOS = [
    'Scenario_Generator/Scenario_final/Sionna_Scenario_5000_1.txt',
    'Scenario_Generator/Scenario_final/Sionna_Scenario_5000_2.txt',
    'Scenario_Generator/Scenario_final/Sionna_Scenario_5000_3.txt',
    'Scenario_Generator/Scenario_final/Sionna_Scenario_5000_4.txt',
]

# ============================================================
# 主要測試函數
# ============================================================

def test_sionna_scenarios():
    """
    在 Sionna 場景上測試已訓練的模型
    """
    
    print("="*60)
    print("Sionna 場景測試")
    print("="*60)
    
    # 構建模型路徑
    mode_str = 'Train_{Memory}_{Batch}_{Ep}_{m_t}_{ues}'.format(
        Memory=LOAD_DDPG_PARAM['memory_size'],
        Batch=LOAD_DDPG_PARAM['batch_size'],
        Ep=LOAD_DDPG_PARAM['episode'],
        m_t=LOAD_DDPG_PARAM['max_time'],
        ues=LOAD_DDPG_PARAM['max_ues']
    )
    
    # 構建 action mapping filepath
    amfp = '{BASE_PATH}report_info_Memory{Memory}_Batch{Batch}_Ep{Ep}_{ues}UE_{m_t}slot_{s_t}_action_mapping.txt'.format(
        BASE_PATH=cfg.DEFAULT_OUTPUT_FILE_PATH,
        Memory=LOAD_DDPG_PARAM['memory_size'],
        Batch=LOAD_DDPG_PARAM['batch_size'],
        Ep=LOAD_DDPG_PARAM['episode'],
        m_t=LOAD_DDPG_PARAM['max_time'],
        ues=LOAD_DDPG_PARAM['max_ues'],
        s_t='Train'
    )
    
    print(f"\n載入模型: {mode_str}")
    print(f"Action mapping: {amfp}")
    
    # 初始化環境（測試模式）
    env = RRMEnv(
        onTrain=False,
        Frequency=SLOT_FREQUENCY,
        default_test_action=None,  # 使用 DDPG，不用 baseline
        amfp=amfp,
        tolerate=0,
        on_group=ON_GROUP
    )
    
    s_dim = env.state_dim
    s2_dim = env.MCS_dim
    a_dim = env.action_dim
    
    print(f"環境初始化完成")
    print(f"  State dim: {s_dim}")
    print(f"  MCS dim: {s2_dim}")
    print(f"  Action dim: {a_dim}")
    
    # 初始化 DDPG（測試模式）
    rl = DDPG(a_dim, s_dim, s2_dim, onTrain=False)
    
    # 載入訓練好的模型
    print(f"\n正在載入模型...")
    rl.restore(mode_=mode_str)
    print(f"✅ 模型載入成功！")
    
    # 測試每個 Sionna 場景
    results = []
    
    for scenario_idx, scenario_path in enumerate(SIONNA_SCENARIOS, 1):
        print(f"\n{'='*60}")
        print(f"測試場景 {scenario_idx}/{len(SIONNA_SCENARIOS)}: {scenario_path}")
        print('='*60)
        
        # 檢查場景檔案是否存在
        if not os.path.exists(scenario_path):
            print(f"❌ 場景檔案不存在，跳過")
            continue
        
        # 載入場景
        env.load_external_data(filepath=scenario_path)
        
        # 重置環境
        state, state_mcs = env.reset()
        
        # 運行測試
        episode_reward = 0
        slot_count = 0
        
        print(f"開始測試...")
        for t_slot in range(MAX_TIME):
            # DDPG 選擇動作
            with torch.no_grad():
                action = rl.choose_action(state, state_mcs)
            
            # 環境執行
            next_state, next_state_mcs, reward, done, choose_action, act_value = env.step(
                t_slot, action, 'Test'
            )
            
            # 累積獎勵
            episode_reward += reward
            slot_count += 1
            
            # 更新狀態
            state = next_state
            state_mcs = next_state_mcs
            
            # 進度顯示（每 500 slots）
            if (t_slot + 1) % 500 == 0:
                print(f"  Slot {t_slot+1}/{MAX_TIME} - Reward: {episode_reward:.2f}")
            
            if done:
                break
        
        # 計算性能指標
        total_ues = env.entry_sys_ue
        satisfied_ues = env.satisfy_ue_times
        satisfaction_rate = (satisfied_ues / total_ues * 100) if total_ues > 0 else 0
        
        avg_reward = episode_reward / slot_count if slot_count > 0 else 0
        
        # 保存結果
        result = {
            'scenario': scenario_path,
            'total_reward': episode_reward,
            'avg_reward': avg_reward,
            'total_ues': total_ues,
            'satisfied_ues': satisfied_ues,
            'satisfaction_rate': satisfaction_rate,
            'total_packets': env.total_pkt,
            'successful_packets': env.successful_pkt,
            'failed_packets': env.failure_pkt
        }
        results.append(result)
        
        # 顯示結果
        print(f"\n結果:")
        print(f"  Total Reward: {episode_reward:.2f}")
        print(f"  Avg Reward/Slot: {avg_reward:.4f}")
        print(f"  Total UEs: {total_ues}")
        print(f"  Satisfied UEs: {satisfied_ues}")
        print(f"  Satisfaction Rate: {satisfaction_rate:.2f}%")
        print(f"  Total Packets: {env.total_pkt}")
        print(f"  Successful Packets: {env.successful_pkt}")
        print(f"  Failed Packets: {env.failure_pkt}")
    
    # 顯示總結
    print(f"\n{'='*60}")
    print("測試總結")
    print('='*60)
    
    if len(results) > 0:
        avg_satisfaction = np.mean([r['satisfaction_rate'] for r in results])
        avg_total_reward = np.mean([r['total_reward'] for r in results])
        
        print(f"\n跨場景平均性能:")
        print(f"  平均滿意度: {avg_satisfaction:.2f}%")
        print(f"  平均總獎勵: {avg_total_reward:.2f}")
        
        print(f"\n各場景詳細結果:")
        for i, result in enumerate(results, 1):
            print(f"  場景 {i}: 滿意度={result['satisfaction_rate']:.2f}%, "
                  f"獎勵={result['total_reward']:.2f}")
    else:
        print("❌ 沒有成功測試任何場景")
    
    print(f"\n{'='*60}")
    print("測試完成！")
    print('='*60)


# ============================================================
# 主程式入口
# ============================================================

if __name__ == "__main__":
    try:
        test_sionna_scenarios()
    except Exception as e:
        print(f"\n❌ 錯誤發生:")
        print(f"   {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()