# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This project implements a **5G NR Radio Resource Management (RRM) simulation and RL training pipeline** with two major stages:
1. **Sionna Ray-Tracing Simulator** — generates realistic MCS/channel datasets from a 3D Munich city mesh
2. **DDPG RL Training** — trains a deep RL agent (DDPG/Meta-DDPG) to perform RRM scheduling

## Environment Setup

```bash
# Activate the virtual environment
source DDPG/venv/bin/activate

# Install dependencies
pip install -r DDPG/requirements.txt

# Sionna is not in requirements.txt — install separately
pip install sionna
```

Key dependency versions: TensorFlow 1.11.0, Keras 2.2.4, NumPy 1.20.1, gym 0.8.0, PyTorch (for Actor-Critic networks).

## Running the Pipeline

### Stage 1: Ray-Tracing Simulation (Sionna)
```bash
python Sionna_test.py
# Outputs to SIONNA_RRM_RESULTS_v25/: MCS_Sionna_BS1~6_UE50.csv, scenario_layout.json, llm_context/
```

### Stage 2: Convert to RL Scenario Format
```bash
python DDPG/Scenario_Generator/ScenarioGenerator.py
# Reads from SIONNA_RRM_RESULTS_v25/, outputs to Scenario_final/
```

### Stage 3: Train DDPG Agent
```bash
cd DDPG && python main2.py
# Requires Sionna_Scenario_5000_*.txt files in Scenario_final/
```

### Validation Scripts
```bash
python validate_ue_signal.py --dir SIONNA_RRM_RESULTS_v25
python verify_throughput.py --dir SIONNA_RRM_RESULTS_v25 --plot
python DDPG/test_sionna_model.py
python DDPG/5G_Channel_Model/channel_model_test.py
```

## Architecture

### Data Flow
```
OpenCelliD CSV (262.csv)
  → Extract bs from opencellid.py → bs_positions.json
  → Sionna_test.py (ray tracing, 9 BS × 50 UE, Munich 3D mesh)
  → SIONNA_RRM_RESULTS_v25/MCS_Sionna_BS1~6_UE50.csv (50 UE × 5000 TTI)
  → ScenarioGenerator.py
  → Scenario_final/Sionna_Scenario_5000_*.txt
  → DDPG/main2.py (RL training loop)
```

### Key Modules

| File | Role |
|------|------|
| `Sionna_test.py` | Main simulator: 5-step pipeline (coverage map → UE init → scene render → MCS time-series → LLM features) |
| `DDPG/main2.py` | RL training entry point; iterates over 40 scenarios |
| `DDPG/env2.py` | Gym-like `RRMEnv`; defines state/action/reward for RRM |
| `DDPG/META_ori_local.py` | Meta-DDPG agent with PyTorch Actor/Critic networks |
| `DDPG/Attention_DDPG_ori_local.py` | DDPG variant with attention mechanism |
| `DDPG/Configurations.py` | 5QI/MCS tables, PRB=24, SLOTS=20, SCS=30kHz (numerology=1) |
| `DDPG/Actions.py` / `ActionUnit.py` | 6 scheduling algorithms (PF, FIFO, delay-priority, etc.) |
| `DDPG/env2.py` (RRMEnv) | State: UE traffic counters + MCS distribution; Action: candidate/allocation/mechanism |
| `DDPG/Traffic.py` | 6 traffic classes: Voice, Video, Gaming, AR/VR, Normal, FTP |
| `DDPG/Scenario_Generator/ScenarioGenerator.py` | CSV → RL scenario format converter |

### 3-Layer Fading Model (in Sionna_test.py)
1. **Large-scale:** Ray-tracing path gain with dB-domain interpolation
2. **Medium-scale:** AR(1) log-normal shadow fading (σ=4dB, d_corr=20m)
3. **Small-scale:** Jakes Rayleigh fading (20 sinusoids, Doppler fd=9.72Hz)

### RL Environment (env2.py)
- **State:** UE traffic counters (6 dims per 5QI class) + MCS distribution per BS
- **Action:** 3 continuous outputs from actor → discretized to (candidate algorithm, resource allocation, beamforming mode)
- **Reward:** Data allocation efficiency × GBR satisfaction − latency violation penalties

### Actor-Critic (META_ori_local.py)
- **Actor:** 2 hidden layers (64 units), ReLU + Dropout, tanh output
- **Critic:** Separate state/action pathways merged via ReLU, scalar Q-value output
- Both implemented in PyTorch

## Standards Compliance References
- MCS table: 3GPP TS 38.214
- Path loss model: 3GPP TR 38.901 UMa
- Signal validation: 3GPP TS 38.133
- Indoor penetration: ITU-R P.2109-2

## LLM Context Generation
`Sionna_test.py` generates `llm_context/tti_snapshot.jsonl` with structured JSON snapshots of each TTI state, enabling LLM-based RRM agents to consume coverage grids, SNR matrices, and topology data. `ScenarioGenerator.py` produces `rrm_context_s*.json` files for each scenario.
