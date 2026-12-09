#!/usr/bin/env python3

""" Author: Rajib Dash """

""" Here it contains all exact network simulation and reinforcement learning parameters """

import numpy as np

# ==========================================
# Network Parameters (Table II)            #
# ==========================================
N_RBS = 20                     # Number of Physical Resource Blocks
TX_LENGTH_SLOTS = 1000         # Transmission length in slots
CARRIER_FREQ_GHZ = 28.0        # Carrier frequency (28 GHz mmWave)
SCS_KHZ = 15                   # Subcarrier spacing (kHz)
SLOT_DURATION_MS = 1.0         # For 15 kHz SCS, 1 slot = 1 ms
SRS_PERIODICITY_MS = 2         # SRS Periodicity (ms) -> every 2 slots
MIN_DIST_M = 25.0              # Minimum UE to BS distance (m)
MAX_DIST_M = 300.0             # Maximum UE to BS distance (m)

# Power Amplifier & Transmit Power (Table II & Section II)
PA_ASAT_DBM = 24.0             # PA saturation output amplitude (dBm)
PA_SMOOTHNESS_P = 2.0          # Rapp model smoothness parameter p
P_MAX_DBM = 23.0               # Max UE transmit power (dBm)
P0_DBM = -80.0                 # Closed-loop power control target power
ALPHA_PC = 0.8                 # Fractional pathloss compensation factor
BS_NOISE_FIGURE_DB = 7.0       # Base station noise figure (dB)
N_RX_ANTENNAS = 4              # Number of BS receiver antennas

# Waveform Specifics (Section I & II)
# DFT-S-OFDM allows 1.5 to 2.5 dB higher max transmit power than CP-OFDM
MPR_CP_OFDM_DB = 2.0           # Maximum Power Reduction for CP-OFDM
MPR_DFT_S_OFDM_DB = 0.0        # Maximum Power Reduction for DFT-S-OFDM
GUARD_TIME_MS = 18.0           # RRC reconfiguration interruption (~16.75 - 19 ms)

# ==========================================
# RL Parameters (Table I & Section IV)     #
# ==========================================
EPSILON_START = 1.0
EPSILON_MIN = 0.01
LEARNING_RATE = 0.05
TRAIN_STEPS_PER_EPISODE = 75
NUM_TRAIN_EPISODES = 43
EVAL_STEPS_PER_EPISODE = 20
NUM_EVAL_EPISODES = 16
UES_PER_EPISODE = 50
N_HIDDEN = 60                  # Single hidden layer nodes
DISCOUNT_FACTOR = 0.01         # Gamma
BATCH_SIZE = 350
BUFFER_SIZE = 750

# DPWS Initial & Fixed Parameters (Section III & Table I)
DEFAULT_ZETA_DB = 0.0          # Initial SNR threshold (dB)
DEFAULT_XI_DB = 5.0            # Initial SNR hysteresis (dB)
DPWS_COUNTER_C = 3             # Switching occasions required
DPWS_TIMER_T = 5               # Time window in SRS receptions
DELTA_ZETA = 1.0               # Step size for threshold (dB)
DELTA_XI = 0.5                 # Step size for hysteresis (dB)

# Histogram Bins (Section IV-A1)
SINR_BINS = [-np.inf, -5, -2, 1, 4, 7, 10, 13, 16, 19, 22, 25, np.inf]
TA_BINS = [5, 15, 25, 35, 45, 55, 65, 75, 85, 95, 105, 115, np.inf]

# Reward Function Weights (Table III & Eq. 5-7)
# Percentiles: p10, p15, p20, p25, p30, p35, p40, p45, and Avg (represented as -1)
REWARD_PERCENTILES = [10, 15, 20, 25, 30, 35, 40, 45, -1]
REWARD_WEIGHTS = np.array([0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18])
REWARD_SCALE_THETA = 50.0
REWARD_CLIP = 2.0
