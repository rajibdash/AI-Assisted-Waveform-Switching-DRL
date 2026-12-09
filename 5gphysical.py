#!/usr/bin/env python3

"""
Author: Rajib Dash
Description: new model class
"""

import numpy as np
import config as cfg

def dbm_to_watts(dbm):
    return 10.0 ** ((dbm - 30.0) / 10.0)

def watts_to_dbm(watts):
    return 10.0 * np.log10(np.maximum(watts, 1e-15)) + 30.0

def compute_uma_pathloss_db(distance_m, freq_ghz=cfg.CARRIER_FREQ_GHZ):
    """3GPP TR 38.901 Urban Macro (UMa) NLOS Pathloss approximation."""
    pl = 32.4 + 20.0 * np.log10(freq_ghz) + 30.0 * np.log10(distance_m)
    shadow_fading = np.random.normal(0, 4.0, size=np.shape(distance_m))
    return pl + shadow_fading

def rapp_pa_model(p_in_dbm, waveform):
    """
    Equation (1): Rapp non-linear Power Amplifier model.
    CP-OFDM suffers higher PAPR (~8.5 dB) causing earlier saturation/distortion
    compared to DFT-S-OFDM (~5.5 dB PAPR).
    """
    papr_db = 8.5 if waveform == "CP-OFDM" else 5.5
    p_peak_dbm = p_in_dbm + papr_db
    
    v_in = np.sqrt(dbm_to_watts(p_peak_dbm))
    a_sat = np.sqrt(dbm_to_watts(cfg.PA_ASAT_DBM))
    p = cfg.PA_SMOOTHNESS_P
    
    # Eq (1) with unit small-signal gain v=1
    v_out = v_in / ((1.0 + (v_in / a_sat) ** (2 * p)) ** (1.0 / (2 * p)))
    p_out_peak_dbm = watts_to_dbm(v_out ** 2)
    
    # Effective output power accounting for non-linear compression
    compression_loss = np.maximum(0.0, p_peak_dbm - p_out_peak_dbm)
    return p_in_dbm - compression_loss

def compute_thermal_noise_dbw():
    """Section II: N0 = -204 + 10*log10(12 * delta_f * N_RB) + N_fig"""
    bandwidth_hz = 12 * (cfg.SCS_KHZ * 1e3) * cfg.N_RBS
    return -204.0 + 10.0 * np.log10(bandwidth_hz) + cfg.BS_NOISE_FIGURE_DB

def compute_instantaneous_sinr(distances_m, waveforms, fading_power):
    """Equation (2): Computes UL SINR for each UE."""
    pl_db = compute_uma_pathloss_db(distances_m)
    n0_dbw = compute_thermal_noise_dbw()
    
    sinrs = np.zeros(len(distances_m))
    for i, wf in enumerate(waveforms):
        # Closed-loop power control: P_tx = P0 + alpha * PL
        p_decided = cfg.P0_DBM + cfg.ALPHA_PC * pl_db[i]
        mpr = cfg.MPR_CP_OFDM_DB if wf == "CP-OFDM" else cfg.MPR_DFT_S_OFDM_DB
        p_max_prime = cfg.P_MAX_DBM - mpr
        
        p_target = min(p_decided, p_max_prime)
        p_output_dbm = rapp_pa_model(p_target, wf)
        p_output_dbw = p_output_dbm - 30.0
        
        # CP-OFDM benefits from 2-port precoding array gain (~2.5 dB)
        precoding_gain_db = 2.5 if wf == "CP-OFDM" else 0.0
        rx_gain_db = 10.0 * np.log10(fading_power[i]) + precoding_gain_db
        
        sinrs[i] = p_output_dbw - pl_db[i] + rx_gain_db - n0_dbw        
    return sinrs

def compute_slot_throughput_mbps(sinr_db, waveform, is_in_guard_time):
    """
    Maps SINR to throughput via 5G NR AMC (Adaptive Modulation & Coding).
    - UEs in guard time (RRC switching) get 0 throughput.
    - UEs below lowest MCS threshold (-6 dB) fall into outage (0 throughput).
    - CP-OFDM has higher spectral efficiency than DFT-S-OFDM at high SINR.
    """
    if is_in_guard_time or sinr_db < -6.0:
        return 0.0
    
    sinr_linear = 10.0 ** (sinr_db / 10.0)
    bandwidth_mhz = (12 * cfg.SCS_KHZ * cfg.N_RBS) / 1e3
    
    # Spectral efficiency scaling (CP-OFDM supports higher MIMO/QAM efficiency)
    efficiency_factor = 0.85 if waveform == "CP-OFDM" else 0.72
    max_se = 5.5 if waveform == "CP-OFDM" else 4.2  # bits/s/Hz cap
    
    se = np.minimum(max_se, efficiency_factor * np.log2(1.0 + sinr_linear))
    return bandwidth_mhz * se
