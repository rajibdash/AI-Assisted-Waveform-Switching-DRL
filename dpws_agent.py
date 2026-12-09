#!/usr/bin/env python3

"""
Author: Rajib Dash
Description: DPWS agent class
"""

import random
from collections import deque
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
import config as cfg

class DPWSController:
    """Implements Algorithm 1: Dynamic Port and Waveform Switching per UE."""
    def __init__(self, num_ues):
        self.num_ues = num_ues
        self.waveforms = ["CP-OFDM"] * num_ues
        self.c = np.zeros(num_ues, dtype=int)
        self.t = np.zeros(num_ues, dtype=int)
        self.guard_slots_remaining = np.zeros(num_ues, dtype=int)

    def step_srs(self, sinr_estimates, zeta, xi):
        """Executed at every SRS reception (every 2 slots)."""
        guard_slots = int(np.ceil(cfg.GUARD_TIME_MS / cfg.SLOT_DURATION_MS))
        
        for i in range(self.num_ues):
            if self.guard_slots_remaining[i] > 0:
                continue
                
            gamma = sinr_estimates[i]
            wf = self.waveforms[i]
            
            if self.t[i] < cfg.DPWS_TIMER_T:
                if wf == "CP-OFDM" and gamma < zeta:
                    self.c[i] += 1
                elif wf == "DFT-S-OFDM" and gamma > (zeta + xi):
                    self.c[i] += 1
                else:
                    self.c[i] = 0
                    self.t[i] = 0
                
                if self.c[i] >= cfg.DPWS_COUNTER_C:
                    # Trigger RRC Reconfiguration Waveform & Port Switch
                    self.waveforms[i] = "DFT-S-OFDM" if wf == "CP-OFDM" else "CP-OFDM"
                    self.c[i] = 0
                    self.t[i] = 0
                    self.guard_slots_remaining[i] = guard_slots
                else:
                    self.t[i] += 1
            else:
                self.c[i] = 0
                self.t[i] = 0

    def decrement_guard_timers(self):
        self.guard_slots_remaining = np.maximum(0, self.guard_slots_remaining - 1)


def compute_histogram_descriptors(snr_history, ta_percent):
    """Computes Equation (3) & Equation (4) state representation."""
    sinr_counts, _ = np.histogram(snr_history, bins=cfg.SINR_BINS)
    ta_counts, _ = np.histogram(ta_percent, bins=cfg.TA_BINS)
    
    def R_and_D(counts, l_idx):
        # Convert 1-based paper index l to 0-based Python slice
        upper = np.sum(counts[l_idx - 1:])
        lower = np.sum(counts[:l_idx - 1])
        total = np.sum(counts)
        r_val = upper / (lower + 1e-6)
        d_val = upper / (total + 1e-6)
        return r_val, d_val

    r6_sinr, _ = R_and_D(sinr_counts, 6)
    r5_sinr, d5_sinr = R_and_D(sinr_counts, 5)
    r6_ta, _ = R_and_D(ta_counts, 6)
    r3_ta, _ = R_and_D(ta_counts, 3)
    
    return r6_sinr, r5_sinr, r6_ta, r3_ta, d5_sinr


def compute_reward(prev_metrics, curr_metrics):
    """Computes Equations (5), (6), and (7)."""
    rel_gains = (curr_metrics - prev_metrics) / (prev_metrics + 1e-6)
    raw_reward = cfg.REWARD_SCALE_THETA * np.dot(cfg.REWARD_WEIGHTS, rel_gains)
    clipped_reward = np.clip(raw_reward, -abs(cfg.REWARD_CLIP), abs(cfg.REWARD_CLIP))
    return float(clipped_reward)


class DQNAgent:
    """Deep Q-Network with single hidden layer (60 nodes) and 9 actions."""
    def __init__(self):
        self.state_size = 8
        # 3 actions for zeta (-1, 0, +1) x 3 actions for xi (-0.5, 0, +0.5) = 9 actions
        self.action_pairs = [
            (dz, dx) 
            for dz in [-cfg.DELTA_ZETA, 0.0, cfg.DELTA_ZETA] 
            for dx in [-cfg.DELTA_XI, 0.0, cfg.DELTA_XI]
        ]
        self.action_size = len(self.action_pairs)
        self.memory = deque(maxlen=cfg.BUFFER_SIZE)
        self.epsilon = cfg.EPSILON_START
        self.epsilon_decay = (cfg.EPSILON_START - cfg.EPSILON_MIN) / (
            cfg.NUM_TRAIN_EPISODES * cfg.TRAIN_STEPS_PER_EPISODE * 0.8
        )
        self.model = self._build_model()

    def _build_model(self):
        model = models.Sequential([
            layers.Input(shape=(self.state_size,)),
            layers.Dense(cfg.N_HIDDEN, activation='relu'),
            layers.Dense(self.action_size, activation='linear')
        ])
        model.compile(
            optimizer=optimizers.Adam(learning_rate=cfg.LEARNING_RATE),
            loss='mse'
        )
        return model

    def act(self, state, eval_mode=False):
        if not eval_mode and np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        q_values = self.model.predict(state[np.newaxis, :], verbose=0)
        return int(np.argmax(q_values[0]))

    def remember(self, state, action, reward, next_state):
        self.memory.append((state, action, reward, next_state))

    def replay(self):
        if len(self.memory) < cfg.BATCH_SIZE:
            return
        minibatch = random.sample(self.memory, cfg.BATCH_SIZE)
        states = np.array([m[0] for m in minibatch])
        actions = np.array([m[1] for m in minibatch])
        rewards = np.array([m[2] for m in minibatch])
        next_states = np.array([m[3] for m in minibatch])

        target_q = self.model.predict(states, verbose=0)
        next_q = self.model.predict(next_states, verbose=0)

        for i in range(cfg.BATCH_SIZE):
            target_q[i, actions[i]] = rewards[i] + cfg.DISCOUNT_FACTOR * np.max(next_q[i])

    def save_weights(self, filepath="ai_dpws_dqn.weights.h5"):
        """Saves the trained Q-Network weights to disk."""
        self.model.save_weights(filepath)

    def load_weights(self, filepath="ai_dpws_dqn.weights.h5"):
        """Loads pre-trained Q-Network weights and sets epsilon to minimum."""
        self.model.load_weights(filepath)
        self.epsilon = cfg.EPSILON_MIN    

        self.model.fit(states, target_q, epochs=1, verbose=0)
        if self.epsilon > cfg.EPSILON_MIN:
            self.epsilon = max(cfg.EPSILON_MIN, self.epsilon - self.epsilon_decay)
