#!/usr/bin/env python3

"""
Author: Rajib Dash
Description: main class
"""

import numpy as np
import matplotlib.pyplot as plt
import config as cfg
import argparse
import os
from physical_5g import compute_instantaneous_sinr, compute_slot_throughput_mbps
from dpws_agent import DPWSController, DQNAgent, compute_histogram_descriptors, compute_reward

class FiveGCellEnv:
    def __init__(self, num_ues=cfg.UES_PER_EPISODE):
        self.num_ues = num_ues
        self.reset_drop()

    def reset_drop(self):
        """Generates a new random drop of stationary UEs (25m to 300m)."""
        # Uniform area distribution: r = sqrt(U * (R_max^2 - R_min^2) + R_min^2)
        u = np.random.uniform(0, 1, self.num_ues)
        self.distances = np.sqrt(u * (cfg.MAX_DIST_M**2 - cfg.MIN_DIST_M**2) + cfg.MIN_DIST_M**2)
        
        # Timing Advance (%) relative to max cell range + delay spread jitter
        self.ta_percent = (self.distances / cfg.MAX_DIST_M) * 100.0 + np.random.normal(0, 3.0, self.num_ues)
        
        self.zeta = cfg.DEFAULT_ZETA_DB
        self.xi = cfg.DEFAULT_XI_DB
        self.dpws = DPWSController(self.num_ues)
        
        # Initial step simulation to build initial state
        state, self.prev_metrics = self.simulate_transmission_window()
        return state

    def simulate_transmission_window(self, fixed_waveform=None):
        """Simulates 1000 slots (1 second) of UL transmission."""
        if fixed_waveform is not None:
            self.dpws.waveforms = [fixed_waveform] * self.num_ues
            self.dpws.guard_slots_remaining.fill(0)

        ue_throughputs = np.zeros(self.num_ues)
        all_sinrs = []

        # Correlated Rayleigh fading across slots (stationary 0.4 km/h user)
        base_fading = np.random.rayleigh(scale=1.0, size=self.num_ues) ** 2

        for slot in range(cfg.TX_LENGTH_SLOTS):
            # Small temporal fading variation
            slot_fading = base_fading * np.random.lognormal(0, 0.15, size=self.num_ues)
            sinrs = compute_instantaneous_sinr(self.distances, self.dpws.waveforms, slot_fading)
            all_sinrs.extend(sinrs)

            # Periodic SRS reception every 2 ms (2 slots)
            if fixed_waveform is None and (slot % cfg.SRS_PERIODICITY_MS == 0):
                self.dpws.step_srs(sinrs, self.zeta, self.xi)

            # Calculate slot throughput per UE
            for i in range(self.num_ues):
                in_guard = self.dpws.guard_slots_remaining[i] > 0
                ue_throughputs[i] += compute_slot_throughput_mbps(
                    sinrs[i], self.dpws.waveforms[i], in_guard
                )

            self.dpws.decrement_guard_timers()

        avg_ue_throughputs = ue_throughputs / cfg.TX_LENGTH_SLOTS
        
        # Filter out UEs in complete outage for the entire duration (Section V)
        scheduled_tp = avg_ue_throughputs[avg_ue_throughputs > 0]
        if len(scheduled_tp) == 0:
            scheduled_tp = np.array([1e-4])

        # Compute G_k metrics (p10..p45 and Avg)
        metrics = []
        for p in cfg.REWARD_PERCENTILES:
            if p == -1:
                metrics.append(np.mean(scheduled_tp))
            else:
                metrics.append(np.percentile(scheduled_tp, p))
        metrics = np.array(metrics)

        # Build State Vector s[n] (Eq. 4)
        r6_sinr, r5_sinr, r6_ta, r3_ta, d5_sinr = compute_histogram_descriptors(all_sinrs, self.ta_percent)
        mean_sinr = float(np.mean(all_sinrs))
        state = np.array([
            self.zeta, self.xi, mean_sinr, r6_sinr, r5_sinr, r6_ta, r3_ta, d5_sinr
        ], dtype=np.float32)

        return state, metrics

    def step(self, dzeta, dxi):
        self.zeta = np.clip(self.zeta + dzeta, -10.0, 20.0)
        self.xi = np.clip(self.xi + dxi, 0.5, 15.0)
        
        next_state, curr_metrics = self.simulate_transmission_window()
        reward = compute_reward(self.prev_metrics, curr_metrics)
        self.prev_metrics = curr_metrics
        return next_state, reward, curr_metrics


def main():
    env = FiveGCellEnv()
    agent = DQNAgent()

    print("=== Training AI-DPWS Agent ===")
    for ep in range(cfg.NUM_TRAIN_EPISODES):
        state = env.reset_drop()
        ep_reward = 0.0
        for step in range(cfg.TRAIN_STEPS_PER_EPISODE):
            action_idx = agent.act(state, eval_mode=False)
            dz, dx = agent.action_pairs[action_idx]
            next_state, reward, _ = env.step(dz, dx)
            
            agent.remember(state, action_idx, reward, next_state)
            agent.replay()
            
            state = next_state
            ep_reward += reward
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"Episode {ep+1:02d}/{cfg.NUM_TRAIN_EPISODES} | Reward: {ep_reward:+.3f} | Epsilon: {agent.epsilon:.3f}")

    print("\n=== Evaluating Against Fixed Waveforms (16 Episodes) ===")
    cp_results, dfts_results, ai_results = [], [], []

    for ep in range(cfg.NUM_EVAL_EPISODES):
        state = env.reset_drop()
        
        # 1. Fixed CP-OFDM Baseline
        _, cp_metrics = env.simulate_transmission_window(fixed_waveform="CP-OFDM")
        cp_results.append(cp_metrics)
        
        # 2. Fixed DFT-S-OFDM Baseline
        _, dfts_metrics = env.simulate_transmission_window(fixed_waveform="DFT-S-OFDM")
        dfts_results.append(dfts_metrics)
        
        # 3. AI-DPWS Evaluation (20 steps)
        env.zeta = cfg.DEFAULT_ZETA_DB
        env.xi = cfg.DEFAULT_XI_DB
        env.dpws = DPWSController(env.num_ues)
        state, _ = env.simulate_transmission_window()
        
        for _ in range(cfg.EVAL_STEPS_PER_EPISODE):
            action_idx = agent.act(state, eval_mode=True)
            dz, dx = agent.action_pairs[action_idx]
            state, _, ai_metrics = env.step(dz, dx)
        ai_results.append(ai_metrics)

    cp_mean = np.mean(cp_results, axis=0)
    dfts_mean = np.mean(dfts_results, axis=0)
    ai_mean = np.mean(ai_results, axis=0)

    labels = ["p10", "p15", "p20", "p25", "p30", "p35", "p40", "p45", "Avg"]
    print("\n--- Evaluation Throughput (Mbps) & Gains ---")
    print(f"{'Metric':<6} | {'CP-OFDM':<8} | {'DFT-S':<8} | {'AI-DPWS':<8} | {'Gain vs CP (%)':<14} | {'Gain vs DFT-S (%)'}")
    print("-" * 72)
    for i, lbl in enumerate(labels):
        gain_cp = ((ai_mean[i] - cp_mean[i]) / (cp_mean[i] + 1e-6)) * 100
        gain_dfts = ((ai_mean[i] - dfts_mean[i]) / (dfts_mean[i] + 1e-6)) * 100
        print(f"{lbl:<6} | {cp_mean[i]:<8.4f} | {dfts_mean[i]:<8.4f} | {ai_mean[i]:<8.4f} | {gain_cp:+13.2f}% | {gain_dfts:+13.2f}%")

    # Plot low percentiles comparison (Reproducing Fig. 3a)
    x = np.arange(3)
    width = 0.25
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - width, [cp_mean[0], cp_mean[2], cp_mean[4]], width, label='CP-OFDM')
    ax.bar(x, [dfts_mean[0], dfts_mean[2], dfts_mean[4]], width, label='DFT-S-OFDM')
    ax.bar(x + width, [ai_mean[0], ai_mean[2], ai_mean[4]], width, label='AI-DPWS')
    ax.set_xticks(x)
    ax.set_xticklabels(['p10', 'p20', 'p30'])
    ax.set_ylabel('Throughput (Mbps)')
    ax.set_title('Cell-Edge Throughput Comparison (AI-DPWS vs Fixed Waveforms)')
    ax.legend()
    plt.tight_layout()
    plt.savefig("throughput_comparison.png", dpi=150)
    print("\nSaved plot to throughput_comparison.png")

    args = parse_args()

    if args.eval_only:
        if not os.path.exists(args.weights):
            raise FileNotFoundError(f"Weights file not found: {args.weights}")
        agent.load_weights(args.weights)
        print(f"=== Loaded pre-trained weights from {args.weights} ===")
    else:
        print("=== Training AI-DPWS Agent ===")
        for ep in range(cfg.NUM_TRAIN_EPISODES):
            state = env.reset_drop()
            ep_reward = 0.0
            for step in range(cfg.TRAIN_STEPS_PER_EPISODE):
                action_idx = agent.act(state, eval_mode=False)
                dz, dx = agent.action_pairs[action_idx]
                next_state, reward, _ = env.step(dz, dx)

                agent.remember(state, action_idx, reward, next_state)
                agent.replay()

                state = next_state
                ep_reward += reward
            if (ep + 1) % 5 == 0 or ep == 0:
                print(f"Episode {ep+1:02d}/{cfg.NUM_TRAIN_EPISODES} | Reward: {ep_reward:+.3f} | Epsilon: {agent.epsilon:.3f}")

        agent.save_weights(args.weights)
        print(f"Saved trained model weights to {args.weights}")

def parse_args():
    parser = argparse.ArgumentParser(description="5G NR AI-DPWS Simulation")
    parser.add_argument(
        "--weights",
        type=str,
        default="ai_dpws_dqn.weights.h5",
        help="Path to save or load DQN model weights",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and evaluate using saved weights",
    )
    return parser.parse_args()

if __name__ == "__main__":
    main()
