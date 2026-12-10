### AI-Assisted Waveform Switching using DRL algo
AI-Assisted Dynamic Port and Waveform Switching for enhancing UL Coverage for cell-edge users in 5G/6G NR.

> [!IMPORTANT]
> This repo needs further improvement by considering
> optimizations in agent training. 


### AI-Assisted Dynamic Port and Waveform Switching (AI-DPWS) for 5G NR

**Author:** Rajib Dash

A Python simulation and <mark>Deep Reinforcement Learning (DRL)</mark> project implementing <mark>**AI-Assisted Dynamic Port and Waveform Switching (AI-DPWS)**</mark>
for enhancing uplink coverage of cell-edge users in 5G New Radio (NR) networks. It can be extended to 6G RAN as well.

---

### 1. What this AI Project aims and solves?

In 5G networks, a smartphone (User Equipment, or **UE**) uploading data to a cell tower (gNB/Base Station) 
can use two different radio waveforms as of today:

| Feature | CP-OFDM (2 Antenna Ports) | DFT-S-OFDM (1 Antenna Port) |
| :--- | :--- | :--- |
| **Best For** | Users **close** to the tower (Cell-Interior) | Users **far** from the tower (Cell-Edge) |
| **Data Speed** | High spectral efficiency & supports MIMO | Lower peak data rate & higher error rate |
| **Power Efficiency** | High power spikes (PAPR), forcing the phone to lower its transmit power | Smooth signal (low PAPR), allowing **1.5 to 2.5 dB higher transmit power** |

### The Problem statement

Switching between these two waveforms on the fly (**Dynamic Port and Waveform Switching**, or **DPWS**) requires 
sending a reconfiguration message (via RRC) that briefly pauses the user's connection for **16.75 ms to 19 ms**. 
If the WF switching rules are poorly tuned, users bounce back and forth ("ping-pong effect") and in the meantime 
lose throughput.

### Current best thinking _AI Assisted Solution_ in RAN

**AI-DPWS** uses a **Deep Q-Learning (DQN)** agent which is sitting in the network controller to automatically 
tune the waveform switching rules based on live, real-world cell statistics—boosting upload speeds for struggling 
cell-edge users without slowing down the rest of the cell.

---

### 2. How the System Works

### Step 1: The 5G Uplink Environment

* **Signal & Channel**: Simulates a 28 GHz mmWave Urban Macro cell with 50 users placed between 25 m and 300 m from the tower.
* **Power Amplifier Limits**: Models real hardware distortion (Rapp PA model) and out-of-band emission limits (Maximum Power Reduction / MPR), capturing why CP-OFDM loses power near the cell edge.
* **Smart Switching Guard (Algorithm 1)**: Every 2 ms, the tower checks the user's signal quality (SINR) using Sounding Reference Signals (SRS). To prevent rapid switching:
  * **Threshold (ζ)**: If a `CP-OFDM` user's SINR drops below ζ, a counter starts.
  * **Hysteresis (ξ)**: If a `DFT-S-OFDM` user's SINR rises above ζ + ξ, a counter starts.
  * **Counter & Timer (C, T)**: A switch only happens if the condition holds for C checks within a window of T checks.

### Step 2: The AI Agent (Deep Q-Network)

```text
+-------------------------------------------------------------------+
|                     5G NR Cell Environment                        |
|  - 50 UEs running DPWS switching, power control & data transfers  |
|  - Collects network-wide SNR & Timing Advance (distance) charts   |
+---------------------------------+---------------------------------+
                                  |
                                  v  8 Summary KPIs + Throughput Score
+-------------------------------------------------------------------+
|               Centralized AI Controller (DQN Agent)               |
|  - Lightweight Neural Network (8 Inputs -> 60 Hidden -> 9 Actions)|
|  - Nudges Threshold (ζ) by ±1 dB and Hysteresis (ξ) by ±0.5 dB    |
+---------------------------------+---------------------------------+
                                  |
                                  v  Updated Switching Rules (ζ, ξ)
+-------------------------------------------------------------------+
|               Better Cell-Edge Coverage & Throughput              |
+-------------------------------------------------------------------+
```

* **What the AI looks (State)**: Instead of tracking every individual phone, the AI reads realistic cell-wide **histograms** (12 buckets each) of **Signal-to-Noise Ratio (SNR)** and **Timing Advance (TA)** (which measures user distance from the tower). It summarizes these charts into 8 simple ratios and averages.
* **What the AI does (Actions)**: At each step, the AI chooses from **9 small adjustments**—increasing, keeping, or decreasing the SNR threshold (± 1 dB) and hysteresis (± 0.5 dB).
* **How the AI learns (Reward)**: The AI is rewarded for improving the **lowest throughput percentiles** (`p10` through `p45`, representing the slowest cell-edge users) while also weighting the **cell average** so it never sacrifices overall network speed.

---

### 3. Simulation & Training Setup

All default values in `config.py` match the exact setup used in the simulation model:

| Category | Key Settings |
| :--- | :--- |
| **5G Network** | `28 GHz` carrier, `15 kHz` subcarrier spacing, `20` Resource Blocks, `1000` slots per step (`1 sec`), `50` stationary UEs (`25 m – 300 m` range) |
| **Power & Hardware** | Max UE power: `23 dBm`, PA saturation: `24 dBm`, SRS interval: `2 ms`, RRC switch interruption: `~18 ms` |
| **DPWS Defaults** | Initial Threshold (ζ): `0 dB`, Initial Hysteresis (ξ): `5 dB`, Step sizes: `1 dB` (ζ) and `0.5 dB` (ξ) |
| **AI Model (DQN)** | 1 hidden layer (`60` ReLU nodes), Adam optimizer (`lr = 0.05`), Discount factor `0.01`, Batch size `350`, Replay buffer `750` |
| **Training & Eval** | Trained for `43` episodes (`75` steps each); Evaluated on `16` fresh user layouts (`20` steps each) |

---

### 4. Key Benchmark Results

When tested across **16 independent user layouts**, **AI-DPWS** significantly outperforms locking the network into either waveform permanently:

| User Group | Gain vs. Fixed CP-OFDM | Gain vs. Fixed DFT-S-OFDM | Takeaway |
| :--- | :---: | :---: | :--- |
| **Worst 10% (`p10` Cell Edge)** | **+297.9%** | **+216.9%** | Massive boost for users farthest from the tower |
| **Bottom 20% (`p20`)** | **+27.3%** | **+7.6%** | Consistent gains across weak-signal zones |
| **Bottom 30% (`p30`)** | **+8.8%** | **+2.0%** | Smooth transition zone handling |
| **Whole Cell Average** | **+0.1%** *(Maintained)* | **+3.4%** *(Improved)* | Zero penalty to fast cell-center users |

---

### 5. Project repo Structure & quickstart

```text

AI-DPWS-5G-NR/
├── .github/
│   └── workflows/
│       └── python-test.yml
├── .gitignore
├── LICENSE
├── README.md              # Project overview and guide
├── requirements.txt       # Python dependencies (NumPy, TensorFlow, Matplotlib)
├── config.py              # All 5G RAN network and AI hyper parameters
├── physics_5g.py          # 5G pathloss, non-linear PA, SINR, and throughput calculations
├── dpws_agent.py          # DPWS switching state machine, KPI extraction, and DQN agent
├── main.py                # Main script to train the AI, run benchmarks, and plot results
└── test_simulation.py     # Main script to end-to-end test.

```

### Run the Simulation

```bash
# 1. Clone the repository
git clone https://github.com/rajibdash/AI-Assisted-Waveform-Switching-DRL.git
cd AI-Assisted-Waveform-Switching-DRL

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train the agent and generate the throughput comparison chart
python main.py
```
---

### Citation

```bibtex
@software{dash2026aidpws,
  author       = {Dash, Rajib},
  title        = {AI-Assisted Dynamic Port and Waveform Switching for Enhancing UL Coverage in 5G NR},
  year         = {2026},
  url          = {https://github.com/rajibdash/AI-Assisted-Waveform-Switching-DRL.git}
}
```
---

### Disclaimer

> [!TIP]
> This simulation project is for internal purpose, and not claiming to be delivered as a package.


