# 🛰️ Anti-LIF Core: Spiking Neural Network for RF Signal Classification

**Anti-LIF** is an adaptive neuromorphic architecture designed to solve the energy-efficiency gap in Edge AI. This repository demonstrates the superiority of Spiking Neural Networks (SNN) over traditional ANNs in high-interference environments.

## 🚀 Key Innovation: Adaptive Homeostasis
[cite_start]Unlike standard SNNs, Anti-LIF utilizes a dynamic thresholding mechanism that adjusts neuronal sensitivity based on environmental noise levels, achieving **93.0% average energy savings** compared to traditional models[cite: 2, 3].

## 📊 Performance Benchmark (Real Data)
[cite_start]Validated with the **antilif-rf-benchmark-v1**, a dataset of 2,000 real-world RF signals.

| Metric | Baseline ANN | Anti-LIF SNN |
| :--- | :--- | :--- |
| **Max Accuracy** | 100% | [cite_start]100%  |
| **Energy Consumption** | 100% | [cite_start]**~7%**  |
| **Energy Saving** | 0% | [cite_start]**93%** [cite: 2, 3] |

## 📂 Public Dataset Inclusion
[cite_start]This repo includes a balanced subset of 2,000 samples (I/Q complex signals) captured in dense urban environments (Venezuela 2025). 
- [cite_start]**Samples:** 1,000 Signal / 1,000 Noise.
- [cite_start]**Format:** float32 .npy arrays.

## 🛠️ Usage
1. Clone this repo.
2. Ensure you have `torch`, `numpy`, and `sklearn` installed.
3. Run `python main.py` to replicate the results.


## 📚 Scientific Publication
This repository is the official implementation of the paper:
**"Anti-LIF: A Universal Spiking Neural Network Architecture for Robust Pattern Detection Across Real-World Domains on Resource-Constrained Hardware"**
Published at **TechRxiv**. 

🔗 [Read the full paper here](https://www.techrxiv.org/users/1002551/articles/1364931-anti-lif-a-universal-spiking-neural-network-architecture-for-robust-pattern-detection-across-real-world-domains-on-resource-constrained-hardware)

### 🧠 Core Innovation
The **Anti-LIF** neuron model introduces a self-regulating homeostasis mechanism. By dynamically adjusting the firing threshold ($V_{th}$), the network maintains high accuracy in non-Gaussian noise environments while keeping neuronal activity (energy cost) at a minimum.

### 📊 Key Performance Metrics
- **Energy Saving:** 93.0% average vs. traditional ANNs.
- **Robustness:** Stable performance at SNR as low as -20dB.
- **Hardware Efficiency:** Optimized for event-driven processing (FPGA, RISC-V, Neuromorphic chips).

---

## 🤝 Commercial & Partnership Inquiries
The Anti-LIF technology is designed for industrial-scale deployment in Edge AI devices. We are open to collaborations, licensing, and Pilot Projects (PoC).

**Our Enterprise Solutions include:**
* **Full Dataset Access:** Training on our master 10k real-world RF dataset.
* **Hardware Porting:** Custom kernels optimized for specific low-power hardware (FPGAs, ESP32, ARM Cortex-M).
* **Multi-Class Training:** Advanced models for complex protocol identification.

📩 **Contact:** temporaledwin58@gmail.com  o vía [LinkedIn] https://www.linkedin.com/in/edwin-romano-b53a50393/


# Citation

@article{edwin2025antilif,
  title={Anti-LIF: A Universal Spiking Neural Network Architecture for Robust Pattern Detection Across Real-World Domains on Resource-Constrained Hardware},
  author={Edwin},
  journal={TechRxiv},
  year={2025},
  publisher={IEEE},
  doi={10.36227/techrxiv.1364931},
  url={https://www.techrxiv.org/users/1002551/articles/1364931-anti-lif-a-universal-spiking-neural-network-architecture-for-robust-pattern-detection-across-real-world-domains-on-resource-constrained-hardware}
}
