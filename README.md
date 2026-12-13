# Q-Pulsar

**17-Qubit Quantum Fourier Transform (QFT) Pipeline for Pulsar Detection on Real Radio Telescope Data**

Built by **Team QPulsar** (Akshay MS & Kashinath Jayamohan) for **Cosmothon — Problem Statement 05: Open Innovation in Astronomy**.

---

## Overview
Detecting pulsars buried in noisy radio telescope streams requires dedispersing multi-channel data across thousands of Dispersion Measure (DM) trials and running classical $O(N \log N)$ Fast Fourier Transforms on every trial.

**Q-Pulsar** unpacks authentic 4-bit Green Bank Telescope L-band filterbank data (`GBT_Lband_PSR.fil`, target `Mystery_PSR`) using a custom pure-Python SIGPROC binary parser, downsamples $4\times$ so nearly the full $38\,\text{s}$ observation fits into **17 qubits** ($N = 2^{17} = 131{,}072$ bins) without losing the millisecond pulsar or its harmonics, runs a coarse-to-fine DM sweep, and benchmarks a **17-qubit Qiskit QFT** ($O((\log N)^2)$ gates) head-to-head against classical `scipy.fft.rfft`.

---

## Key Results (`Mystery_PSR`)

| Metric | Classical FFT (`scipy.fft.rfft`) | 17-Qubit Qiskit QFT (`AerSimulator`) |
| :--- | :--- | :--- |
| **Input Size** | 131,072 float bins ($37.75\,\text{s}$ @ $288\,\mu\text{s}$) | 17 qubits ($2^{17}$ amplitudes) |
| **Best Dispersion Measure** | $62.00\,\text{pc/cm}^3$ | $62.00\,\text{pc/cm}^3$ |
| **Detected Frequency ($f_0$)** | $216.3781\,\text{Hz}$ | $216.3781\,\text{Hz}$ ($\Delta f = 0.000000\,\text{Hz}$) |
| **Detected Spin Period ($P$)** | $4.6215\,\text{ms}$ | $4.6215\,\text{ms}$ |
| **Transform Cost** | $O(N \log N)$ ops ($1.48\,\text{ms}$ CPU) | 161 gates: 17 H + 136 CP + 8 SWAP ($0.49\,\text{s}$ sim) |

![Classical FFT vs 17-Qubit QFT](assets/mystery_psr_qft_vs_fft.png)

---

## Quantum Circuit Core (4-Qubit Schematic)
Expanded gate-level view of the QFT core (scales identically to 17 qubits / 161 gates):

![QFT Circuit Schematic](assets/qft_circuit_diagram.png)

---

## Repository Structure

```text
Q-Pulsar/
├── README.md
├── requirements.txt
├── .gitignore
├── qft_vs_fft.py
├── GBT_Lband_PSR.fil
├── assets/
│   ├── mystery_psr_qft_vs_fft.png
│   └── qft_circuit_diagram.png
└── docs/
    └── Q-Pulsar_Cosmothon_Round1.pdf
```

---

## Quick Start

```bash
git clone https://github.com/Unknowingly1234/Q-Pulsar.git
cd Q-Pulsar
pip install -r requirements.txt
python qft_vs_fft.py
```

Running `qft_vs_fft.py` prints the DM sweep and FFT vs. QFT metrics in the terminal and displays both the 4-qubit QFT circuit schematic and the spectrum comparison plot on screen.

---

## Honest Limitations
* **Data-loading bottleneck:** Classical amplitude encoding still requires $O(N)$ gates without Quantum RAM (QRAM). This Round 1 benchmark uses `set_statevector()` to isolate the QFT core for future QRAM/quantum-sensor pipelines.
* **Simulation environment:** Validated on noise-free `AerSimulator` in Round 1 before introducing NISQ hardware noise models in Round 2.

---

## Round 2 Roadmap (Demo Day)
* **PRESTO Cross-Validation:** Benchmark QFT outputs directly against observatory-standard **PRESTO** (`rfifind`, `prepdata`, `realfft`, `accelsearch`).
* **AQFT & Noise Testing:** Implement Approximate QFT ($O(n \log n)$ gates) and evaluate peak recovery under realistic Qiskit NISQ noise models.
* **Interactive Club Tool:** Wrap the pipeline in a lightweight Streamlit web app so university astronomy clubs can upload `.fil` files and compare Classical FFT vs. QFT live.

---

## License
Released under the **MIT License**.
