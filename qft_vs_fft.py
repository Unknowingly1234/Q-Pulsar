import os
import struct
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import rfft, rfftfreq
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate
from qiskit_aer import AerSimulator


FIL_PATH = "GBT_Lband_PSR.fil"
N_QUBITS = 17           # 2^17 = 131,072 samples
DOWNSAMP = 4            # 288 us effective resolution
SHOTS = 100_000
MIN_FREQ_HZ = 5.0       # skip low-freq baseline drift
DEMO_QUBITS = 4         # 4-qubit view so the circuit stays readable


def read_sigproc_fil(filepath):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Couldn't find '{filepath}' in {os.getcwd()}")

    str_keys = {"rawdatafile", "source_name"}
    dbl_keys = {
        "tsamp", "tstart", "fch1", "foff", "src_raj", "src_dej",
        "az_start", "za_start", "refdm", "period", "fchannel",
    }
    int_keys = {
        "telescope_id", "machine_id", "data_type", "barycentric",
        "pulsarcentric", "nbits", "nsamples", "nchans", "nifs",
        "nbeams", "ibeam", "signed", "headerlen",
    }

    header = {}
    with open(filepath, "rb") as f:
        while True:
            n = struct.unpack("<i", f.read(4))[0]
            key = f.read(n).decode("ascii")
            if key == "HEADER_START":
                continue
            if key == "HEADER_END":
                break
            if key in str_keys:
                slen = struct.unpack("<i", f.read(4))[0]
                header[key] = f.read(slen).decode("ascii")
            elif key in dbl_keys:
                header[key] = struct.unpack("<d", f.read(8))[0]
            elif key in int_keys:
                header[key] = struct.unpack("<i", f.read(4))[0]
            else:
                raise ValueError(f"Unknown header key: {key}")

        nbits = header["nbits"]
        nchans = header["nchans"]

        if nbits == 4:
            # 4-bit SIGPROC packs 2 unsigned samples per byte (low nibble first)
            raw_bytes = np.fromfile(f, dtype=np.uint8)
            unpacked = np.empty(raw_bytes.size * 2, dtype=np.uint8)
            unpacked[0::2] = raw_bytes & 0x0F
            unpacked[1::2] = (raw_bytes >> 4) & 0x0F
            data_2d = unpacked.reshape(-1, nchans)
        elif nbits == 8:
            data_2d = np.fromfile(f, dtype=np.uint8).reshape(-1, nchans)
        elif nbits == 16:
            data_2d = np.fromfile(f, dtype=np.uint16).reshape(-1, nchans)
        elif nbits == 32:
            data_2d = np.fromfile(f, dtype=np.float32).reshape(-1, nchans)
        else:
            raise ValueError(f"Unsupported nbits: {nbits}")

    return header, data_2d


def dedisperse(data_2d, dm, freqs_mhz, tsamp_sec):
    f_ref = np.max(freqs_mhz)
    delays_sec = 4.148808e3 * dm * (freqs_mhz**-2 - f_ref**-2)
    shifts = np.round(delays_sec / tsamp_sec).astype(int)

    ts = np.zeros(data_2d.shape[0], dtype=np.float64)
    for ch in range(data_2d.shape[1]):
        ts += np.roll(data_2d[:, ch], -shifts[ch])
    return ts


def fft_peak_snr(ts, freqs_hz, min_freq=5.0):
    sig = ts - np.mean(ts)
    power = np.abs(rfft(sig)) ** 2
    p_valid = power[freqs_hz >= min_freq]
    return np.max(p_valid) / (np.median(p_valid) + 1e-12)


def plot_qft_circuit(n_demo=4, n_full=17):
    qc_demo = QuantumCircuit(n_demo)
    prep_gate = QuantumCircuit(n_demo, name="Amp_Encode").to_instruction()
    qc_demo.append(prep_gate, range(n_demo))
    qc_demo.barrier(label="QFT Core")

    for target in reversed(range(n_demo)):
        qc_demo.h(target)
        for control in reversed(range(target)):
            k = target - control
            qc_demo.cp(np.pi / (2**k), control, target)

    qc_demo.barrier(label="Bit-Rev")
    for i in range(n_demo // 2):
        qc_demo.swap(i, n_demo - 1 - i)

    qc_demo.barrier(label="Readout")
    qc_demo.measure_all()

    print("\nQFT Circuit (4-qubit view):")
    print(qc_demo.draw(output="text", fold=120))

    full_gates = n_full + (n_full * (n_full - 1)) // 2 + (n_full // 2)
    dark_style = {
        "backgroundcolor": "#0f172a",
        "textcolor": "#f8fafc",
        "gatetextcolor": "#0f172a",
        "subtextcolor": "#cbd5e1",
        "linecolor": "#94a3b8",
        "creglinecolor": "#64748b",
        "barrierfacecolor": "#1e293b",
        "displaycolor": {
            "Amp_Encode": ("#fb923c", "#0f172a"),
            "h": ("#38bdf8", "#0f172a"),
            "cp": ("#c084fc", "#0f172a"),
            "swap": ("#fb923c", "#0f172a"),
            "measure": ("#334155", "#f8fafc"),
        },
    }

    fig = qc_demo.draw(output="mpl", style=dark_style, fold=-1, scale=0.88)
    fig.patch.set_facecolor("#0f172a")
    fig.suptitle(
        f"Q-Pulsar QFT Circuit ({n_demo}-Qubit Schematic · Scales to {n_full} Qubits = {full_gates} QFT Gates)",
        color="#f8fafc", fontsize=11.5, fontweight="bold", y=0.98
    )


def plot_spectrum(freqs_hz, fft_probs, qft_probs, best_dm, fft_peak_idx, qft_peak_idx):
    plt.rcParams.update({
        "font.size": 10,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
    })

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 5.6), sharex=True, dpi=100)
    fig.patch.set_facecolor("#0f172a")

    mask = (freqs_hz >= MIN_FREQ_HZ) & (freqs_hz <= 1000.0)
    f_plot = freqs_hz[mask]

    fft_f0, qft_f0 = freqs_hz[fft_peak_idx], freqs_hz[qft_peak_idx]
    fft_p_ms, qft_p_ms = 1000.0 / fft_f0, 1000.0 / qft_f0

    fig.suptitle(
        f"Mystery_PSR (GBT L-Band, DM = {best_dm:.1f} $\\mathrm{{pc/cm^3}}$) — Classical FFT vs. {N_QUBITS}-Qubit QFT",
        color="#f8fafc", fontsize=12.5, fontweight="bold", y=0.96
    )

    for ax in (ax1, ax2):
        ax.set_facecolor("#161e2e")
        ax.tick_params(colors="#cbd5e1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#475569")
        ax.spines["bottom"].set_color("#475569")
        ax.grid(alpha=0.18, color="#94a3b8", linestyle="--")
        ax.set_xlim(0, 1000)

    fft_y = fft_probs[fft_peak_idx]
    ax1.plot(f_plot, fft_probs[mask], color="#38bdf8", lw=1.1, label="Classical FFT (scipy.fft.rfft)")
    ax1.axvline(fft_f0, color="#fb923c", ls="--", lw=1.0, alpha=0.85)
    ax1.set_ylim(0, fft_y * 1.32)
    ax1.annotate(
        f"$f_0$ = {fft_f0:.2f} Hz  (P = {fft_p_ms:.2f} ms)",
        xy=(fft_f0, fft_y),
        xytext=(fft_f0 + 35, fft_y * 1.07),
        ha="left", va="center", fontsize=9.5, color="#fb923c", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#fb923c", lw=1.2),
    )
    ax1.set_ylabel("Normalized Power", color="#e2e8f0", labelpad=8)
    ax1.legend(loc="upper right", fontsize=9.5, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    qft_y = qft_probs[qft_peak_idx]
    ax2.plot(f_plot, qft_probs[mask], color="#c084fc", lw=1.1, label=f"{N_QUBITS}-Qubit Qiskit QFT ({SHOTS:,} shots)")
    ax2.axvline(qft_f0, color="#fb923c", ls="--", lw=1.0, alpha=0.85)
    ax2.set_ylim(0, qft_y * 1.32)
    ax2.annotate(
        f"$f_0$ = {qft_f0:.2f} Hz  (P = {qft_p_ms:.2f} ms)",
        xy=(qft_f0, qft_y),
        xytext=(qft_f0 + 35, qft_y * 1.07),
        ha="left", va="center", fontsize=9.5, color="#fb923c", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#fb923c", lw=1.2),
    )
    ax2.set_xlabel("Frequency (Hz)", color="#e2e8f0", labelpad=6)
    ax2.set_ylabel("Measurement Prob.", color="#e2e8f0", labelpad=8)
    ax2.legend(loc="upper right", fontsize=9.5, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    fig.subplots_adjust(left=0.11, right=0.97, top=0.88, bottom=0.12, hspace=0.14)


def main():
    print(f"Loading {FIL_PATH}...")
    header, raw_2d = read_sigproc_fil(FIL_PATH)
    tsamp = float(header["tsamp"])
    fch1 = float(header["fch1"])
    foff = float(header["foff"])
    nchans = int(header["nchans"])
    freqs_mhz = fch1 + np.arange(nchans) * foff

    print(
        f"Loaded '{header.get('source_name', 'Unknown')}' | "
        f"shape={raw_2d.shape}, nbits={header['nbits']}, "
        f"tsamp={tsamp * 1e6:.1f} us, fch1={fch1:.1f} MHz"
    )

    N = 2**N_QUBITS
    eff_tsamp = tsamp * DOWNSAMP
    needed = N * DOWNSAMP

    if raw_2d.shape[0] >= needed:
        trimmed = raw_2d[:needed, :]
    else:
        trimmed = np.pad(raw_2d, ((0, needed - raw_2d.shape[0]), (0, 0)), mode="median")

    data_4x = trimmed.reshape(N, DOWNSAMP, nchans).mean(axis=1, dtype=np.float32)

    # normalize channels and subtract zero-DM mean to cut broadband RFI
    ch_med = np.median(data_4x, axis=0)
    ch_std = np.std(data_4x, axis=0)
    ch_std[ch_std == 0] = 1.0
    data_clean = (data_4x - ch_med) / ch_std
    data_clean -= np.mean(data_clean, axis=1, keepdims=True)

    freqs_hz = rfftfreq(N, d=eff_tsamp)

    # coarse-to-fine DM sweep
    print("Running DM sweep...")
    coarse_dm, coarse_snr = 0.0, -1.0
    for dm in np.arange(10.0, 102.0, 2.0):
        snr = fft_peak_snr(dedisperse(data_clean, dm, freqs_mhz, eff_tsamp), freqs_hz, MIN_FREQ_HZ)
        if snr > coarse_snr:
            coarse_dm, coarse_snr = dm, snr

    best_dm, best_snr, best_ts = coarse_dm, -1.0, None
    for dm in np.arange(max(1.0, coarse_dm - 2.0), coarse_dm + 2.25, 0.25):
        ts = dedisperse(data_clean, dm, freqs_mhz, eff_tsamp)
        snr = fft_peak_snr(ts, freqs_hz, MIN_FREQ_HZ)
        if snr > best_snr:
            best_dm, best_snr, best_ts = dm, snr, ts

    # zero-mean & L2 normalize so FFT and QFT get the exact same input
    norm_signal = (best_ts - np.mean(best_ts)).astype(np.float64)
    norm_signal /= np.linalg.norm(norm_signal)

    # classical FFT
    t0 = time.perf_counter()
    fft_power = np.abs(rfft(norm_signal)) ** 2
    fft_power[0] = 0.0
    fft_probs = fft_power / np.sum(fft_power)
    fft_time = time.perf_counter() - t0

    # 17-qubit QFT on statevector simulator
    print(f"Running {N_QUBITS}-qubit QFT ({SHOTS:,} shots)...")
    t0 = time.perf_counter()
    qc = QuantumCircuit(N_QUBITS)
    qc.set_statevector(norm_signal)
    qc.append(QFTGate(N_QUBITS), range(N_QUBITS))
    qc.measure_all()

    sim = AerSimulator(method="statevector")
    tqc = transpile(qc, sim, optimization_level=0)
    counts = sim.run(tqc, shots=SHOTS).result().get_counts()
    qft_time = time.perf_counter() - t0

    # fold positive/negative QFT frequency bins to match rfft
    qft_probs = np.zeros(N // 2 + 1, dtype=np.float64)
    for bitstring, count in counts.items():
        idx = int(bitstring, 2)
        bin_idx = idx if idx <= N // 2 else N - idx
        qft_probs[bin_idx] += count / SHOTS
    qft_probs[0] = 0.0

    valid_idx = np.where(freqs_hz >= MIN_FREQ_HZ)[0]
    fft_peak_idx = valid_idx[np.argmax(fft_probs[valid_idx])]
    qft_peak_idx = valid_idx[np.argmax(qft_probs[valid_idx])]

    fft_f0, qft_f0 = freqs_hz[fft_peak_idx], freqs_hz[qft_peak_idx]
    fft_p_ms, qft_p_ms = 1000.0 / fft_f0, 1000.0 / qft_f0
    exact_qft_gates = N_QUBITS + (N_QUBITS * (N_QUBITS - 1)) // 2 + (N_QUBITS // 2)

    print("\n--- Results ---")
    print(f"Obs length : {N * eff_tsamp:.2f} s ({N:,} bins @ {eff_tsamp * 1e6:.0f} us)")
    print(f"Best DM    : {best_dm:.2f} pc/cm^3 (SNR: {best_snr:.1f})")
    print(f"FFT peak   : {fft_f0:.4f} Hz | P = {fft_p_ms:.4f} ms ({fft_time * 1000:.2f} ms)")
    print(f"QFT peak   : {qft_f0:.4f} Hz | P = {qft_p_ms:.4f} ms ({qft_time:.2f} s sim)")
    print(f"Delta f    : {abs(fft_f0 - qft_f0):.6f} Hz")
    print(f"QFT gates  : {exact_qft_gates} (17 H + 136 CP + 8 SWAP)\n")

    plot_qft_circuit(DEMO_QUBITS, N_QUBITS)
    plot_spectrum(freqs_hz, fft_probs, qft_probs, best_dm, fft_peak_idx, qft_peak_idx)
    plt.show()


if __name__ == "__main__":
    main()