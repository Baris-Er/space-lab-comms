import numpy as np
import matplotlib.pyplot as plt


def simulate_channel(x, tx_power, switch_graph):
    # GEO downlink params (36,000 km, 20 GHz Ka-band, 40 dBi antennas, 800 MHz BW)
    d = 36000e3
    f_c = 20e9
    c = 3e8
    G_a = 40.0
    G_b = 40.0
    T_N = 165.0
    B = 800e6
    k_B = 1.380649e-23

    # net path loss: FSPL (~209.6 dB) minus antenna gains (80 dB) -> ~129.6 dB
    PL_dB = 20 * np.log10((4 * np.pi * d * f_c) / c) - (G_a + G_b)
    PL_lin = 10 ** (PL_dB / 10)

    # dBm -> Watt (-30 dB); scale amplitude by sqrt since x has unit avg power
    P_tx = 10 ** ((tx_power - 30) / 10)
    y_sig = x * np.sqrt(P_tx / PL_lin)

    # thermal noise N = k_B*T_N*B (~1.82e-12 W); split N/2 per I & Q so E[|n|^2] = N
    N = k_B * T_N * B
    sigma = np.sqrt(N / 2)
    noise = sigma * (np.random.randn(len(x)) + 1j * np.random.randn(len(x)))

    # flat LoS AWGN channel, unity rx gain -> vector length stays len(x)
    y = y_sig + noise

    # wideband per-sample SNR in dB using noiseless signal power vs theoretical N
    P_rx = np.mean(np.abs(y_sig) ** 2)
    SNR = 10 * np.log10(P_rx / N)

    if switch_graph == 1:
        # plot 200 samples from the middle to avoid filter edge tails (amp ~1e-6)
        mid = max(0, len(y) // 2 - 100)
        plt.figure()
        plt.plot(np.real(y[mid:mid + 200]), color='orange', alpha=0.8, label='Received y (I)')
        plt.plot(np.real(y_sig[mid:mid + 200]), color='black', linestyle='--', label='Signal without noise (I)')
        plt.title(f'Channel Output (SNR = {SNR:.1f} dB)')
        plt.xlabel('Samples')
        plt.ylabel('Amplitude')
        plt.grid(True)
        plt.legend()
        plt.show()

    return y, SNR