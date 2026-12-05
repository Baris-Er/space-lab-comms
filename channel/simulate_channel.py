import numpy as np
import matplotlib.pyplot as plt


def simulate_channel(x, tx_power, switch_graph):
    # GEO satellite channel parameters
    d = 36000e3
    f_c = 20e9
    c = 3e8
    G_a = 40.0
    G_b = 40.0
    T_N = 165.0
    B = 800e6
    k_B = 1.380649e-23

    # path loss in dB and linear scale (eq. 1)
    PL_dB = 20 * np.log10((4 * np.pi * d * f_c) / c) - (G_a + G_b)
    PL_lin = 10 ** (PL_dB / 10)

    # tx amplification (dBm -> Watt) and path loss on amplitude
    P_tx = 10 ** ((tx_power - 30) / 10)
    y_sig = x * np.sqrt(P_tx / PL_lin)

    # complex AWGN with total power N = k_B * T_N * B
    N = k_B * T_N * B
    sigma = np.sqrt(N / 2)
    noise = sigma * (np.random.randn(len(x)) + 1j * np.random.randn(len(x)))

    # rx amplifier gain is 1
    y = y_sig + noise

    # receive SNR in dB
    P_rx = np.mean(np.abs(y_sig) ** 2)
    SNR = 10 * np.log10(P_rx / N)

    if switch_graph == 1:
        plt.figure()
        plt.plot(np.real(y[:200]), color='orange', alpha=0.8, label='Received y (I)')
        plt.plot(np.real(y_sig[:200]), color='black', linestyle='--', label='Signal without noise (I)')
        plt.title(f'Channel Output (SNR = {SNR:.1f} dB)')
        plt.xlabel('Samples')
        plt.ylabel('Amplitude')
        plt.grid(True)
        plt.legend()
        plt.show()

    return y, SNR