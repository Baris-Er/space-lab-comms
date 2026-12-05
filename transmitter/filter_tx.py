import numpy as np
import matplotlib.pyplot as plt


def filter_tx(d, usf_filter, switch_graph):
    # upsampling by inserting zeros between symbols
    d_up = np.zeros(len(d) * usf_filter, dtype=complex)
    d_up[::usf_filter] = d

    # ideal low-pass filter in time domain (truncated sinc)
    span = 8
    n = np.arange(-span * usf_filter, span * usf_filter + 1)
    h = np.sinc(n / usf_filter)

    # full convolution so the edge symbols keep their tails
    x = np.convolve(d_up, h, mode='full')

    # normalize average power to 1
    p_avg = np.mean(np.abs(x) ** 2)
    x = x / np.sqrt(p_avg)

    if switch_graph == 1:
        plt.figure()
        plt.plot(np.real(x[:200]), color='orange', label='Real (I)')
        plt.plot(np.imag(x[:200]), color='green', linestyle='--', label='Imag (Q)')
        plt.title('Tx Filter Output')
        plt.xlabel('Samples')
        plt.ylabel('Amplitude')
        plt.grid(True)
        plt.legend()
        plt.show()

    return x