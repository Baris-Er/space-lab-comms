import numpy as np
import matplotlib.pyplot as plt

# Note: comments are for presenting the code

def filter_tx(d, usf_filter, switch_graph):
    # zero-insertion upsampling (usf-1 zeros between symbols), complex for I/Q
    d_up = np.zeros(len(d) * usf_filter, dtype=complex)
    d_up[::usf_filter] = d

    # truncated sinc pulse: +/-64 symbols -> 2*64*8 + 1 = 1025 taps (keeps ISI negligible)
    # zeros fall on multiples of usf_filter -> zero ISI at symbol instants
    span = 64
    n = np.arange(-span * usf_filter, span * usf_filter + 1)
    h = np.sinc(n / usf_filter)

    # full conv keeps edge tails (+1024 samples); trimmed back via 'valid' in rx
    x = np.convolve(d_up, h, mode='full')

    # unit avg power (E[|x|^2] = 1) -> divide amp by sqrt(p_avg) for channel budget
    p_avg = np.mean(np.abs(x) ** 2)
    x = x / np.sqrt(p_avg)

    if switch_graph == 1:
        # skip the 512-sample leading tail so the plot shows active I/Q waveforms
        start = span * usf_filter
        plt.figure()
        plt.plot(np.real(x[start:start + 200]), color='orange', label='Real (I)')
        plt.plot(np.imag(x[start:start + 200]), color='green', linestyle='--', label='Imag (Q)')
        plt.title('Tx Filter Output')
        plt.xlabel('Samples')
        plt.ylabel('Amplitude')
        plt.grid(True)
        plt.legend()
        plt.show()

    return x