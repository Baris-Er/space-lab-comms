import numpy as np
import matplotlib.pyplot as plt

#Note: comments are for presenting the code 

def filter_tx(d, usf_filter, switch_graph):
    # zero-insertion upsampling (usf-1 zeros between symbols), complex for I/Q
    d_up = np.zeros(len(d) * usf_filter, dtype=complex)
    d_up[::usf_filter] = d

    # truncated sinc pulse: +/-8 symbols -> 2*8*8 + 1 = 129 taps
    # zeros fall on multiples of usf_filter -> zero ISI at symbol instants
    span = 8
    n = np.arange(-span * usf_filter, span * usf_filter + 1)
    h = np.sinc(n / usf_filter)

    # full conv keeps edge tails (+128 samples); trimmed back via 'valid' in rx
    x = np.convolve(d_up, h, mode='full')

    # unit avg power (E[|x|^2] = 1) -> divide amp by sqrt(p_avg) for channel budget
    p_avg = np.mean(np.abs(x) ** 2)
    x = x / np.sqrt(p_avg)

    if switch_graph == 1:
        # first 200 samples show initial 64-sample ramp-up + smooth I/Q waveforms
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