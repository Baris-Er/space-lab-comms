import numpy as np
import matplotlib.pyplot as plt


def filter_rx(y, dsf_filter, switch_graph):
    # matched filter: real & even sinc -> h*[-n] = h[n], same span=8 (129 taps) as tx
    span = 8
    n = np.arange(-span * dsf_filter, span * dsf_filter + 1)
    h = np.sinc(n / dsf_filter)

    # 'valid' trims the 128 edge samples from tx 'full' conv -> 0 timing offset
    # also rejects ~7/8 of wideband AWGN (~9 dB filtering gain)
    y_filt = np.convolve(y, h, mode='valid')

    # downsample at symbol instants (0, 8, 16, ...) where neighbor sincs cross zero
    d_hat = y_filt[::dsf_filter]

    # AGC: rescale by d_hat RMS so symbols have unit power; keep y_filt on same scale
    scale = np.sqrt(np.mean(np.abs(d_hat) ** 2))
    d_hat = d_hat / scale
    y_filt = y_filt / scale

    if switch_graph == 1:
        # 1) filtered I-branch + sampled symbol points (red dots hit 4 QAM levels)
        plt.figure()
        plt.plot(np.real(y_filt[:200]), color='orange', label='Filtered I')
        idx = np.arange(0, len(y_filt[:200]), dsf_filter)
        plt.plot(idx, np.real(y_filt[idx]), 'ro', markersize=4, label='Sampled')
        plt.title('Rx Filter Output')
        plt.xlabel('Samples')
        plt.ylabel('Amplitude')
        plt.grid(True)
        plt.legend()
        plt.show()

        # 2) eye diagram: 2*dsf+1 = 17 samples spans [-1, 1] sym periods (check opening at t=0)
        win = 2 * dsf_filter + 1
        t = np.linspace(-1, 1, win)

        plt.figure()
        plt.subplot(2, 1, 1)
        # cap at ~100 traces with low alpha so dense paths stand out from noise
        for i in range(0, len(y_filt) - win, dsf_filter):
            if i > 100 * dsf_filter:
                break
            plt.plot(t, np.real(y_filt[i:i + win]), color='orange', alpha=0.3)
        plt.title('Eye Pattern - Real (I)')
        plt.ylabel('Amplitude')
        plt.grid(True)

        plt.subplot(2, 1, 2)
        for i in range(0, len(y_filt) - win, dsf_filter):
            if i > 100 * dsf_filter:
                break
            plt.plot(t, np.imag(y_filt[i:i + win]), color='green', alpha=0.3)
        plt.title('Eye Pattern - Imag (Q)')
        plt.xlabel('Symbol period')
        plt.ylabel('Amplitude')
        plt.grid(True)

        plt.tight_layout()
        plt.show()

    return d_hat