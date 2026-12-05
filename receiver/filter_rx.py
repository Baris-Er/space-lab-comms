import numpy as np
import matplotlib.pyplot as plt


def filter_rx(y, dsf_filter, switch_graph):
    # matching ideal low-pass filter (same span as filter_tx)
    span = 8
    n = np.arange(-span * dsf_filter, span * dsf_filter + 1)
    h = np.sinc(n / dsf_filter)

    # valid convolution removes the edge tails from Tx
    y_filt = np.convolve(y, h, mode='valid')

    # downsample back to symbol rate
    d_hat = y_filt[::dsf_filter]

    # normalize power back to 1
    scale = np.sqrt(np.mean(np.abs(d_hat) ** 2))
    d_hat = d_hat / scale
    y_filt = y_filt / scale

    if switch_graph == 1:
        # 1) filtered signal output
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

        # 2) eye pattern (2 symbol periods)
        win = 2 * dsf_filter + 1
        t = np.linspace(-1, 1, win)

        plt.figure()
        plt.subplot(2, 1, 1)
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