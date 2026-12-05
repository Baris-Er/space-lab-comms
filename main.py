import numpy as np
from transmitter.filter_tx import filter_tx
from channel.simulate_channel import simulate_channel
from receiver.filter_rx import filter_rx

# fake normalized 16-QAM symbols
np.random.seed(42)
levels = np.array([-3, -1, 1, 3]) / np.sqrt(10)
d = np.random.choice(levels, size=700) + 1j * np.random.choice(levels, size=700)
d = d / np.sqrt(np.mean(np.abs(d) ** 2))

# 1) 100 dB SNR check (PL_dB + N_dBm = 42.195 dBm -> 142.2 dBm gives ~100 dB SNR)
x = filter_tx(d, usf_filter=8, switch_graph=0)
y, snr = simulate_channel(x, tx_power=142.2, switch_graph=0)
d_hat = filter_rx(y, dsf_filter=8, switch_graph=0)

print(f"High SNR -> SNR: {snr:.2f} dB | Max symbol error: {np.max(np.abs(d - d_hat)):.4f}")

# 2) Visual check at ~10 dB SNR (tx_power = 52.2 dBm)
y_low, snr_low = simulate_channel(x, tx_power=52.2, switch_graph=1)
d_hat_low = filter_rx(y_low, dsf_filter=8, switch_graph=1)
print(f"10 dB check -> SNR: {snr_low:.2f} dB | Rx power: {np.mean(np.abs(d_hat_low)**2):.4f}")