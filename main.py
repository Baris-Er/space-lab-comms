import numpy as np

from transmitter import (
    generate_bits,
    encode_hamming,
    get_parity_check_matrix,
    map2symbols,
    filter_tx,
)
from channel import simulate_channel
from receiver import (
    count_errors,
    decode_hamming,
    detect_symbols,
    filter_rx,
)

def main():
    BE = 0
    BEuc = 0

    ############ Digital Source
    b = generate_bits(n_bits)

    ############ Channel Coding: Encoding 
    parity_check_matrix = get_parity_check_matrix()
    c = encode_hamming(b, parity_check_matrix)

    ############ Modulation
    d = map2symbols(c, switch_mod, switch_graph)

    ############ Filter
    # # fake normalized 16-QAM symbols
    # np.random.seed(42)
    # levels = np.array([-3, -1, 1, 3]) / np.sqrt(10)

    # d = np.random.choice(levels, size=700) + 1j * np.random.choice(levels, size=700)
    # d = d / np.sqrt(np.mean(np.abs(d) ** 2))

    # 1) 100 dB SNR check (PL_dB + N_dBm = 42.195 dBm -> 142.2 dBm gives ~100 dB SNR)
    x = filter_tx(d, usf_filter, switch_graph=0)
    y, snr = simulate_channel(x, tx_power, switch_graph=0)
    d_hat = filter_rx(y, dsf_filter, switch_graph=0)

    print(f"High SNR -> SNR: {snr:.2f} dB | Max symbol error: {np.max(np.abs(d - d_hat)):.4f}")

    # 2) Visual check at ~10 dB SNR (tx_power = 52.2 dBm)
    y_low, snr_low = simulate_channel(x, tx_power=52.2, switch_graph=0)
    d_hat_low = filter_rx(y_low, dsf_filter, switch_graph=0)
    print(f"10 dB check -> SNR: {snr_low:.2f} dB | Rx power: {np.mean(np.abs(d_hat_low)**2):.4f}")
    
    ############ Demodulation
    c_hat = detect_symbols(d_hat, switch_mod, switch_graph=0)

    ############ Channel Coding: Decoding
    b_hat = decode_hamming(c, parity_check_matrix, switch_graph=0)

    ############ Digital Sink
    BE, BEuc = count_errors(b, b_hat, c, c_hat)
    

if __name__ == "__main__":
    
    switch_graph = 1
    n_bits = 16000
    switch_mod = 0 #QAM
    # switch_mod = 1 #PSK

    usf_filter = 8
    tx_power = 142.2
    dsf_filter = 8

    main()


# The following requirements have to be fulfilled:
# • Allow simulation of different receive SNRs (i.e., choose different transmit powers),
# using an outer loop over SNRs from −5 dB to 30 dB in increments of 5 dB.
# • Your main script should be switchable between single SNR simulation (generating
# plots of all blocks, but no BER curve) and simulation for different SNRs (generating
# BER vs. SNR plot). Control the current mode using a global switch_graph_run
# parameter.
# • Save the results in terms of average uncoded/coded bit error rate (BER) for different
# receive SNRs/transmit powers choices in a vector.
# • Simulate the BER for at least 104 bits per SNR.
# • Plot the BER for coded and uncoded transmission in the same figure. Use different
# colors or markers together with a legend to distinguish both curves.
# • Save the BER plot as an image (jpg or png) named BER_SNR and upload them
# together with your code to the correct StudIP folder.
