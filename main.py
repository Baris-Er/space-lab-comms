import numpy as np
import matplotlib.pyplot as plt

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


def main(tx_power, switch_mod, switch_graph, n_bits):
    """
    Main executes one iteration of the complete transmission chain

    Arguments:
        tx_power        transmit power in dBm
        switch_mod      switch between 16-QAM (0) or 16-PSK (1) modulation
        switch_graph    switch graphical output off (0) or on (1)
        n_bits          number of bits to be transmitted

    Returns:
        BE              Number of incorrectly received bits with coding
        BEuc            Number of incorrectly received bits without coding
        snr             Measured reception SNR in dB
    """

    ############ Digital Source
    b = generate_bits(n_bits)

    ############ Channel Coding: Encoding
    parity_check_matrix = get_parity_check_matrix()
    c = encode_hamming(b, parity_check_matrix)

    ############ Modulation
    d = map2symbols(c, switch_mod, switch_graph)

    ############ Filter & Channel
    x = filter_tx(d, usf_filter, switch_graph)
    y, snr = simulate_channel(x, tx_power, switch_graph)
    d_hat = filter_rx(y, dsf_filter, switch_graph)

    ############ Demodulation
    c_hat = detect_symbols(d_hat, switch_mod, switch_graph)

    ############ Channel Coding: Decoding
    b_hat = decode_hamming(c_hat, parity_check_matrix, switch_graph)

    ############ Digital Sink
    BE, BEuc = count_errors(b, b_hat, c, c_hat)

    return BE, BEuc, snr


if __name__ == "__main__":

    # Globals
    switch_graph_run = 0   # 0: single SNR with block plots, 1: BER vs SNR sweep
    switch_mod = 1          # 0: 16-QAM, 1: 16-PSK
    n_bits = 10080          # >= 10^4 and multiple of 16
    usf_filter = 8
    dsf_filter = 8

    # PL_dB (~129.59 dB) + N_dBm (~-87.39 dBm) = 42.195 dBm -> tx_power = target_SNR + 42.195
    tx_power_offset = 42.195
    n_coded_bits = (n_bits * 7) // 4

    if switch_graph_run == 0:
        # Single SNR simulation (~10 dB SNR -> tx_power = 52.2 dBm)
        tx_power = 52.2
        switch_graph = 1
        print(f"Single SNR simulation for {tx_power} dBm (~10 dB SNR)")

        BE, BEuc, snr = main(tx_power, switch_mod, switch_graph, n_bits)

        print(f"Results for SNR = {snr:.2f} dB (tx_power = {tx_power} dBm):")
        print(f" - Coded errors:   {BE} / {n_bits} (BER = {BE / n_bits:.5e})")
        print(f" - Uncoded errors: {BEuc} / {n_coded_bits} (BER = {BEuc / n_coded_bits:.5e})")

    elif switch_graph_run == 1:
        # Outer loop over receive SNRs from -5 dB to 30 dB in increments of 5 dB
        snr_range_db = np.arange(-5, 35, 5)
        snr_measured = np.zeros(len(snr_range_db))
        ber_coded    = np.zeros(len(snr_range_db))
        ber_uncoded  = np.zeros(len(snr_range_db))
        switch_graph = 0
        print(f"SNR Range from {snr_range_db[0]} dB to {snr_range_db[-1]} dB")

        for i, snr_val in enumerate(snr_range_db):
            tx_power = snr_val + tx_power_offset
            BE, BEuc, snr = main(tx_power, switch_mod, switch_graph, n_bits)

            snr_measured[i] = snr
            ber_coded[i]    = BE / n_bits
            ber_uncoded[i]  = BEuc / n_coded_bits

            print(f"Target SNR: {snr_val:2d} dB | Measured SNR: {snr:5.2f} dB | tx_power: {tx_power:.2f} dBm")
            print(f"  BER with coding:    {ber_coded[i]:.5e}")
            print(f"  BER without coding: {ber_uncoded[i]:.5e}")

        # Plotting
        mod_label = "16-QAM" if switch_mod == 0 else "16-PSK"
        plt.figure(figsize=(8, 6))

        plt.semilogy(
            snr_measured,
            ber_uncoded,
            'r--o',
            linewidth=1.8,
            markersize=6,
            label="Uncoded transmission"
        )

        plt.semilogy(
            snr_measured,
            ber_coded,
            'b-s',
            linewidth=1.8,
            markersize=6,
            label="Encoded transmission ([7,4] Hamming)"
        )

        plt.title(f"BER vs. SNR ({mod_label})")
        plt.xlabel("Reception SNR (dB)")
        plt.ylabel("Bit Error Rate")
        plt.grid(True, which="both", linestyle=":", alpha=0.6)
        plt.legend(loc="lower left", fontsize=10)
        plt.ylim(bottom=1e-5, top=1.0)
        plt.tight_layout()

        plt.savefig("BER_SNR.png", dpi=300)
        plt.show()

    else:
        print("Erroneous input for switch_graph_run. Try again")






# The following requirements have to be fulfilled:
# • Allow simulation of different receive SNRs (i.e., choose different transmit powers),
# using an outer loop over SNRs from −5 dB to 30 dB in increments of 5 dB.

# • Save the results in terms of average uncoded/coded bit error rate (BER) for different
# receive SNRs/transmit powers choices in a vector.

# • Simulate the BER for at least 10^4 bits per SNR.
# • Plot the BER for coded and uncoded transmission in the same figure. Use different
# colors or markers together with a legend to distinguish both curves.
# • Save the BER plot as an image (jpg or png) named BER_SNR and upload them
# together with your code to the correct StudIP folder.
