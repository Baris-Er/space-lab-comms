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
        tx_power        amplification factor at transmitter
        switch_mode     switch between 16-QAM (0) or 16-PSK (1) modulation
        switch_graph    switch graphical output off (0) or on (1) 
        n_bits          number of bits to be transmitted

    Returns: 
        BE              Number of incorrectly received bits with coding
        BEuc            Number of incorrectly received bits without coding            
    """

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
    x = filter_tx(d, usf_filter, switch_graph)
    y, snr = simulate_channel(x, tx_power, switch_graph)
    d_hat = filter_rx(y, dsf_filter, switch_graph)

    print(f"High SNR -> SNR: {snr:.2f} dB | Max symbol error: {np.max(np.abs(d - d_hat)):.4f}")

    # # 2) Visual check at ~10 dB SNR (tx_power = 52.2 dBm)
    # y_low, snr_low = simulate_channel(x, tx_power, switch_graph)
    # d_hat_low = filter_rx(y_low, dsf_filter, switch_graph)
    # print(f"10 dB check -> SNR: {snr_low:.2f} dB | Rx power: {np.mean(np.abs(d_hat_low)**2):.4f}")
    
    ############ Demodulation
    c_hat = detect_symbols(d_hat, switch_mod, switch_graph)

    ############ Channel Coding: Decoding
    b_hat = decode_hamming(c_hat, parity_check_matrix, switch_graph)

    ############ Digital Sink
    BE, BEuc = count_errors(b, b_hat, c, c_hat)

    return BE, BEuc
    

if __name__ == "__main__":

    # and simulation for different SNRs (generating BER vs. SNR plot)
    # Control the current mode using a global switch_graph_run parameter.

    # Globals    
    # switch_graph_run = 0    # Single SNR simulation 
    switch_graph_run = 1    # simulation for different SNRs (loop from -5 to 30 dB)
    # switch_mod = 0 #QAM
    switch_mod = 1 #PSK
    n_bits = 10080
    # n_bits = 16
    usf_filter = 8
    # tx_power = 142.2
    
    dsf_filter = 8


    if switch_graph_run == 0:
        # Single SNR simulation including plots of all blocks, but no BER curve
        # ~10 dB SNR (tx_power = 52.2 dBm)
        tx_power = 52.2
        switch_graph = 1
        print(f"Single SNR simulation for {tx_power} dBm ~ 10 dB SNR")
        
        BE, BEuc = main(tx_power, switch_mod, switch_graph, n_bits)

        print(f"Results for {tx_power} dB:")
        print(f" - Number of incorrectly received bits with coding: {BE}")
        print(f" - Number of incorrectly received bits without coding: {BEuc}")
    elif switch_graph_run == 1:
        # loop over SNRs from −5 dB to 30 dB in increments of 5 dB
        snr_range_db = np.arange(-5, 35, 5)
        ber_coded    = np.zeros(len(snr_range_db))
        ber_uncoded  = np.zeros(len(snr_range_db))
        switch_graph = 0        
        print(f"SNR Range from {snr_range_db[0]} dB to {snr_range_db[-1]} dB")

        for i, snr_val in enumerate(snr_range_db):
            BE, BEuc = main(snr_val, switch_mod, switch_graph, n_bits)

            ber_coded[i]  = BE  
            ber_uncoded[i] = BEuc

            print(f"SNR: {snr_val:2d} dB")
            print(f"BER with coding: {ber_coded[i]:.5e}")
            print(f"BER without coding: {ber_uncoded[i]:.5e}")

        # Plotting
        plt.figure(figsize=(8,6))

        plt.semilogy(
            snr_range_db,
            ber_uncoded,
            'r--o',
            linewidth = 1.8,
            markersize= 6,
            label="Uncoded transmission"
        )

        plt.semilogy(
            snr_range_db,
            ber_coded,
            'b-s',
            linewidth = 1.8,
            markersize= 6,
            label="Encoded transmission"
        )

        plt.title("BER vs. SNR")
        plt.xlabel("Reception SNR (dB)")
        plt.ylabel("Bit Error Rate")
        plt.grid(True, which="both", linestyle=":", alpha= 0.6)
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
