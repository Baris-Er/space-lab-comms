import numpy as np
import matplotlib.pyplot as plt

import transmitter.digital_source as src

from transmitter.filter_tx import filter_tx
from transmitter.encode_hamming import encode_hamming, get_parity_check_matrix
from channel.simulate_channel import simulate_channel
import receiver.digital_sink as snk
from receiver.decode_hamming import decode_hamming
from receiver.filter_rx import filter_rx

def main():
    
    switch_graph = 0
    n_bits = 16
    usf_filter = 8
    tx_power = 142.2
    dsf_filter = 8
    
    BE = 0
    BEuc = 0

    ############ Digital Source
    b =  src.generate_bits(n_bits)

    ############ Channel Coding: Encoding 
    parity_check_matrix = get_parity_check_matrix()
    #c = encode_hamming(b, parity_check_matrix)
    #print(c)

    #Debugging with n_bits = 16
    c_orig  = np.array([0, 1, 1, 1, 0, 0, 1,   1, 0, 1, 1, 1, 0, 0,   1, 0, 0, 0, 1, 1, 0,    0, 0, 1, 0, 1, 0, 1])
    c       = np.array([0, 1, 1, 1, 0, 0, 1,   1, 0, 0, 1, 1, 0, 0,   1, 0, 0, 0, 1, 1, 0,    0, 0, 1, 0, 1, 0, 1])

    ############ Filter
    # fake normalized 16-QAM symbols
    np.random.seed(42)
    levels = np.array([-3, -1, 1, 3]) / np.sqrt(10)
    d = np.random.choice(levels, size=700) + 1j * np.random.choice(levels, size=700)
    d = d / np.sqrt(np.mean(np.abs(d) ** 2))

    # 1) 100 dB SNR check (PL_dB + N_dBm = 42.195 dBm -> 142.2 dBm gives ~100 dB SNR)
    x = filter_tx(d, usf_filter, switch_graph)
    y, snr = simulate_channel(x, tx_power, switch_graph)
    d_hat = filter_rx(y, dsf_filter, switch_graph)

    print(f"High SNR -> SNR: {snr:.2f} dB | Max symbol error: {np.max(np.abs(d - d_hat)):.4f}")

    # 2) Visual check at ~10 dB SNR (tx_power = 52.2 dBm)
    y_low, snr_low = simulate_channel(x, tx_power=52.2, switch_graph=1)
    d_hat_low = filter_rx(y_low, dsf_filter, switch_graph=1)
    print(f"10 dB check -> SNR: {snr_low:.2f} dB | Rx power: {np.mean(np.abs(d_hat_low)**2):.4f}")


    ## Channel Coding: Decoding
    b_hat = decode_hamming(c, parity_check_matrix, switch_graph)

    #debugging:
    c_hat = encode_hamming(b, parity_check_matrix)

    ## Digital Sink
    BE, BEuc = snk.count_errors(b, b_hat, c, c_hat)

    ## Graphical output
    if switch_graph == 1:

        # Plot to visualize the digital source:
        plt.figure(figsize=(10, 3)) 
        # where: whether the step change happens before, after, or at the midpoint of the x-coordinate
        plt.step(range(len(b)), b, where='mid', color='blue') 
        plt.grid(color='0.9')

        plt.ylim(-0.2, 1.2) 
        plt.yticks([0, 1]) 
        
        plt.xlabel('Bits') 
        plt.ylabel('Logical value') 
        plt.title('Digital source') 
        plt.show()
    

if __name__ == "__main__":
    main()

    
# # Debugging for errors:
# errores = np.where(b != b_hat)[0] 
# plt.plot(errores, b_hat[errores], 'ro', markersize=8, label='Error detectado')
# plt.legend() 
# plt.show()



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
