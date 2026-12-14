# Hamming Code ensures error correction of single bit error
import numpy as np
import matplotlib.pyplot as plt

def decode_hamming(c_hat, parity_check_matrix, switch_graph):
    """
    API: 
    Channel Decoding of a [7,4] Hamming code
    : Correct errors in the estimated code words of the [7,4] Hamming block code by syndrome decoding
    *syndrome decoding is minimum distance decoding using a reduced lookup table
    : syndrome s = [s0 s1 s2] 
    * The syndrome of the received z = x + e is defined to be
      Hz = H(x+e) = Hx + He = 0 + He = He = s
      For any vector x of the ambient vector space, s = Hx is called the syndrome of x.
      The vector x is a codeword 'c' if and only if s = 0. S depends only on the error vector e

    b_hat = decode_hamming(c_hat, parity_check_matrix, switch_graph);

    Arguments:
        c_hat: vector of estimated codebits
        parity_check_matrix: parity check matrix H of a [7,4] Hamming code
        switch_graph: switch graphical output on or of

    Returns: 
        b_hat: vector of decoded codebits (information word vector b)

    """

    # First reshape the received 1D vector into blocks of 7 bits (m x 7)
    c_blocks = c_hat.reshape(-1, 7).copy()

    # solve for s = He, with H = parity check matix
    # (m x 7) (7 x 3) = (m x 3)
    s = np.matmul(c_blocks, parity_check_matrix) % 2

    # save info for plot
    corrected_info = []

    # Loop through each row of the syndrome to detect and correct a match in the parity_check_matrix
    for i in range(0, len(s)):
        s_row = s[i]                 # 3-bit syndrome for row i

        # correct only if an error actually exists : [0 0 0] = no error 
        if np.any(s_row != 0):  

            # look for the index of the row that matches the parity check matrix         
            #error_bit = (parity_check_matrix == s_row).all(axis=1).nonzero()
            error_bit = np.flatnonzero((parity_check_matrix == s_row).all(axis=1))
            
            if len(error_bit) > 0: 
                # save more info before flippping the bit
                error_bit = error_bit[0]
                block = c_blocks[i].copy()

                # Flip error bit ( 1 - 0 = 1; 1 - 1 = 0)
                c_blocks[i, error_bit] = 1 - c_blocks[i, error_bit]

                # Add info after correcting the block
                corrected_info.append({ 'original': block,
                                        'corrected': c_blocks[i].copy(),
                                        'error_bit': error_bit})

    b_hat = []
    # save the first 4 bits (information word u) from each packet
    for codeword in c_blocks:
        for bit in range(4):
            b_hat.append(codeword[bit])
    b_hat = np.array(b_hat)


    if switch_graph == 1:
        # create a figure of an exemplary code word indicating corrected errors
        x = np.arange(7)
        if corrected_info:
            info = corrected_info[0]
            orig = info['original']
            corr = info['corrected']
            e    = info['error_bit']
            title = "Exemplary block with corrected Bit"    
        else:
            orig = c_hat.reshape(-1, 7)[0]
            corr = c_blocks[0] 
            e    = None
            title = "No errors detected"
        
        plt.step(x, orig, where='mid', color='blue', label='Received')      
                
        if e is not None:
            plt.axvline(e, color='orange', ls=':', label=f'Error in bit {e+1}')
            plt.step(x, corr, where='mid', color='green', ls='--', label='Corrected')
            
        
        plt.title(title)
        plt.xticks(x, ['u0', 'u1', 'u2', 'u3', 'p0', 'p1', 'p2'])
        plt.yticks([0, 1])

        plt.xlabel('Bits in the exemplary block') 
        plt.ylabel('Logical value') 
        plt.grid(color='0.9')
        plt.legend(loc='right')
        plt.show()

    return b_hat

# ## Debugging:
# b = np.array([0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1])
# #print("b", b)

# h = get_parity_check_matrix()
# #print("H: ", h)

# c = encode_hamming(b, h)
# y = encode_hamming(b, h)
# #print("y:", y)

# #c = np.array([0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1])
# y= np.array([0, 0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1])
# b_hat = decode_hamming(y, h, 1)
# # print("b_hat:",np.array(b_hat))

