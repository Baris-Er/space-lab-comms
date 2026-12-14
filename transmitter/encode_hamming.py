# Hamming Code ensures error correction of single bit error
import numpy as np
import matplotlib.pyplot as plt

def encode_hamming(b, parity_check_matrix):
    """
    API: 
    Channel Coding from a parity check matrix
    : Restructuring of binary signal b with 4 bits of information + 3 bits to check errors 
    : = 7 bits of encoded information
    : use Generation matrix G = [I | p] to construct the codeword c

    c = encode_hamming(b, parity_check_matrix);
    
    Arguments:
        b: vector of information bits. This number needs to be a multiple of 16    
        parity_check_matrix: parity check matrix H of a [7,4] Hamming code
            
    Return:
        c: vector of encoded symbols
    """ 

    # First get the top 4 rows (4x3) from parity check matrix: 
    p = []
    for i in range(4):
        p.append(parity_check_matrix[i])
    p = np.array(p)

    # build G with an identity matrix (4x4) and p
    identity = np.identity(4)
    G = np.hstack([identity, p]) 

    # reshape vector b to multiply with G and get codewords
    # c = [u0 u1 u2 u3 p0 p1 p2]    
    # c = (b * G) % 2
    b_blocks = b.reshape(-1, 4)
    c_blocks = np.matmul(b_blocks, G) % 2

    # build 1D encoded codeword 
    c =[]
    for row in c_blocks:
        for bit in row: 
            c.append(bit) 
            
    c = np.array(c)

    return c


def get_parity_check_matrix():
    """"
    Helper function to get the parity check matrix H

    Parity check matrix H     
        H = [p, I]
        : 7x3 matrix 
        : fixed size to decode and encode each 4 bit block independently
        : p = 4x3 
        : I = 3x3 identity matrix 

    Generation matrix G
        G = [I | p]
        : 4x7 matrix
        : I = 4x4 identity matrix 
        : p = 4x3 

    """

    #fixed values
    p = np.array([ [1, 1, 0], 
                  [0, 1, 1], 
                  [1, 0, 1], 
                  [1, 1, 1] ])

    identity = np.identity(3)
    parity_check_matrix = np.vstack([p, identity])
    #generation_matrix = np.hstack([np.identity(4), p])

    # print("I:", identity.shape)             # I: (3, 3)
    # print("p:", p.shape)                    # p: (4, 3)
    # print("H:", parity_check_matrix.shape)  # H: (7, 3)
    # print("G:", generation_matrix.shape)    # G: (4, 7)
   
    return parity_check_matrix
