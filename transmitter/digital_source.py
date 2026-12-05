import numpy as np
#from numpy import random
def generate_bits(n_bits):
    """
    API: 
    Digital source providing a given number n_bits of uniformly distributed bits
    *digital source of uniformly distributed bits
    *uniformly means that the probabilities of getting a 0 or a 1 are the same

    b = generate_bits(n_bits)

    Parameters: 
        n_bits: indicates the number of bits to provide. This number needs to be a multiple of 16
            
    Returns:
        b: vector of generated bits with length n_bits 
    
    
    """
    if (n_bits % 16) == 0:
        b = np.random.randint(0, 2, size=(n_bits))
    else:
        print("Error: n_bits needs to be a multiple of 16")
        b= None
    return b

## Debugging:
# n_bits = 16
# print(generate_bits(n_bits))