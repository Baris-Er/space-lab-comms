import numpy as np
import matplotlib.pyplot as plt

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
    switch_graph = 0


    if (n_bits % 16) == 0:
        b = np.random.randint(0, 2, size=(n_bits))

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


    else:
        print("Error: n_bits needs to be a multiple of 16")
        b = None
    return b




## Debugging:
# n_bits = 16
# print(generate_bits(n_bits))