import numpy as np

def count_errors(b, b_hat, c, c_hat):
    """
    API: 
    Digital sink
    : Analysis of the errors due to transmission
    : Count the number of bit errors of the coded and uncoded bits for the current packet
    (: Counts incorrectly received bits with and without Hamming coding)

    [BE,BEuc] = count_errors(b, b_hat, c, c_hat);

    Arguments:
        b: vector of transmitted information bits
        b_hat: vector of estimated information bits
        c: vector of transmitted codebits
        c_hat: vector of estimated codebits

    Returns: 
        BE: Number of incorrectly received bits with coding
        (: number of bit error from encoded transmission)
        (-> compares the originally transmitted bit b with the decoded b_hat)
        (-> calculate the total number of erroneous bit in the current packet for encoded transmission)
        
        BEuc: Number of incorrectly received bits without coding
        (: number of bit error from not encoded transmission)
        (-> compares the encoded transmitted bit c with the demodulated c_hat without decoding the channel)
    """ 
                
    # if b != b_hat:
    #         BE = np.sum(b) 
    # not a counter because in that case i need the input of the previous BE or the counter would be restarted
    # if c != c_hat:
    #         BEuc = np.sum(c)

    # numpy sums the times that the vector b and b_hat are not equal
    BE = np.sum(b != b_hat) 
    BEuc = np.sum(c != c_hat)    
    
                      
    return BE, BEuc 

#print(count_errors(4, 5, 7,7))

