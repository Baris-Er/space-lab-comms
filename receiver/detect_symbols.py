import numpy as np
import math 
import matplotlib.pyplot as plt

def detect_symbols(d_hat, switch_mod, switch_graph):
    """
    API:
    Demodulation
    : This block facilitates threshold based estimation of the code bits for either 
    : 16-QAM (Quadrature Amplitude Modulation) or 16-PSK (Phase Shift Keying)

    c_hat = detect_symbols(d_hat, switch_mod, switch_graph);

    Arguments:
        d_hat           vector of filtered received symbols
        switch_mod      switch between 16-QAM and 16-PSK
        switch_graph    switch graphical output on or off

    Return:
        c_hat           vector of demodulated symbols    
    """
    # Inversed dictionaries:
    ## QAM 
    # fist two bits [b0 b1]
    dict_quadrant_inv = {
        (+1, +1): (0, 0),   #Q1
        (+1, -1): (1, 0),   #Q2
        (-1, -1): (1, 1),   #Q3
        (-1, +1): (0, 1)    #Q4
    }
    # last two bits [b2 b3]
    dict_amplitude_inv = {
        (1, 1): (0, 0),   
        (1, 3): (1, 0),   
        (3, 3): (1, 1),   
        (3, 1): (0, 1)   
    }

    ## PSK in radians
    # reference pltis, base angle [min lim range for the segment]
    dict_base = {
        (0, 0): np.pi*0,    #Q1: 0°   (+ symbol_angle )
        (1, 0): np.pi*2,    #Q2: 360° (- symbol_angle )
        (1, 1): np.pi,      #Q3: 180° (+ symbol_angle )
        (0, 1): np.pi       #Q4: 180° (- symbol_angle )
    }
    # offset within a quadrant [max lim range for each segment] 
    dict_symbol_offset_inv = {
        1: (0, 0),    #11.25°
        7: (1, 0),    #78.75°
        5: (1, 1),    #56.25°
        3: (0, 1)     #33.75°
    }

    b = []
    c_hat = []
    factor = 1.0 / np.sqrt(10)      # QAM: Average symbol power normalized to 1
    """
    Threshold: 
    thresh_qam = (idealAmp_1 + idealAmp_2) / 2 
               = ( 1/np.sqrt(10) + 3/np.sqrt(10) ) / 2 
               = 2/np.sqrt(10)
    """
    thresh_qam = 2.0 * factor        # Decision Threshold QAM (0.6325) 
    symbol_angle = np.pi/8           # 22.5° in arc

    for symbol in d_hat:
        # first separate the real and imaginary parts to get the quadrants
        if symbol.real >= 0:
            signI = +1
        else:
            signI = -1

        if symbol.imag >= 0:
            signQ = +1
        else:
            signQ = -1

        b0, b1 = dict_quadrant_inv[(signI, signQ)]

        # QAM
        if switch_mod == 0:
            # d_hat = (x + 1j * y) = (dI + 1j * dQ) = d
            # Then get the amplitude
            if abs(symbol.real) >= thresh_qam:
                valI = 3
            else:
                valI = 1
            
            if abs(symbol.imag) >= thresh_qam:
                valQ = 3
            else:
                valQ = 1

            b2, b3 = dict_amplitude_inv[(valI, valQ)]

            # for plotting purposes
            b_str = f'{b0}{b1}{b2}{b3}' 
            b.append(b_str)

            c_hat.extend([b0, b1, b2, b3])

        # PSK
        elif switch_mod == 1:
            theta_arcs = math.atan2(symbol.imag, symbol.real)
            theta = theta_arcs % (2 * np.pi)

            # from the quadrant the base angle
            base = dict_base[(b0, b1)]
                    
            # and here get the offset
            if (b0, b1) == [(0, 0)] or (b0, b1) == [(1, 1)]: 
                offset = abs(theta - base)
            else:
                offset = abs(base - theta)

            if offset <= symbol_angle:           # Range: [0-22.5] -> ideal at k=1
                k=1
            elif offset <= symbol_angle*2:       # Range: [22.5-45] -> ideal at k=3
                k=3
            elif offset <= symbol_angle*3:       # Range: [45-67.5] -> ideal at k=5
                k=5
            elif offset <= symbol_angle*4:       # Range: [67.5-90] -> ideal at k=7
                k=7
            else:
                print("Something went wrong")

            b2, b3 = dict_symbol_offset_inv[k]

            # for plotting purposes
            b_str = f'{b0}{b1}{b2}{b3}' 
            b.append(b_str)

            c_hat.extend([b0, b1, b2, b3])
        
        else:
            print("Erroneous input for switch_mod. Values accepted are 0 (16-QAM) or 1 (16-PSK).")

    
    c_hat = np.array(c_hat, dtype=int)

    if switch_graph == 1:
            
        plt.figure(figsize=(6, 6))
        plt.scatter( 
            d_hat.real,
            d_hat.imag,
            color='blue',
            marker='.',
            s=50, 
            zorder=3, 
            label='Received symbols',
        )
        
        plt.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.7) 
        plt.axvline(0, color='black', linestyle='--', linewidth=1, alpha=0.7) 

        if switch_mod == 0: 
            # additional separating lines to help visualize QAM
            mod_name = "16-QAM"
            thresh = 2.0 / np.sqrt(10) 
            plt.axhline( thresh, color='navy', linestyle=':', linewidth=1, alpha=0.5, label="Decision Thresholds") 
            plt.axhline(-thresh, color='navy', linestyle=':', linewidth=1, alpha=0.5) 
            plt.axvline( thresh, color='navy', linestyle=':', linewidth=1, alpha=0.5) 
            plt.axvline(-thresh, color='navy', linestyle=':', linewidth=1, alpha=0.5) 

        else: 
            # Circle to help visualize PSK 
            mod_name = "16-PSK"
            circle = plt.Circle( 
                (0, 0), 1.0, color='gray', fill=False, linestyle=':', alpha=0.5
            ) 
            plt.gca().add_patch(circle) 

            for n in range(16):
                angle_boundary = symbol_angle * n
                x_end = 1.15 * np.cos(angle_boundary)
                y_end = 1.15 * np.sin(angle_boundary)

                if n == 0:
                    plt.plot(
                        [0, x_end],
                        [0, y_end],
                        color='gray', 
                        linestyle=':',
                        alpha=0.5,
                        label='Decision boundaries'
                    )                
                else: 
                    plt.plot([0, x_end], [0, y_end], color='gray', linestyle=':', alpha=0.5)
            

        plt.axis('equal')
        plt.xlim(-1.4, 1.4) 
        plt.ylim(-1.4, 1.4)

        plt.title(f'{mod_name} Demodulation and decision boundaries')
        plt.xlabel('In-Phase (Real)') 
        plt.ylabel('Quadrature (Imaginary)') 
        plt.grid(True, linestyle='-', alpha=0.6) 

        plt.legend(loc='lower right')
        plt.show()
        
    return c_hat

## Debugging
# d_hat = np.array([-0.55557023+0.83146961j, 0.55557023+0.83146961j, 0.55557023-0.83146961j, 0.19509032+0.98078528j, -0.83146961-0.55557023j,    0.83146961+0.55557023j, -0.83146961+0.55557023j])
# switch_mod = 1
# switch_graph = 1
# c_hat = detect_symbols(d_hat, switch_mod, switch_graph)
