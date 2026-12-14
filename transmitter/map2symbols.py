import numpy as np
import math 
import matplotlib.pyplot as plt

def map2symbols(c, switch_mod, switch_graph):
    """
    API:
    Modulation of the encoded bit sequence to either
    16-QAM (Quadrature Amplitude Modulation) or 16-PSK (Phase Shift Keying)

    d = map2symbols(c, switch_mod, switch_graph);

    Arguments:
        c: vector of coded symbols
        switch_mod: switch between 16-QAM and 16-PSK
        switch_graph: switch graphical output on or off

    Return:
        d: vector of modulated symbols
    """

    ## QAM
    # fist two bits [b0 b1]
    dict_quadrant = {
        (0, 0): (+1, +1),   #Q1
        (1, 0): (+1, -1),   #Q2
        (1, 1): (-1, -1),   #Q3
        (0, 1): (-1, +1),   #Q4
    }
    # last two bits [b2 b3]
    dict_amplitude = {
        (0, 0): (1, 1),   
        (1, 0): (1, 3),   
        (1, 1): (3, 3),   
        (0, 1): (3, 1),   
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
    symbol_angle = np.pi/16
    dict_symbol_angle = {
        (0, 0): symbol_angle * 1,    #11.25°
        (1, 0): symbol_angle * 7,    #78.75°
        (1, 1): symbol_angle * 5,    #56.25°
        (0, 1): symbol_angle * 3     #33.75°
    }


    b = []
    d = []
    theta = 0

    # Divide 1D Vector in 4 bit blocks and modulate according to mod
    for bit in range(0, len(c), 4):
        b0 = c[bit]
        b1 = c[bit +1]
        b2 = c[bit +2]
        b3 = c[bit +3]

        b_str = f'{int(b0)}{int(b1)}{int(b2)}{int(b3)}'
        b.append(b_str)

        # Signal Space Constellations and Bit-to-Symbol-Mapping (Gray-Coding)
        if switch_mod == 0:
            """
            16-QAM
            b = [b0 b1 b2 b3]
            b0, b1 -> dI (real valued data)
            b2, b3 -> dQ (complex valued data)

            Average symbol power normalized to 1 according to:
                E[|d|²] = (4 * (1² + 1²) + 8 * (1² + 3²) + 4 (3² + 3²)) / 16
                E[|d|²] = (4 * 2 + 8 * 10 + 4 * 18) / 16 = 10  (energy per symbol)
                E[|d|] = np.sqrt(10) 
                factor = 1.0 / np.sqrt(10)
            """
            factor = 1.0 / np.sqrt(10)

            signI, signQ = dict_quadrant[(b0, b1)]          # sign depending on the quadrant
            valueI, valueQ = dict_amplitude[(b2, b3)]       # amplitude based on magnitude from origin

            dI = signI * valueI * factor
            dQ = signQ * valueQ * factor
            d.append(dI + 1j * dQ)
 
        elif switch_mod == 1:
            """
            16-PSK
            d = |d| * e^1j*theta = 1 * e^1jtheta = cos(theta) + 1j * sin(theta)           
            Circle is divided in 16 segments, one for each symbol
            -> 360° / 16 = 22.5° per segment    
            ideal symbol is in the middle of the segment      
            """
            # depending on the base angle, we add or substract the relative angle for each symbol within a quadrant
            if (b0, b1) == (0, 0) or (b0, b1) == (1, 1): 
                theta = dict_base[(b0, b1)] + dict_symbol_angle[(b2, b3)]
            else:
                theta = dict_base[(b0, b1)] - dict_symbol_angle[(b2, b3)]

            #d.append([math.e**(1j*theta)])
            d.append(math.cos(theta) + 1j * math.sin(theta))

        else:
            print("Erroneous input for switch_mod. Values accepted are 0 (16-QAM) or 1 (16-PSK).")

    d = np.array(d)

    ## Plotting 
    if switch_graph == 1:
        # Plot to visualize the modulated symbols of one block
        plt.figure(figsize=(6, 6))
        plt.scatter( 
            d.real,
            d.imag,
            color='blue',
            marker='.',
            s=50, 
            zorder=3, 
            label='Modulated symbols',
        )

        # Avoid superpositioning of text in identical points
        annotated_points = set() 
        for sym, b_text in zip(d, b): 
            point_key = (round(sym.real, 4), round(sym.imag, 4)) 
            
            if point_key not in annotated_points: 
                annotated_points.add(point_key) 

                # Compossed label
                re_str = f'{sym.real:+.2f}' 
                im_str = f'{sym.imag:+.2f}j' 
                label_text = f'b: {b_text}\nd: {re_str}{im_str}' 

                # Escribir el texto al lado de cada punto azul 
                plt.annotate( 
                    label_text, 
                    xy=(sym.real, sym.imag), 
                    xytext=(6, 6), 
                    textcoords='offset points', 
                    fontsize=7.5, 
                    bbox=dict( 
                        boxstyle='round,pad=0.3', fc='lightgray', alpha=0.85, ec='gray' 
                    ), 
                    zorder=4,
                ) 
                
        plt.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.7) 
        plt.axvline(0, color='black', linestyle='--', linewidth=1, alpha=0.7) 
        
        if switch_mod == 0: 
            # additional separating lines to help visualize QAM
            thresh = 2.0 / np.sqrt(10) 
            plt.axhline(thresh, color='navy', linestyle=':', alpha=0.5, label="Decision Thresholds") 
            plt.axhline(-thresh, color='navy', linestyle=':', alpha=0.5) 
            plt.axvline(thresh, color='navy', linestyle=':', alpha=0.5) 
            plt.axvline(-thresh, color='navy', linestyle=':', alpha=0.5) 
            plt.title('16-QAM Signal Space Constellation') 

        else: 
            # Circle to help visualize PSK 
            circle = plt.Circle( 
                (0, 0), 1.0, color='gray', fill=False, linestyle=':', alpha=0.5
            ) 
            plt.gca().add_patch(circle) 
            plt.title('16-PSK Signal Space Constellation')

            symbol_angle = np.pi/8 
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
        
        plt.xlabel('In-Phase (Real)') 
        plt.ylabel('Quadrature (Imaginary)') 
        plt.grid(True, linestyle='-', alpha=0.6) 
                
        plt.legend(loc='lower right')
        plt.show()

    return d
