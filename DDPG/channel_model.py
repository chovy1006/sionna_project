import numpy as np
import random
import Configurations as cfg



def pdp( pdp_type):

    Rayleigh = np.array([[0],[0]])
    EPedA = np.array([[0, -1.0, -2.0, -3.0, -8.0, -17.2, -20.8],                                                                #Delay(s)
                        [0, 30*10**-9, 70*10**-9, 90*10**-9, 110*10**-9, 190*10**-9, 410*10**-9]])                              #Average power(dB)
    EVehA = np.array([[0, -1.5, -1.4, -3.6, -0.6, -9.1, -7.0, -12.0, -16.9],                                                    #Delay(s)
                        [0, 30*10**-9, 150*10**-9, 310*10**-9, 370*10**-9, 710*10**-9, 1090*10**-9, 1730*10**-9, 2510*10**-9]]) #Average power(dB)
    ETU = np.array([[-1.0, -1.0, -1.0, 0.0, 0.0, 0.0, -3.0, -5.0, -7.0],                                                        #Delay(s)
                        [0, 50*10**-9, 120*10**-9, 200*10**-9, 230*10**-9, 500*10**-9, 1600*10**-9, 2300*10**-9, 5000*10**-9]]) #Average power(dB)
        

    switcher = {
        "Rayleigh" : Rayleigh,
        "EPedA": EPedA,
        "EVehA": EVehA,
        "ETU": ETU
    }
    # print(switcher.get(pdp_type,"Nothing"))

    return switcher.get(pdp_type,"Nothing")

def multipath( fd, pdp_dB):

    h = 0 + 0j

    for i in range(1,65):
        # alpha = 2 * np.pi * i / 64 + np.random.normal(loc = 0.0, scale = 1.0, size = None)
        alpha = 2 * np.pi * i / 64 + random.Random(cfg.seed_value).gauss(0, 1)
        theta = random.Random(cfg.seed_value).random() * 2 * np.pi

        h = h + sum(pdp_dB[1, :]/8*np.exp(1)**(1j*(2*np.pi*fd*np.cos(alpha)+theta)))
        h = np.linalg.norm(h)/64
        
    return h

def DistanceToSNR( d = 1, angle = 0, pdp_type = "Rayleigh"):
    d = np.array(d)

    nScPerSlot = 1
    fd = 0.1

    OperationFrequncy = 17000                                            #2500 MHz
    hb = 32                                                             #BS antenna height 32 m
    hr = 1.5                                                            #MS antenna height 1.5 m
    Nf = 9                                                           #MS noise figure 7 dB
    Psc = 5                                                  #power per sub-carrier dBm
    Nth = -174                                                          #thermal noise dBm/Hz
    BWslot = nScPerSlot * 10.94 * 1000                                  #slot bandwidth in Hz

    ####COST 231 Hata Model (suburban)####          
    f = OperationFrequncy                                                                                       #carrier frequency in MHz
    ahm = (1.1*np.log10(f)-0.7)*hr - (1.56*np.log10(f)-0.8)                                                 #MS antenna height correction factor
    C = 3                                                                                                       #0 dB:medium cities and suburban areas, 3dB: metropolitian areas
    L = 46.3 + 33.9*np.log10(f) - 13.82*np.log10(hb) - ahm + (44.9-6.55*np.log10(hb))*np.log10(d) + C   #path loss

    ####mobile station SNR####
    Pt = Psc + 10*np.log10(nScPerSlot)                                    #transmission

    antennaAnglePower = (-1.0) * min(12.0*(angle/70.0)*(angle/70.0),20)     
    Gt = 5 + antennaAnglePower
    Gr = -1                                                                 #receiver antenna gain
    N = Nth + 10*np.log10(BWslot)+Nf                                      #noise
    Pr = []

    for i in range(nScPerSlot):
        FD = multipath(fd, pdp(pdp_type))
        for j in range(len(d)):
            Pr.append(Pt + Gt + Gr - L[j] + FD)                                      #power
    Pr = np.array(Pr)
    SNR = Pr - N

    return SNR
'''
def toCQI(snr):
    cqi = 0
    if snr>=29:
        cqi = 15
    elif snr>=27.30:
        cqi = 14
    elif snr>=25.00:
        cqi = 13
    elif snr>=23.45:
        cqi = 12
    elif snr>=21.50:
        cqi = 11
    elif snr>=19.90:
        cqi = 10
    elif snr>=17.90:
        cqi = 9
    elif snr>=16.00:
        cqi = 8
    elif snr>=14.05:
        cqi = 7
    elif snr>=11.95:
        cqi = 6
    elif snr>=10.00:
        cqi = 5
    elif snr>=8.00:
        cqi = 4
    elif snr>=6.00:
        cqi = 3
    elif snr>=4.00:
        cqi = 2
    elif snr>=1.95:
        cqi = 1
    else:
        cqi = 0

    return cqi

def toMCS(CQI):
    
    switcher = {
        1 : 0,
        2: 0,
        3: 2,
        4: 5,
        5: 7,
        6: 9,
        7: 12,
        8: 14,
        9: 16,
        10: 20,
        11: 23,
        12: 25,
        13: 27,
        14: 28,
        15: 28
    }


    return switcher.get(CQI,0)
'''
def toMCS(SNR):
    SNR = np.array(SNR)
    mcs = 1.32 * SNR - 6.1049
    mcs = np.round(mcs)
    for i in range(len(mcs)):
        if(mcs[i] > 27):
            mcs[i] = 27
        elif(mcs[i] < 0):
            mcs[i] = 0

    return mcs
