import channel_model as ch
import math
import random
import numpy as np
import scenario as sce
import matplotlib.pyplot as plt
import csv
import ShowProcess as sp

def main():
    pdp_type = "Rayleigh"                                                                     
    s = sce.scenario(50)
    # s.M_sce()
    # s.normal_sce()
    # s.poison_point_process(270,2)
    # for i in [2, 3, 4, 5, 6]:
    s.hot_spot(5,50)
    dist = s.distance
    thetai = s.angle
    mcs = np.zeros((len(dist),5000))

    process_bar = sp.ShowProcess(len(dist)*5000, 'Make mcs success!')

    for i in range(len(dist)):
        for j in range(5000):
            angle = thetai[i] + (18 * np.random.uniform( 0, 1) - 9) 
            snr =  ch.DistanceToSNR( dist[i], angle, pdp_type)
            #mcs[i][j] = ch.toMCS(ch.toCQI(snr))
            mcs[i][j] = ch.toMCS(snr)
            process_bar.show_process()

    write_excel_file(mcs.astype(int))

    print(len(dist))
    #print(mcs[0:10])



    # plot_snr()

    return

def plot_snr():
    x = np.zeros(264)
    y = np.zeros(264)
  

    for i in range(0,264,1):
        dist1 = (i+36)/100.0
        x[i] = dist1 
        y[i] =  ch.DistanceToSNR( dist1, 60, 'Rayleigh')

    gy = y[[y>=11.95]]
    gx = x[0:len(gy)]
    oty = y[[y<11.95]]
    oy = oty[[oty>=6]]
    ox = x[len(gy):len(gy)+len(oy)]
    ry = y[[y<6]]
    rx = x[len(gy)+len(oy):]

    plt.plot(gx,gy,'g.',label='MCS 9~28')
    plt.plot(ox,oy,'C1.',label='MCS 2~8')
    plt.plot(rx,ry,'r.',label='MCS 0~1')
    plt.legend(loc='upper right')
    plt.xlabel('Distance(km)')
    plt.ylabel('SNR(dB)')
    plt.show()

    return

def write_excel_file( data):
    with open('MCS_PPP_BS5_UE50.csv', 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerows(data)

    return

if __name__ == '__main__':
    main()

