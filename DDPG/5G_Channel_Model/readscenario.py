import math
import random
import numpy as np
import pandas as pd
import channel_model as ch

csv = [
        'csv1', 'csv2', 'csv3', 'csv4', 'csv5', 'csv6', 'csv7', 'csv8', 'csv9', 'csv10',
        'csv11', 'csv12', 'csv13', 'csv14', 'csv15', 'csv16', 'csv17', 'csv18', 'csv19', 'csv20',
        'csv21', 'csv22', 'csv23', 'csv24', 'csv25', 'csv26', 'csv27', 'csv28', 'csv29', 'csv30',
        'csv31', 'csv32', 'csv33', 'csv34', 'csv35', 'csv36', 'csv37' ,'csv38' ,'csv39', 'csv40',
        'csv41', 'csv42', 'csv43', 'csv44', 'csv45', 'csv46', 'csv47' ,'csv48' ,'csv49', 'csv50',
        'csv51', 'csv52', 'csv53', 'csv54', 'csv55', 'csv56', 'csv57' ,'csv58' ,'csv59', 'csv60',
        'csv61', 'csv62', 'csv63', 'csv64', 'csv65', 'csv66', 'csv67' ,'csv68' ,'csv69', 'csv70',
        'csv71', 'csv72', 'csv73', 'csv74', 'csv75', 'csv76', 'csv77' ,'csv78' ,'csv79', 'csv80',
        ]

user_file = [
        'User1.csv', 'User2.csv', 'User3.csv', 'User4.csv', 'User5.csv', 'User6.csv', 'User7.csv', 'User8.csv', 'User9.csv', 'User10.csv',
        'User11.csv', 'User12.csv', 'User13.csv', 'User14.csv', 'User15.csv', 'User16.csv', 'User17.csv', 'User18.csv', 'User19.csv', 'User20.csv',
        'User21.csv', 'User22.csv', 'User23.csv', 'User24.csv', 'User25.csv', 'User26.csv', 'User27.csv', 'User28.csv', 'User29.csv', 'User30.csv',
        'User31.csv', 'User32.csv', 'User33.csv', 'User34.csv', 'User35.csv', 'User36.csv', 'User37.csv' ,'User38.csv' ,'User39.csv', 'User40.csv',
        'User41.csv', 'User42.csv', 'User43.csv', 'User44.csv', 'User45.csv', 'User46.csv', 'User47.csv' ,'User48.csv' ,'User49.csv', 'User50.csv',
        'User51.csv', 'User52.csv', 'User53.csv', 'User54.csv', 'User55.csv', 'User56.csv', 'User57.csv' ,'User58.csv' ,'User59.csv', 'User60.csv',
        'User61.csv', 'User62.csv', 'User63.csv', 'User64.csv', 'User65.csv', 'User66.csv', 'User67.csv' ,'User68.csv' ,'User69.csv', 'User70.csv',
        'User71.csv', 'User72.csv', 'User73.csv', 'User74.csv', 'User75.csv', 'User76.csv', 'User77.csv' ,'User78.csv' ,'User79.csv', 'User80.csv',
        ]



mcs_file = [
            'MCS_PPP_BS1.csv',
            'MCS_PPP_BS2.csv',
            'MCS_PPP_BS3.csv',
            'MCS_PPP_BS4.csv',
            ]

mcs_datafram = [
                'mcs1',
                'mcs2',
                'mcs3',
                'mcs4',
                ]

def readscenario(num_user = 20, time_len=10):
    pdp_type = "Rayleigh"
    mcs = np.zeros((num_user, time_len, 4))
    u_l = list(np.zeros(num_user))
    group = np.zeros((num_user, time_len))
    group_number = np.zeros((num_user, time_len))
    max_group = 0
    for user in range(num_user):
        csv[user] = pd.read_csv(user_file[user])
        while (len(csv[user]) < time_len):
            # print(user)
            csvadd = csv[user].iloc[-1]
            csvadd.name = len(csv[user])
            csv[user] = csv[user].append(csvadd)
        for time in range(time_len):
            group[user][time] = csv[user]['Group'][time]
            group_number[int(csv[user]['Group'][time])][time] += 1
            max_group = max(max_group, csv[user]['Group'][time])
            

        
        # u_l[user] = {}
        # u_l[user]['dist1'] = np.sqrt((csv[user]['PosX'] - 30) ** 2 + (csv[user]['PosZ'] - 30) ** 2) / 1000
        # u_l[user]['dist2'] = np.sqrt((csv[user]['PosX'] - 30) ** 2 + (csv[user]['PosZ'] - 70) ** 2) / 1000
        # u_l[user]['dist3'] = np.sqrt((csv[user]['PosX'] - 70) ** 2 + (csv[user]['PosZ'] - 70) ** 2) / 1000
        # u_l[user]['dist4'] = np.sqrt((csv[user]['PosX'] - 70) ** 2 + (csv[user]['PosZ'] - 30) ** 2) / 1000

        # u_l[user]['angle1'] = 120 * np.random.uniform( 0, 1, time_len) - 60 + (18 * np.random.uniform( 0, 1) - 9)
        # u_l[user]['angle2'] = 120 * np.random.uniform( 0, 1, time_len) - 60 + (18 * np.random.uniform( 0, 1) - 9)
        # u_l[user]['angle3'] = 120 * np.random.uniform( 0, 1, time_len) - 60 + (18 * np.random.uniform( 0, 1) - 9)
        # u_l[user]['angle4'] = 120 * np.random.uniform( 0, 1, time_len) - 60 + (18 * np.random.uniform( 0, 1) - 9)

        # for time in range(time_len):
        #     # print(time)
        #     snr1 = ch.DistanceToSNR(d=u_l[user]['dist1'][time], pdp_type=pdp_type)
        #     print('d', u_l[user]['dist1'][time])
        #     snr2 = ch.DistanceToSNR(d=u_l[user]['dist2'][time], angle=u_l[user]['angle2'][time], pdp_type=pdp_type)
        #     snr3 = ch.DistanceToSNR(d=u_l[user]['dist3'][time], angle=u_l[user]['angle3'][time], pdp_type=pdp_type)
        #     snr4 = ch.DistanceToSNR(d=u_l[user]['dist4'][time], angle=u_l[user]['angle4'][time], pdp_type=pdp_type)
        #     print('snr', snr1)
        #     mcs[user, time, 0] = ch.toMCS(snr1)
        #     mcs[user, time, 1] = ch.toMCS(snr2)
        #     mcs[user, time, 2] = ch.toMCS(snr3)
        #     mcs[user, time, 3] = ch.toMCS(snr4)

    # print(group)
    # print(group_number)

    # print(u_l[0]['dist1'][0:10])
    # print(snr1)
    
    # for i in range(4):
    #     mcs_datafram[i] = pd.DataFrame(mcs[:, :, i])
    #     mcs_datafram[i] = mcs_datafram[i].astype(int)
    #     # print(mcs_datafram[i])
    #     mcs_datafram[i].to_csv(mcs_file[i], mode='w', header = False, index = False)

    if (max_group != 0):
        group_datafram = pd.DataFrame(group_number[1:int(max_group + 1), :])
        group_datafram.to_csv('group.csv', mode='w', header=False, index=False)

    group_datafram = pd.DataFrame(group)
    group_datafram.to_csv('group_user_time.csv', mode='w', header=False, index=False)
        
    

    return
            


if __name__ == "__main__":
    readscenario(num_user=70, time_len=500)

