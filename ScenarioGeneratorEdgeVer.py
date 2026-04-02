import numpy as np
import math
import random
import csv
import json
import Configurations as cfg
import TimeGenerator as tg
import ShowProcess as sp
import pandas as pd 



traffic_type_ratio_new = np.load('./traffic_type_ratio.npy')
mean_new = np.load('./mean.npy')

def generate(scenario_num, mode):
    mcs_list = [
        'MCS_Sionna_BS1_UE50.csv',  
       'MCS_Sionna_BS2_UE50.csv',
       'MCS_Sionna_BS3_UE50.csv',
       'MCS_Sionna_BS4_UE50.csv'
        #'MCS_PPP_BS1_UE50.csv' ,
        #'MCS_PPP_BS2_UE50.csv',
        #'MCS_PPP_BS3_UE50.csv',
        #'MCS_PPP_BS4_UE50.csv',
        #'MCS_PPP_BS5_UE50.csv',
        #'MCS_PPP_BS6_UE50.csv',
        #'MCS_PPP_BS7_UE50.csv',
        #'MCS_PPP_BS8_UE50.csv',
    ]
    # mcs_list = [
    #     # 'MCS_PPP_BS1.csv',
    #     # 'MCS_PPP_BS2.csv',
    #     # 'MCS_PPP_BS3.csv',
    #     # 'MCS_PPP_BS4.csv',
    #     # 'MCS_PPP_BS5.csv',
    #     # 'MCS_PPP_BS6.csv',
    #     # 'MCS_PPP_BS7.csv',
    #     'MCS_PPP_BS1_UE50.csv',
    #     'MCS_PPP_BS2_UE50.csv',
    #     'MCS_PPP_BS3_UE50.csv',
    #     'MCS_PPP_BS4_UE50.csv',
    #     'MCS_PPP_BS5_UE50.csv',
    # ]
    
    mcs = []
    for bs in mcs_list:
        with open(bs, newline='') as mcs_file:  # 讀檔
            rows = csv.reader(mcs_file, delimiter=',')
            mcs_bs = []
            
            for row in rows:
                row[:] = [int(x) for x in row]
                mcs_bs.append(row)
        
        mcs.append(mcs_bs)

    print(np.shape(mcs))

    mean = mean_new[scenario_num - 1]
    lamda = 1 / mean
    now_ue_time = 0
    ue_access_time = []
    type_number = []


    traffic_ratio = traffic_type_ratio_new[scenario_num - 1]
    for i in range(cfg.TRAFFIC_TYPE_NUM):  # 做traffic type比例
        for _ in range(int(traffic_ratio[i])):
            type_number.append(i)

    traffic_ratio = traffic_type_ratio_new[scenario_num - 1]
    for i in range(cfg.TRAFFIC_TYPE_NUM):  # 做traffic type比例
        for _ in range(int(traffic_ratio[i])):
            type_number.append(i)

    while(now_ue_time < cfg.NUMEROLOGY[mode]['total_simulation']):
        now_ue_time += tg.get_arrival_time(lamda)
        ue_tti = math.ceil(now_ue_time)  # 無條件進位
        ue_access_time.append(ue_tti)
    # # fixed the ue amount
    # traffic_type_count = {i: 0 for i in range(cfg.TRAFFIC_TYPE_NUM)}
    # fixed_ue_count = 35
    # ue_counter = 0
    # while ue_counter < fixed_ue_count:
    #     traffic_type = random.choice(type_number)
    #     if traffic_type_count[traffic_type] < int(traffic_ratio[traffic_type] * fixed_ue_count):
    #         now_ue_time += tg.get_arrival_time(lamda)
    #         ue_tti = math.ceil(now_ue_time)  # 無條件進位
    #         if ue_tti < cfg.NUMEROLOGY[mode]['total_simulation']:
    #             ue_access_time.append(ue_tti)
    #             traffic_type_count[traffic_type] += 1
    #             ue_counter += 1

    # while(now_ue_time < cfg.NUMEROLOGY[mode]['total_simulation']):
    #     now_ue_time += tg.get_arrival_time(lamda)
    #     ue_tti = math.ceil(now_ue_time)  # 無條件進位
    #     ue_access_time.append(ue_tti)

    #ue_num = 0

    # group_list = np.array(pd.read_csv('group.csv'))
    data = []
    crowd = 1

    process_bar = sp.ShowProcess(
        cfg.NUMEROLOGY[mode]['total_simulation'], 'Make Scenario '+ str(scenario_num) +' success!')

    ue_counter = 0
    #print('tti = {}'.format(cfg.NUMEROLOGY[mode]['total_simulation']))
    for tti in range(cfg.NUMEROLOGY[mode]['total_simulation']):
        tti_data = []

        if(ue_access_time.count(tti) != 0):
            ue_index = ue_access_time.index(tti)
            ue_last = ue_access_time.index(tti) + ue_access_time.count(tti)
            #print('ue_index = {},ue_last= {},ue_access_time.count(tti)={}--------'.format(ue_index,ue_last,ue_access_time.count(tti)))
            for _ in range(ue_index, ue_last):
                traffic_type = random.choice(type_number)
                duration = random.choice(cfg.TRAFFIC[traffic_type]['duration'])
                arrival_time = tg.traffic_arrival_time(
                    tti, duration / 2, 1 / ( cfg.TRAFFIC[traffic_type]['mean_packet_arrival'] * cfg.NUMEROLOGY[mode]['slot_per_subframe']))
                
                # dictionary
                
                

                if traffic_type == 3:
                    # print('type3 traffic comeing')
                    number_of_type3 = random.randint(1,cfg.CROWD_NUM) #大部分都是有crowd的
                    ue_choose = random.randint(0,len(mcs[0])-1)
                    if number_of_type3 == 1:
                        crowd_index = -1
                    else:
                        crowd_index = crowd
                        
                    for _ in range(number_of_type3):
                        ue_counter+=1
                        tti_ue_data = {}
                        tti_ue_data['traffic'] = traffic_type
                        tti_ue_data['latency'] = cfg.TRAFFIC[traffic_type]['latency']
                        tti_ue_data['data_rate'] = cfg.TRAFFIC[traffic_type]['data_rate']
                        tti_ue_data['packet_size'] = cfg.TRAFFIC[traffic_type]['packet_size']
                        tti_ue_data['arrival_time'] = arrival_time
                        tti_ue_data['mean_arrival_period'] = cfg.TRAFFIC[traffic_type]['mean_packet_arrival'] * \
                            cfg.NUMEROLOGY[mode]['slot_per_subframe']
                        tti_ue_data['GBR'] = cfg.TRAFFIC[traffic_type]['gbr']
                        tti_ue_data['duration'] = duration
                        tti_ue_data['crowd'] = crowd_index
                        # print(type(crowd_index))
                        tti_ue_data['crowd_num'] = number_of_type3
                        ue_mcs = []
                        for  bs in range(cfg.DIMENSION):
                            if 27 in mcs[bs][ue_choose] or 26 in mcs[bs][ue_choose]:
                                current_ue_bs_mcs = (np.array(mcs[bs][ue_choose]))
                            elif 0 in mcs[bs][ue_choose] or 1 in mcs[bs][ue_choose]:
                                current_ue_bs_mcs = (np.array(mcs[bs][ue_choose]))
                            else:
                                current_ue_bs_mcs = (np.array(mcs[bs][ue_choose]))
                            ue_mcs.append(current_ue_bs_mcs)  # random choice mcs
                        tti_ue_data.update(mcs = np.array(ue_mcs)[:,:duration].tolist())
                        tti_data.append(tti_ue_data)
                    # print(tti_data)

                    crowd += 1
                else:
                    ue_counter+=1
                    tti_ue_data = {}
                    tti_ue_data['traffic'] = traffic_type
                    tti_ue_data['latency'] = cfg.TRAFFIC[traffic_type]['latency']
                    tti_ue_data['data_rate'] = cfg.TRAFFIC[traffic_type]['data_rate']
                    tti_ue_data['packet_size'] = cfg.TRAFFIC[traffic_type]['packet_size']
                    tti_ue_data['arrival_time'] = arrival_time
                    tti_ue_data['mean_arrival_period'] = cfg.TRAFFIC[traffic_type]['mean_packet_arrival'] * \
                        cfg.NUMEROLOGY[mode]['slot_per_subframe']
                    tti_ue_data['GBR'] = cfg.TRAFFIC[traffic_type]['gbr']
                    tti_ue_data['duration'] = duration
                    tti_ue_data['crowd'] =  -1
                    tti_ue_data['crowd_num'] = 1
                    ue_mcs = []
                    ue_choose = random.randint(0,len(mcs[0])-1)
                    for  bs in range(cfg.DIMENSION):
                        ue_mcs.append(mcs[bs][ue_choose])  # random choice mcs
                    
                    ue_mcs_t = np.array(ue_mcs)
                    tti_ue_data['mcs'] = ue_mcs_t[:,:duration].tolist()
                    tti_data.append(tti_ue_data)
                
                
   
        data.append(tti_data)
            

        process_bar.show_process()

    print(len(data))
    data_json = json.dumps(data, indent=4)
    # print(data_json)

    # cfg.written_to_file(cfg.FILE_PATH+'Scenario_'+str(cfg.NUMEROLOGY[mode]['total_simulation'])+'_'+str(scenario_num)+'.txt', data_json)
    cfg.written_to_file(cfg.FILE_PATH+'Test_Scenario_'+str(cfg.NUMEROLOGY[mode]['total_simulation'])+'_'+str(scenario_num)+'.txt', data_json)
    # fp = open(cfg.FILE_PATH+'Scenario'+str(scenario_num)+'.txt', 'w')
    # fp.write(data_json)
    # fp.close()
    fp = open('60000_total_UEs_num_in_system.txt', 'a')
    fp.write("\n")
    fp.write("##scenario {}## total_ue_num = {}\n".format(scenario_num,ue_counter))
    #print('scenario_num:{}_總共ue數量 = {}'.format(scenario_num,ue_counter))

if __name__ == "__main__":

    # generate_all = True # cancel
    generate_all = False
    mode = 'n1'
    generate_list = [
        1,2,3,4
    ]
    # generate_list = [ # cancel
    #     1,2,3,4,5,6
    # ]

    if(generate_all):
        for scenario_n in range(1):
            generate(scenario_n, mode)
    else:
        for gl in generate_list:
            generate(gl, mode)

    pass


