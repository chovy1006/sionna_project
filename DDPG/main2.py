"""
Plug a RL method to the framework, this method can be discrete or continuous.
This script is based on a continuous action RL. If you want to change to discrete RL like DQN,
please change the env.py and rl.py correspondingly.
"""
import os
import torch
import Configurations as cfg
import numpy as np
import time
import gc
import random
import pandas as pd

from env2 import RRMEnv
from Attention_DDPG_ori_local import DDPG # from DDPG import DDPG # from DDPG_ori import DDPG # from DDPG_ori_local import DDPG
from META_ori_local import Meta_DDPG # from Meta import Meta_DDPG # from Meta2 import DDPG # from Meta_softmax import Meta_DDPG # from Meta2_softmax import DDPG
from policy_gradient import PolicyGradient
import matplotlib.pyplot as plt # add # for ep_r
# import csv # for utility

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
np.seterr(divide='ignore', invalid='ignore')

ON_TRAIN = True
# ON_TRAIN = False
NOT_ON_TRAIN = False
ON_GROUP = True # ON_GROUP = False
# MAX_EPISODES = 10
MAX_EP_STEPS = cfg.SLOTS
MAX_TIME = int(cfg.SLOTS * 100 * 0.01)  # run 5 sec
SLOT_FREQUENCY = int(MAX_TIME / cfg.SLOTS)
        
def train(on_group):

    scenario_list = None

    global meta_rl
    np.set_printoptions(threshold = np.inf)

    if scenario_list is None:
        # scenario_list = [
        #     'Scenario_MC_pos_0523\\MC_Scenario_5000_HH_40.txt', # 'Scenario_MC_pos_0523/MC_Scenario_5000_HH.txt',
        #     'Scenario_MC_pos_0523\\MC_Scenario_5000_HL_40.txt', # 'Scenario_MC_pos_0523/MC_Scenario_5000_HL.txt',
        #     'Scenario_MC_pos_0523\\MC_Scenario_5000_LH_40.txt', # 'Scenario_MC_pos_0523/MC_Scenario_5000_LH.txt',
        #     'Scenario_MC_pos_0523\\MC_Scenario_5000_LL_40.txt', # 'Scenario_MC_pos_0523/MC_Scenario_5000_LL.txt',
        #     # 'Scenario_MC_pos_0523\\MC_Scenario_5000_SS_40.txt',
        # ]
        scenario_list = [
            'Scenario_Generator/Scenario_final/S1_test/Sionna_Scenario_5000_1.txt',
            'Scenario_Generator/Scenario_final/S1_test/Sionna_Scenario_5000_2.txt',
            'Scenario_Generator/Scenario_final/S3_test/Sionna_Scenario_5000_1.txt',
            'Scenario_Generator/Scenario_final/S3_test/Sionna_Scenario_5000_2.txt',
            'Scenario_Generator/Scenario_final/S6_test/Sionna_Scenario_5000_1.txt',
            'Scenario_Generator/Scenario_final/S6_test/Sionna_Scenario_5000_2.txt',
        ]

    MAX_EPISODES = len(scenario_list) * 40
    # action mapping filepath
    if not os.path.exists(cfg.DEFAULT_OUTPUT_FILE_PATH):
        os.makedirs(cfg.DEFAULT_OUTPUT_FILE_PATH)
    amfp = '{BASE_PATH}report_info_Memory{Memory}_Batch{Batch}_Ep{Ep}_{ues}UE_{m_t}slot_{s_t}_action_mapping.txt'.format(
        BASE_PATH=cfg.DEFAULT_OUTPUT_FILE_PATH, Memory=cfg.DDPG_MEMORY_CAPACITY, Batch=cfg.DDPG_BATCH_SIZE, Ep=MAX_EPISODES, m_t='5000', s_t='Train', ues=cfg.MAX_UE_IN_SCHEDULER)

    # set env
    env = RRMEnv(onTrain = ON_TRAIN, Frequency = SLOT_FREQUENCY, default_test_action = None, amfp = amfp, tolerate = 0, on_group = on_group)
    s_dim = env.state_dim
    s2_dim = env.MCS_dim
    s_con = s_dim + s2_dim
    a_dim = env.action_dim #env.action_dim = 3 #a_dim = 3 #del

    # set RL method (continuous)
    rl = DDPG(a_dim, s_dim, s2_dim, onTrain = ON_TRAIN)
    result = rl.get_config_parameters()
    if Meta == 'Meta':
        meta_env = RRMEnv(onTrain = ON_TRAIN, Frequency = SLOT_FREQUENCY, default_test_action = None, amfp = amfp, tolerate = 0, on_group = on_group)
        meta_rl = Meta_DDPG(meta_env.action_dim, meta_env.state_dim, meta_env.MCS_dim, onTrain = ON_TRAIN) # meta_rl = PolicyGradient(meta_env.action_dim, meta_env.state_dim, True)
    # start testing
    title_infos_report = '\t'.join([
        'fp',
        'Episode',
        'Slots',
        'BS',
        'ERB with packet',
        'ERB without packet',
        'Throughput',
        'Throughput VoIP',
        'Throughput Video conference',
        'Throughput Real-time gaming',
        'Throughput Pre-AR/VR',
        'Throughput Video streaming',
        'Throughput FTP',
        'Packets',
        'UEs',
        'Entry Sys UEs',
        'Serve VoIP',
        'Serve Video conference',
        'Serve Real-time gaming',
        'Serve Pre-AR/VR',
        'Serve Video streaming',
        'Serve FTP',
        'Satisfy UEs',
        'Consider UEs',
        'Satisfy Voice',
        'Satisfy Video Conference',
        'Satisfy Real-time gaming',
        'Satisfy Pre-AR/VR',
        'Satisfy Video streaming',
        'Satisfy FTP',
        'CQoS VoIP Mean',
        'CQoS Video conference Mean',
        'CQoS Real-time gaming Mean',
        'CQoS Pre-AR/VR Mean',
        'CQoS Video streaming Mean',
        'CQoS FTP Mean',
        'CQoS VoIP Std',
        'CQoS Video conference Std',
        'CQoS Real-time gaming Std',
        'CQoS Pre-AR/VR Std',
        'CQoS Video streaming Std',
        'CQoS FTP Std',
        'Ep_R'
    ]) + '\n'

    dt_all_action_keys = [str(cfg.Acts.decode_action(key)) for key in cfg.Acts.all_actions.keys()]
    title_choose_times = 'fp\t{act_keys}\n'.format(act_keys='\t'.join(dt_all_action_keys).replace("' ,'", "'_'"))

    title_ue_deploy = 'fp\tEpisode\t{ue_deploy}\n'.format(ue_deploy='\t'.join( [ str(i+1) for i in range(5000)] ) )

    # report initial

    i = 0
    scenario_list = np.array(scenario_list)
    # np.random.shuffle(scenario_list)
    # random.Random(5).shuffle(scenario_list)
    print(scenario_list)
    meta_scenario_list = list(scenario_list)
    scenario_list = list(scenario_list)

    is_title_write = False

    total_episode_satisfy = []
    meta_total_episode_satisfy = [] # add # for meta_ep_r
    #total_episode_satisfy.append('Re') # cancel
   
    # if not os.path.exists('utility\\'):
    #         os.makedirs('utility\\')
    # UTILITY_FILE_NAME1 = "utility\\utility1.csv" # for csv file # for utility
    # UTILITY_FILE_NAME2 = "utility\\utility2.csv"
    # UTILITY_FILE_NAME3 = "utility\\utility3.csv"
    # UTILITY_FILE_NAME4 = "utility\\utility4.csv"
    # # Open the file in write mode with CSV writer
    # def save_utility(file_name, data): # for csv file # for utility
    #     with open(file_name, mode='a', newline='') as file:
    #         writer = csv.writer(file)
    #         writer.writerow([data])
    # if not os.path.exists('throughput\\'):
    #         os.makedirs('throughput\\')
    # THROUGHPUT_FILE_NAME1 = "throughput\\throughput1.csv" # for csv file # for throughput
    # THROUGHPUT_FILE_NAME2 = "throughput\\throughput2.csv"
    # THROUGHPUT_FILE_NAME3 = "throughput\\throughput3.csv"
    # THROUGHPUT_FILE_NAME4 = "throughput\\throughput4.csv"
    # # Open the file in write mode with CSV writer
    # def save_throughput(file_name, data): # for csv file # for throughput
    #     with open(file_name, mode='a', newline='') as file:
    #         writer = csv.writer(file)
    #         writer.writerow([data])

    def plot_episode_rewards(save_path=None): # add # for ep_r
        if not total_episode_satisfy:
            print("No rewards to plot.")
            return
        
        # Plot the total norm of gradients over iterations
        plt.figure(figsize=(10, 5))
        plt.plot(range(len(total_episode_satisfy)), total_episode_satisfy, marker='o')
        plt.xlabel('Episode')
        plt.ylabel('Reward')
        plt.title('Episode Rewards')
        if save_path:
            plt.savefig(save_path + '_rewards.png')  # Save plot if save_path is provided
        #plt.show()
    def meta_plot_episode_rewards(save_path=None): # add # for meta_ep_r
        if not meta_total_episode_satisfy:
            print("No rewards to plot.")
            return
        
        # Plot the total norm of gradients over iterations
        plt.figure(figsize=(10, 5))
        plt.plot(range(len(meta_total_episode_satisfy)), meta_total_episode_satisfy, marker='o')
        plt.xlabel('Episode')
        plt.ylabel('Reward')
        plt.title('Episode Rewards')
        if save_path:
            plt.savefig(save_path + '_rewards.png')  # Save plot if save_path is provided
        #plt.show()

    str_type_ = 'Train' if ON_TRAIN else 'Test'

    print('Train Episode\t', MAX_EPISODES, '\tMemory\t', result['memory_size'], '\tBatch Size\t', result['batch_size'],'\tMax DQoS UE\t', cfg.MAX_UE_IN_SCHEDULER)
    train_times = 0
    while i < MAX_EPISODES:
        # if stop_early_counter == 5:
        #     break
        print(i // (MAX_EPISODES // len(scenario_list))) # print(i,'//',MAX_EPISODES,'//',len(scenario_list))
        fp = scenario_list[i % len(scenario_list)] # fp = scenario_list[i // (MAX_EPISODES // len(scenario_list))]
        print('=' * 20)
        print('train fp : \t', fp)
        env.load_external_data(filepath = fp)

        state, state_mcs = env.reset()

        if Meta == 'Meta':
            meta_fp = meta_scenario_list[i % len(meta_scenario_list)] # meta_fp = meta_scenario_list[i // (MAX_EPISODES // len(scenario_list))]
            meta_env.load_external_data(filepath = meta_fp)
            meta_state, meta_state_mcs = meta_env.reset()
            meta_ep_r = 0

        MAX_TIME = env.get_scenario_tti()
        t_slot = 0
        done = False

        avg_packet_allocated_efficiency = 0

        while not done:
            # rl.actor.train()
            # rl.critic.train()

            action = rl.choose_action(state, state_mcs) # encoder

            if Meta != 'Meta':
                if np.random.uniform(0, 1, 1) > 0.9:
                    # Generate random numbers from a uniform distribution between -1 and 1
                    action = 2 * torch.rand(3) - 1
                    # Generate a tensor of shape (3,) with elements uniformly distributed in the range [-1, 1)
                    # action = torch.FloatTensor(3).uniform_(-1, 1) # Tensorflow: a = np.random.uniform(-1, 1, 3)

            next_state, next_state_mcs, reward, done, choose_action, act_value = env.step(t_slot, action, str_type_)

            if Meta == 'Meta':
                # meta_rl.actor.train()
                # meta_rl.critic.train()

                meta_action = meta_rl.choose_action(meta_state, meta_state_mcs)

                if not meta_rl.memory_full:
                    action = 2 * torch.rand(3) - 1
                    # action = torch.FloatTensor(3).uniform_(-1, 1) # Tensorflow: a = np.random.uniform(-1, 1, 3)
                if torch.rand(1) > 0.9: # Tensorflow: if np.random.uniform(0, 1, 1) > 0.9:
                    meta_action = 2 * torch.rand(3) - 1
                    # meta_action = torch.FloatTensor(3).uniform_(-1, 1) # Tensorflow: meta_a = np.random.uniform(-1, 1, 3)
                meta_next_state, meta_next_state_mcs, meta_reward, meta_done, meta_choose_action, meta_act_value = meta_env.step(t_slot, meta_action, 'Meta')

                rl.store_add(meta_state, meta_state_mcs, meta_action, meta_reward, meta_next_state, meta_next_state_mcs)

                next_reward = reward # Tensorflow: r_ = np.array([r])
                meta_next_reward = meta_reward # Tensorflow: meta_r_ = np.array([meta_r])
                estimate_reward = rl.estimate_reward(action, next_reward)
                meta_estimate_reward = meta_rl.estimate_reward(meta_state, meta_state_mcs, meta_action, meta_next_reward, meta_next_state, meta_next_state_mcs)
                meta_reward = meta_estimate_reward - estimate_reward #meta_r = meta_estimate_r[0][0] - estimate_r[0][0]

                meta_rl.store_transition(meta_state, meta_state_mcs, meta_action, meta_reward, meta_next_state, meta_next_state_mcs)
                meta_env.set_choosen_action(meta_choose_action)
                meta_state = meta_next_state
                meta_state_mcs = meta_next_state_mcs
                if meta_reward != -2 ** 31:
                    meta_ep_r += meta_reward
                if (meta_rl.memory_full and t_slot % 500 == 0):
                    # meta_rl.actor_target.train()
                    # meta_rl.critic_target.train()

                    meta_rl.learn(t_slot)

                    # meta_rl.actor.eval()
                    # meta_rl.critic.eval()
                    # meta_rl.actor_target.eval()
                    # meta_rl.critic_target.eval()

                if done:
                    meta_env.leave_sys_all_ue_in_queue(t_slot = t_slot)



            if reward != (-1 * (2 ** 31)):
                rl.store_transition(state, state_mcs, action, reward, next_state, next_state_mcs) # self.enc_state # encoder
                env.set_choosen_action(choose_action)
            if (rl.memory_full and t_slot % 500 == 0):
                ep_r, min_r = env.output_ep_r()
                # rl.actor_target.train()
                # rl.critic_target.train()

                rl.learn(t_slot)

                # rl.actor.eval()
                # rl.critic.eval()
                # rl.actor_target.eval()
                # rl.critic_target.eval()

            if (t_slot % 500 == 0):
                print('tti', t_slot)

            if done:
                
                # if Meta == 'Meta':
                #     rl.add_memory(rl.meta_memory)

                ep_r, min_r = env.output_ep_r() # episode reward

                env.leave_sys_all_ue_in_queue(t_slot = t_slot)
                successful_pkt, failure_pkt = env.output_pkts_status()
                total_pkt = successful_pkt + failure_pkt

                env.render()

                total_ue_in_data, en_sys_ue = env.output_serve_status()

                output_traffic_counter, mean_data_rate_qos, std_data_rate_qos, data_rate_qos_status, \
                mean_content_percent_qos, std_content_percent_qos, content_percent_qos_status, data_rate_qos, \
                content_percent_qos = env.output_traffic_counter()

                empty_rbs_has_packet, empty_rbs_no_packet = env.output_empty_rbs()

                throughput_finish, np_traffic_throughput = env.output_throughput()

                satisfy_ue_times, satisfy_traffic_counter = env.output_ue_satisfication_status()
                # print(satisfy_traffic_counter)
                total_episode_satisfy.append(ep_r.item())
                if Meta == 'Meta':
                    meta_total_episode_satisfy.append(meta_ep_r.item())

                # print('req', env.get_requirement_pkt(), 'total', total_pkt)
                consider_ue = env.output_after_slot()
                # print(consider_ue)
                
                rep = '{fp}\t{throughput}\t{sat}\t{per}\n'.format(fp=fp, throughput=throughput_finish, sat=satisfy_ue_times, per=mean_content_percent_qos[3]) # add # for ddpg utility
                cfg.written_to_file(cfg.DEFAULT_OUTPUT_FILE_PATH + "DDPG_rep.txt", rep, mode = 'a') # add # for ddpg utility

                line = '\t'.join([
                    '{fp}',
                    '{ep}',
                    '{slots}',
                    '{BS}',
                    '{erb_with_packet}',
                    '{erb_without_packet}',
                    '{sum_throughput}',
                    '{throughput}',
                    '{packets}',
                    '{ues}',
                    '{entry_sys_ue}',
                    '{serve_traffic}',
                    '{satisfy_ue}',
                    '{consider_ue}',
                    '{satisfy_traffic}',
                    # '{serve_data_rate_mean}',
                    # '{serve_data_rate_std}',
                    # '{serve_data_rate_status}',
                    '{serve_content_percent_mean}',
                    '{serve_content_percent_std}',
                    # '{serve_content_percent_status}',
                    '{ep_r}',
                ]).format(
                    fp=fp, ep=i, slots=t_slot, BS=str(cfg.BS_NUM), erb_with_packet=empty_rbs_has_packet, erb_without_packet=empty_rbs_no_packet,
                    sum_throughput=throughput_finish, throughput='\t'.join(np_traffic_throughput),
                    packets=total_pkt, ues=total_ue_in_data, entry_sys_ue=en_sys_ue, satisfy_ue=satisfy_ue_times, consider_ue=consider_ue, satisfy_traffic='\t'.join(satisfy_traffic_counter),
                    serve_traffic='\t'.join(output_traffic_counter),
                    # serve_data_rate_mean='\t'.join(mean_data_rate_qos), serve_data_rate_std='\t'.join(std_data_rate_qos), serve_data_rate_status='\t'.join(data_rate_qos_status.ravel()),
                    serve_content_percent_mean = '\t'.join(mean_content_percent_qos), serve_content_percent_std = '\t'.join(std_content_percent_qos),
                    # serve_content_percent_status='\t'.join(content_percent_qos_status.ravel())
                    ep_r = ep_r

                ) + '\n'
                
                # # Combine the data into a list of tuples
                # # for utility # for throughput
                # if(i % 4 == 0):
                #     save_utility(UTILITY_FILE_NAME1, satisfy_ue_times)
                #     save_throughput(THROUGHPUT_FILE_NAME1, throughput_finish)
                # elif(i % 4 == 1):
                #     save_utility(UTILITY_FILE_NAME2, satisfy_ue_times)
                #     save_throughput(THROUGHPUT_FILE_NAME2, throughput_finish)
                # elif(i % 4 == 2):
                #     save_utility(UTILITY_FILE_NAME3, satisfy_ue_times)
                #     save_throughput(THROUGHPUT_FILE_NAME3, throughput_finish)
                # elif(i % 4 == 3):
                #     save_utility(UTILITY_FILE_NAME4, satisfy_ue_times)
                #     save_throughput(THROUGHPUT_FILE_NAME4, throughput_finish)

                act_choosen_times = {str(cfg.Acts.decode_action(k)): 0 for k in cfg.Acts.all_actions.keys()}
                for k, v in env.output_choose_action_times().items():
                    act_choosen_times[str(k)] = v

                act_choosen_times = [str(act_choosen_times[key]) for key in dt_all_action_keys]

                acts = '{fp}\t{act_str}\n'.format(fp=fp, act_str='\t'.join(act_choosen_times))

                ue_deploy_times = [ str(i) for i in env.output_deploy_ue() ]
                ue_deploy = '{fp}\t{ep}\t{ue_deploy}\n'.format(fp=fp, ep=i, ue_deploy='\t'.join(ue_deploy_times))

                ep_info = '\n'.join([
                    'Train Ep : {ep}\tep_r :\t{ep_r}'.format(ep=i, ep_r=ep_r),
                    'Sat. {sat_ue} UE =>  \tT0 : {t0}\tT1 : {t1}\tT2 : {t2}\tT3 : {t3}\tT4 : {t4}\tT5 : {t5}'.format(
                        sat_ue=satisfy_ue_times,
                        t0=satisfy_traffic_counter[0], t1=satisfy_traffic_counter[1], t2=satisfy_traffic_counter[2],
                        t3=satisfy_traffic_counter[3], t4=satisfy_traffic_counter[4], t5=satisfy_traffic_counter[5]
                    ),
                    'D.QoS Std => \tT0 : {t0}\tT1 : {t1}\tT2 : {t2}\tT3 : {t3}\tT4 : {t4}\tT5 : {t5}'.format(
                        t0=0,t1=0,t2=0,
                        t3=std_data_rate_qos[3],t4=0,t5=0
                    ),
                    'C.QoS Std => \tT0 : {t0}\tT1 : {t1}\tT2 : {t2}\tT3 : {t3}\tT4 : {t4}\tT5 : {t5}'.format(
                        t0=std_content_percent_qos[0], t1=std_content_percent_qos[1], t2=std_content_percent_qos[2],
                        t3=std_content_percent_qos[3], t4=std_content_percent_qos[4], t5=std_content_percent_qos[5]
                    ),
                    'Throughput {throughput} => \tT0 : {t0}\tT1 : {t1}\tT2 : {t2}\tT3 : {t3}\tT4 : {t4}\tT5 : {t5}'.format(
                        throughput=throughput_finish,
                        t0=np_traffic_throughput[0], t1=np_traffic_throughput[1], t2=np_traffic_throughput[2],
                        t3=np_traffic_throughput[3], t4=np_traffic_throughput[4], t5=np_traffic_throughput[5]
                    ),
                ])
                print(ep_info)

                info_report_file_name = cfg.DEFAULT_OUTPUT_FILE_PATH + 'report_info_Memory{Memory}_Batch{Batch}_Ep{Ep}_{ues}UE_{m_t}slot_{s_t}_infos_report.txt'.format(
                    Memory=result['memory_size'], Batch=result['batch_size'], Ep=MAX_EPISODES, m_t=MAX_TIME,
                    s_t=str_type_,
                    ues=cfg.MAX_UE_IN_SCHEDULER)

                act_status_file_name = cfg.DEFAULT_OUTPUT_FILE_PATH + 'report_info_Memory{Memory}_Batch{Batch}_Ep{Ep}_{ues}UE_{m_t}slot_{s_t}_acts_status.txt'.format(
                    Memory=result['memory_size'], Batch=result['batch_size'], Ep=MAX_EPISODES, m_t=MAX_TIME,
                    s_t=str_type_,
                    ues=cfg.MAX_UE_IN_SCHEDULER)

                ue_deplot_file_name = cfg.DEFAULT_OUTPUT_FILE_PATH + 'report_info_Memory{Memory}_Batch{Batch}_Ep{Ep}_{ues}UE_{m_t}slot_{s_t}_ue_deploy.txt'.format(
                    Memory=result['memory_size'], Batch=result['batch_size'], Ep=MAX_EPISODES, m_t=MAX_TIME,
                    s_t=str_type_,
                    ues=cfg.MAX_UE_IN_SCHEDULER)

                over_times_scenario_fp = cfg.DEFAULT_OUTPUT_FILE_PATH + 'over_times_scenarios.txt'

                if not is_title_write :
                    cfg.written_to_file(info_report_file_name, title_infos_report, mode='w')
                    cfg.written_to_file(act_status_file_name, title_choose_times, mode='w')
                    # cfg.written_to_file(ue_deplot_file_name, title_ue_deploy, mode='w')
                    # cfg.written_to_file(over_times_scenario_fp, '', mode='w')
                    cfg.written_to_file(cfg.DEFAULT_OUTPUT_FILE_PATH + 'Meta_act.txt', title_choose_times, mode='w')
                    cfg.written_to_file(cfg.DEFAULT_OUTPUT_FILE_PATH + 'Meta_rep.txt',
                                        '\t'.join(['fp', 'throughput', 'sat', 'per']) + '\n', mode='w')
                    is_title_write = True

                cfg.written_to_file(info_report_file_name, line, mode='a')
                cfg.written_to_file(act_status_file_name, acts, mode='a')
                # cfg.written_to_file(ue_deplot_file_name, ue_deploy, mode='a')
                if Meta == 'Meta':
                    print('Meta_ep_r', meta_ep_r.item())
                    act_choosen_times = {str(cfg.Acts.decode_action(k)): 0 for k in cfg.Acts.all_actions.keys()}
                    for k, v in meta_env.output_choose_action_times().items():
                        act_choosen_times[str(k)] = v

                    act_choosen_times = [str(act_choosen_times[key]) for key in dt_all_action_keys]
                    output_traffic_counter, mean_data_rate_qos, std_data_rate_qos, data_rate_qos_status, \
                    mean_content_percent_qos, std_content_percent_qos, content_percent_qos_status, data_rate_qos, \
                    content_percent_qos = meta_env.output_traffic_counter()
                    meta_sat, meta_counter = meta_env.output_ue_satisfication_status()
                    meta_throughput_finish, meta_np_traffic_throughput = meta_env.output_throughput()

                    acts = '{fp}\t{act_str}\n'.format(fp=fp, act_str='\t'.join(act_choosen_times))
                    rep = '{fp}\t{throughput}\t{sat}\t{per}\n'.format(fp=fp, throughput=meta_throughput_finish, sat=meta_sat, per=mean_content_percent_qos[3])
                    cfg.written_to_file(cfg.DEFAULT_OUTPUT_FILE_PATH + "Meta_act.txt", acts, mode = 'a')
                    cfg.written_to_file(cfg.DEFAULT_OUTPUT_FILE_PATH + "Meta_rep.txt", rep, mode = 'a')

                    print('Meta_Sat', meta_sat)


                # cfg.written_to_file(cfg.DEFAULT_OUTPUT_FILE_PATH + 'return.txt', total_episode_satisfy, mode='w')
                print('UE after slot', env.output_after_slot())
                break
            
            state = next_state
            state_mcs = next_state_mcs
            t_slot += 1

        # change the base station number
        # if i % len(scenario_list) == 3:
        #     if cfg.BS_NUM == 4:
        #         cfg.BS_NUM = 5
        #     elif cfg.BS_NUM == 5:
        #         cfg.BS_NUM = 6
        #     else:
        #         cfg.BS_NUM = 4
        #     # np.random.shuffle(scenario_list)
        #     # random.Random(5).shuffle(scenario_list)
        #     scenario_list = list(scenario_list)
        
        i+=1
        print('='*20)

    os.makedirs(os.path.join('plot', 'ddpg'), exist_ok=True)
    # Plot losses
    rl.plot_losses(save_path=os.path.join('plot', 'ddpg', 'plot')) # add # for learn()
    # Plot gradients
    rl.plot_gradients(save_path=os.path.join('plot', 'ddpg', 'plot')) # add # for learn()
    # Plot rewards
    plot_episode_rewards(save_path=os.path.join('plot', 'ddpg', 'plot')) # add # for ep_r


    plot_meta_dir = os.path.join('plot', 'meta')
    os.makedirs(plot_meta_dir, exist_ok=True)

    if Meta == 'Meta':
        os.makedirs(os.path.join('plot', 'meta'), exist_ok=True)
        # Plot losses
        meta_rl.plot_losses(save_path=os.path.join('plot', 'meta', 'plot')) # add # for learn()
        # Plot gradients
        meta_rl.plot_gradients(save_path=os.path.join('plot', 'meta', 'plot')) # add # for learn()
        # Plot rewards
        meta_plot_episode_rewards(save_path=os.path.join('plot', 'meta', 'plot')) # add # for meta_ep_r
        
    #total_episode_satisfy.append(' ') #cancel
    cfg.written_to_file(cfg.DEFAULT_OUTPUT_FILE_PATH + 'return.csv', total_episode_satisfy, mode = 'w')
    cfg.written_to_file(cfg.DEFAULT_OUTPUT_FILE_PATH + 'meta_return.csv', meta_total_episode_satisfy, mode = 'w')
    str_type_ = 'Train'

    rl.save(mode_='{s_t}_{memory}_{batch}_{ep}_{m_t}_{ues}'.format(s_t = str_type_, memory = result['memory_size'], batch = result['batch_size'], ep = MAX_EPISODES, m_t = MAX_TIME, ues = cfg.MAX_UE_IN_SCHEDULER,))
    if Meta == 'Meta' and Meta_save == 1:
        meta_rl.save(mode_ = None)


def eval(scenario_list=None, default_test_action=None, tolerate=0, on_group=False):
    if scenario_list is None:
        base = os.path.join("Scenario_Generator", "Scenario_final")
        scenario_list = [
            'Scenario_Generator/Scenario_final/S7_test/Sionna_Scenario_5000_1.txt',
            'Scenario_Generator/Scenario_final/S7_test/Sionna_Scenario_5000_2.txt',
            'Scenario_Generator/Scenario_final/S9_test/Sionna_Scenario_5000_1.txt',
            'Scenario_Generator/Scenario_final/S9_test/Sionna_Scenario_5000_2.txt',
            'Scenario_Generator/Scenario_final/S12_test/Sionna_Scenario_5000_1.txt',
            'Scenario_Generator/Scenario_final/S12_test/Sionna_Scenario_5000_2.txt',
        ]       
    
        #scenario_list = [
         #   'Scenario_Generator\\Scenario_final\\S6_test\\Test_Scenario_5000_1.txt',
        #    'Scenario_Generator\\Scenario_final\\S6_test\\Test_Scenario_5000_2.txt',
         #   'Scenario_Generator\\Scenario_final\\S6_test\\Test_Scenario_5000_3.txt',
         #   'Scenario_Generator\\Scenario_final\\S6_test\\Test_Scenario_5000_4.txt',
        #]
        # scenario_list = [ # cancel
        #     'Scenario_MC_pos_0523\\MC_Scenario_5000_HH_40.txt', # 'Scenario_MC_pos_0523/MC_Scenario_5000_HH_20.txt', # 'Scenario_MC_pos_0523/MC_Scenario_5000_HH.txt',
        #     'Scenario_MC_pos_0523\\MC_Scenario_5000_HL_40.txt', # 'Scenario_MC_pos_0523/MC_Scenario_5000_HL_20.txt', # 'Scenario_MC_pos_0523/MC_Scenario_5000_HL.txt',
        #     'Scenario_MC_pos_0523\\MC_Scenario_5000_LH_40.txt', # 'Scenario_MC_pos_0523/MC_Scenario_5000_LH_20.txt', # 'Scenario_MC_pos_0523/MC_Scenario_5000_LH.txt',
        #     'Scenario_MC_pos_0523\\MC_Scenario_5000_LL_40.txt', # 'Scenario_MC_pos_0523/MC_Scenario_5000_LL_20.txt', # 'Scenario_MC_pos_0523/MC_Scenario_5000_LL.txt',
        # ]

    load_ddpg_param = {
        'memory_size' : str(cfg.DDPG_MEMORY_CAPACITY),
        'batch_size'  : str(cfg.DDPG_BATCH_SIZE),
        'episode'     : str(len(scenario_list) * 40),
        'max_time'    : '5000',
        'max_ues'     : str(cfg.MAX_UE_IN_SCHEDULER)
    }

    # action mapping filepath
    amfp = '{BASE_PATH}report_info_Memory{Memory}_Batch{Batch}_Ep{Ep}_{ues}UE_{m_t}slot_{s_t}_action_mapping.txt'.format(
        BASE_PATH=cfg.DEFAULT_OUTPUT_FILE_PATH,
        Memory=load_ddpg_param['memory_size'],
        Batch=load_ddpg_param['batch_size'],
        Ep=load_ddpg_param['episode'],
        m_t=load_ddpg_param['max_time'],
        ues=load_ddpg_param['max_ues'],
        s_t='Train')

    # set env
    env = RRMEnv(onTrain = False, Frequency = SLOT_FREQUENCY, default_test_action = default_test_action, amfp = amfp, tolerate = tolerate, on_group = on_group)
    s_dim = env.state_dim
    s2_dim = env.MCS_dim
    a_dim = env.action_dim # a_dim = 1
    print('Test env setting done.\t', amfp)

    # set RL method (continuous)
    rl = DDPG(a_dim, s_dim, s2_dim, onTrain = False)
    mode_str = '{s_t}_{Memory}_{Batch}_{Ep}_{m_t}_{ues}'.format(
        Memory=load_ddpg_param['memory_size'],
        Batch=load_ddpg_param['batch_size'],
        Ep=load_ddpg_param['episode'],
        m_t=load_ddpg_param['max_time'],
        ues=load_ddpg_param['max_ues'],
        s_t='Train'
    )

    rl.restore(mode_ = mode_str)

    result = rl.get_config_parameters()

    cfg.written_to_file(cfg.DEFAULT_OUTPUT_FILE_PATH + 'content.txt', '', mode='w')
    print('Test rl setting done.')

    # start testing
    title_infos_report = '\t'.join([
        'fp',
        'Episode',
        'Slots',
        'BS',
        'ERB with packet',
        'ERB without packet',
        'Throughput',
        'Throughput VoIP',
        'Throughput Video conference',
        'Throughput Real-time gaming',
        'Throughput Pre-AR/VR',
        'Throughput Video streaming',
        'Throughput FTP',
        'Packets',
        'UEs',
        'Entry Sys UEs',
        'Serve VoIP',
        'Serve Video conference',
        'Serve Real-time gaming',
        'Serve Pre-AR/VR',
        'Serve Video streaming',
        'Serve FTP',
        'Satisfy UEs',
        'Consider UEs',
        'Satisfy Voice',
        'Satisfy Video Conference',
        'Satisfy Real-time gaming',
        'Satisfy Pre-AR/VR',
        'Satisfy Video streaming',
        'Satisfy FTP',
        'CQoS VoIP Mean',
        'CQoS Video conference Mean',
        'CQoS Real-time gaming Mean',
        'CQoS Pre-AR/VR Mean',
        'CQoS Video streaming Mean',
        'CQoS FTP Mean',
        'CQoS VoIP Std',
        'CQoS Video conference Std',
        'CQoS Real-time gaming Std',
        'CQoS Pre-AR/VR Std',
        'CQoS Video streaming Std',
        'CQoS FTP Std',
    ]) + '\n'

    dt_all_action_keys = [str(cfg.Acts.decode_action(key)) for key in cfg.Acts.all_actions.keys()]
    act_keys = '\t'.join(dt_all_action_keys)
    act_keys = act_keys.replace("', '", "'_'")
    title_choose_times = 'fp\t{act_keys}\n'.format(act_keys=act_keys)

    # title_ue_deploy = 'fp\tEpisode\t{ue_deploy}\n'.format(ue_deploy='\t'.join([str(i + 1) for i in range(60000)]))
    title_ue_deploy = 'fp\tEpisode\t{ue_deploy}\n'.format(ue_deploy='\t'.join([str(i + 1) for i in range(60000)]))
    title_count_finish_ue = 'fp\tEpisode\t{count_finish_ue}\n'.format(count_finish_ue='\t'.join([str(i + 1) for i in range(60000)]))

    # MAX_EPISODES = 1
    MAX_EPISODES = len(scenario_list)
    print('Test Episode\t', MAX_EPISODES, '\tMemory\t', result['memory_size'], '\tBatch Size\t', result['batch_size'],
          '\tMax serve UE\t', cfg.MAX_UE_IN_SCHEDULER)
    is_title_write = False
    i = 0
    for i in range(MAX_EPISODES):
        fp = scenario_list[i]
        print("[DEBUG] fp =", fp, "| exists =", os.path.exists(fp))
        env.load_external_data(filepath=fp)

        s, s2 = env.reset()
        MAX_TIME = env.get_scenario_tti()
        t_slot = 0
        done = False
        str_type_ = 'Train' if ON_TRAIN else 'Test'

        while not done:
            env.render()

            a = rl.choose_action(s, s2)

            if a_dim == 1:
                a = a + (env.action_dim - 1) / 2

            s, s2, r, done, choose_action, act_value = env.step(t_slot, a, 'Test')

            if r != (-1 * (2 ** 31)) :
                env.set_choosen_action(choose_action)
                ep_r, min_r = env.output_ep_r()


            t_slot += 1 # print('tti', t_slot)
            if done:

                env.leave_sys_all_ue_in_queue(t_slot=t_slot)
                ep_r, min_r = env.output_ep_r()
                successful_pkt, failure_pkt = env.output_pkts_status()
                total_pkt = successful_pkt + failure_pkt

                env.render()

                total_ue_in_data, en_sys_ue = env.output_serve_status()

                output_traffic_counter, mean_data_rate_qos, std_data_rate_qos, data_rate_qos_status, \
                mean_content_percent_qos, std_content_percent_qos, content_percent_qos_status, data_rate_qos, \
                content_percent_qos = env.output_traffic_counter()

                empty_rbs_has_packet, empty_rbs_no_packet = env.output_empty_rbs()

                throughput_finish, np_traffic_throughput = env.output_throughput()

                output_counter_finish_ue_of_tti = env.output_counter_finish_ue_of_tti()

                satisfy_ue_times, satisfy_traffic_counter = env.output_ue_satisfication_status()

                consider_ue = env.output_after_slot()

                line = '\t'.join([
                    '{fp}',
                    '{ep}',
                    '{slots}',
                    '{BS}',
                    '{erb_with_packet}',
                    '{erb_without_packet}',
                    '{sum_throughput}',
                    '{throughput}',
                    '{packets}',
                    '{ues}',
                    '{entry_sys_ue}',
                    '{serve_traffic}',
                    '{satisfy_ue}',
                    '{consider_ue}',
                    '{satisfy_traffic}',
                    # '{serve_data_rate_mean}',
                    # '{serve_data_rate_std}',
                    # '{serve_data_rate_status}',
                    '{serve_content_percent_mean}',
                    '{serve_content_percent_std}',
                    # '{serve_content_percent_status}',
                    '{ep_r}'
                ]).format(
                    fp=fp, ep=i, slots=t_slot, BS=cfg.BS_NUM, erb_with_packet=empty_rbs_has_packet,
                    erb_without_packet=empty_rbs_no_packet,
                    sum_throughput=throughput_finish, throughput='\t'.join(np_traffic_throughput),
                    packets=total_pkt, ues=total_ue_in_data, entry_sys_ue=en_sys_ue, satisfy_ue=satisfy_ue_times,
                    consider_ue=consider_ue,
                    satisfy_traffic='\t'.join(satisfy_traffic_counter),
                    serve_traffic='\t'.join(output_traffic_counter),
                    # serve_data_rate_mean='\t'.join(mean_data_rate_qos),
                    # serve_data_rate_std='\t'.join(std_data_rate_qos),
                    # serve_data_rate_status='\t'.join(data_rate_qos_status.ravel()),
                    serve_content_percent_mean='\t'.join(mean_content_percent_qos),
                    serve_content_percent_std='\t'.join(std_content_percent_qos),
                    # serve_content_percent_status='\t'.join(content_percent_qos_status.ravel())
                    ep_r=ep_r,
                ) + '\n'

                act_choosen_times = {str(cfg.Acts.decode_action(k)): 0 for k in cfg.Acts.all_actions.keys()}
                for k, v in env.output_choose_action_times().items():
                    act_choosen_times[str(k)] = v

                act_choosen_times = [str(act_choosen_times[key]) for key in dt_all_action_keys]

                acts = '{fp}\t{act_str}\n'.format(fp=fp, act_str='\t'.join(act_choosen_times))

                ue_deploy_times = [str(i) for i in env.output_deploy_ue()]
                ue_deploy = '{fp}\t{ep}\t{ue_deploy}\n'.format(fp=fp, ep=i, ue_deploy='\t'.join(ue_deploy_times))

                count_finish_ue_of_tti = '{fp}\t{finish_ue}\n'.format(fp=fp, finish_ue='\t'.join(
                    output_counter_finish_ue_of_tti))

                ep_info = '\n'.join([
                    'Test Ep : {ep}\tep_r :\t{ep_r}'.format(ep=i, ep_r=ep_r),
                    'Sat. {sat_ue} UE =>  \tT0 : {t0}\tT1 : {t1}\tT2 : {t2}\tT3 : {t3}\tT4 : {t4}\tT5 : {t5}'.format(
                        sat_ue=satisfy_ue_times,
                        t0=satisfy_traffic_counter[0], t1=satisfy_traffic_counter[1], t2=satisfy_traffic_counter[2],
                        t3=satisfy_traffic_counter[3], t4=satisfy_traffic_counter[4], t5=satisfy_traffic_counter[5]
                    ),
                    'D.QoS Std => \tT0 : {t0}\tT1 : {t1}\tT2 : {t2}\tT3 : {t3}\tT4 : {t4}\tT5 : {t5}'.format(
                        t0=std_data_rate_qos[0], t1=std_data_rate_qos[1], t2=std_data_rate_qos[2],
                        t3=std_data_rate_qos[3], t4=std_data_rate_qos[4], t5=std_data_rate_qos[5]
                    ),
                    'C.QoS Std => \tT0 : {t0}\tT1 : {t1}\tT2 : {t2}\tT3 : {t3}\tT4 : {t4}\tT5 : {t5}'.format(
                        t0=std_content_percent_qos[0], t1=std_content_percent_qos[1], t2=std_content_percent_qos[2],
                        t3=std_content_percent_qos[3], t4=std_content_percent_qos[4], t5=std_content_percent_qos[5]
                    ),
                    'Throughput {throughput} => \tT0 : {t0}\tT1 : {t1}\tT2 : {t2}\tT3 : {t3}\tT4 : {t4}\tT5 : {t5}'.format(
                        throughput=throughput_finish,
                        t0=np_traffic_throughput[0], t1=np_traffic_throughput[1], t2=np_traffic_throughput[2],
                        t3=np_traffic_throughput[3], t4=np_traffic_throughput[4], t5=np_traffic_throughput[5]
                    ),
                ])
                print(ep_info)

                info_report_file_name = cfg.DEFAULT_OUTPUT_FILE_PATH + '{default_test_action}Memory{Memory}_Batch{Batch}_Ep{Ep}_{ues}UE_{m_t}slot_{s_t}_tolerate_{tolerate}_infos_report.txt'.format(
                default_test_action = 'learning_' if default_test_action is None else ('{a}_{b}_{c}_'.format(a=default_test_action[0], b=default_test_action[1], c=default_test_action[2] )),
                Memory=load_ddpg_param['memory_size'], Batch=load_ddpg_param['batch_size'], Ep=load_ddpg_param['episode'], m_t=load_ddpg_param['max_time'], s_t=str_type_,
                ues=load_ddpg_param['max_ues'], tolerate=tolerate)

                act_status_file_name = cfg.DEFAULT_OUTPUT_FILE_PATH + '{default_test_action}Memory{Memory}_Batch{Batch}_Ep{Ep}_{ues}UE_{m_t}slot_{s_t}_tolerate_{tolerate}_acts_status.txt'.format(
                default_test_action='learning_' if default_test_action is None else (
                    '{a}_{b}_{c}_'.format(a=default_test_action[0], b=default_test_action[1],
                                          c=default_test_action[2])),
                Memory=load_ddpg_param['memory_size'], Batch=load_ddpg_param['batch_size'],
                Ep=load_ddpg_param['episode'], m_t=load_ddpg_param['max_time'], s_t=str_type_,
                ues=load_ddpg_param['max_ues'], tolerate=tolerate)

                ue_deplot_file_name = cfg.DEFAULT_OUTPUT_FILE_PATH + '{default_test_action}Memory{Memory}_Batch{Batch}_Ep{Ep}_{ues}UE_{m_t}slot_{s_t}_tolerate_{tolerate}_ue_deploy.txt'.format(
                default_test_action='learning_' if default_test_action is None else (
                    '{a}_{b}_{c}_'.format(a=default_test_action[0], b=default_test_action[1],
                                          c=default_test_action[2])),
                Memory=load_ddpg_param['memory_size'], Batch=load_ddpg_param['batch_size'],
                Ep=load_ddpg_param['episode'], m_t=load_ddpg_param['max_time'], s_t=str_type_,
                ues=load_ddpg_param['max_ues'], tolerate=tolerate)

                count_finish_ue_of_tti_file_name = cfg.DEFAULT_OUTPUT_FILE_PATH + '{default_test_action}Memory{Memory}_Batch{Batch}_Ep{Ep}_{ues}UE_{m_t}slot_{s_t}_tolerate_{tolerate}_count_finish_ue.txt'.format(
                default_test_action='learning_' if default_test_action is None else (
                    '{a}_{b}_{c}_'.format(a=default_test_action[0], b=default_test_action[1],
                                          c=default_test_action[2])),
                Memory=load_ddpg_param['memory_size'], Batch=load_ddpg_param['batch_size'],
                Ep=load_ddpg_param['episode'], m_t=load_ddpg_param['max_time'], s_t=str_type_,
                ues=load_ddpg_param['max_ues'], tolerate=tolerate)

                DQoS_file_name = cfg.DEFAULT_OUTPUT_FILE_PATH + '{default_test_action}Memory{Memory}_Batch{Batch}_Ep{Ep}_{ues}UE_{m_t}slot_{s_t}_tolerate_{tolerate}_UE_DQoS.xlsx'.format(
                    default_test_action='learning_' if default_test_action is None else (
                        '{a}_{b}_{c}_'.format(a=default_test_action[0], b=default_test_action[1],
                                              c=default_test_action[2])),
                    Memory=load_ddpg_param['memory_size'], Batch=load_ddpg_param['batch_size'],
                    Ep=load_ddpg_param['episode'], m_t=load_ddpg_param['max_time'], s_t=str_type_,
                    ues=load_ddpg_param['max_ues'], tolerate=tolerate)

                CQoS_file_name = cfg.DEFAULT_OUTPUT_FILE_PATH + '{default_test_action}Memory{Memory}_Batch{Batch}_Ep{Ep}_{ues}UE_{m_t}slot_{s_t}_tolerate_{tolerate}_UE_CQoS.xlsx'.format(
                    default_test_action='learning_' if default_test_action is None else (
                        '{a}_{b}_{c}_'.format(a=default_test_action[0], b=default_test_action[1],
                                              c=default_test_action[2])),
                    Memory=load_ddpg_param['memory_size'], Batch=load_ddpg_param['batch_size'],
                    Ep=load_ddpg_param['episode'], m_t=load_ddpg_param['max_time'], s_t=str_type_,
                    ues=load_ddpg_param['max_ues'], tolerate=tolerate)

                if not is_title_write:
                    cfg.written_to_file(info_report_file_name, title_infos_report, mode='w')
                    cfg.written_to_file(act_status_file_name, title_choose_times, mode='w')
                    cfg.written_to_file(ue_deplot_file_name, title_ue_deploy, mode='w')
                    cfg.written_to_file(count_finish_ue_of_tti_file_name, title_count_finish_ue, mode='w')
                    if os.path.exists('./'+DQoS_file_name):
                        os.remove('./'+DQoS_file_name)
                    if os.path.exists('./' + CQoS_file_name):
                        os.remove('./' + CQoS_file_name)
                    is_title_write = True

                cfg.written_to_file(info_report_file_name, line, mode='a')
                cfg.written_to_file(act_status_file_name, acts, mode='a')
                cfg.written_to_file(ue_deplot_file_name, ue_deploy, mode='a')
                cfg.written_to_file(count_finish_ue_of_tti_file_name, count_finish_ue_of_tti, mode='a')


                traffic_type_list = [
                    'Voice', 'Video Conference', 'Real-time Gaming', 'Pre-AR/VR', 'Video Streaming', 'FTP'
                ]

                max_len_of_traffic = 0
                for i in range(len(std_data_rate_qos)): #for i in range(len(output_traffic_counter)):
                    max_len_of_traffic = len(data_rate_qos[i]) if len(data_rate_qos[i]) > max_len_of_traffic else max_len_of_traffic

                '''
                T_data_rate_qos = {
                    traffic_type_list[i] : np.concatenate( (data_rate_qos[i], [None]*(max_len_of_traffic - len(data_rate_qos[i]) ) ) )
                    for i in range(len(traffic_type_list))
                }

                T_content_percent_qos = {
                    traffic_type_list[i]: np.concatenate( (content_percent_qos[i], [None]*(max_len_of_traffic - len(data_rate_qos[i]) ) ) )
                    for i in range(len(traffic_type_list))
                }
                '''
                # df_DQoS = pd.DataFrame(data=T_data_rate_qos)
                # cfg.append_df_to_excel(filename=DQoS_file_name, df=df_DQoS, sheet_name=fp.split('/')[1].split('.')[0])
                # df_DQoS.to_excel(excel_writer=DQoS_file_name, sheet_name=fp.split('/')[1].split('.')[0])
                #
                # df_CQoS = pd.DataFrame(data=T_content_percent_qos)
                # cfg.append_df_to_excel(filename=CQoS_file_name, df=df_CQoS, sheet_name=fp.split('/')[1].split('.')[0])
                # df_CQoS.to_excel(excel_writer=CQoS_file_name, sheet_name=fp.split('/')[1].split('.')[0])

                # cfg.written_to_file(cfg.DEFAULT_OUTPUT_FILE_PATH + 'Reward.txt', '\n' + '=====' + '\n', mode='a')

                print('UE after slot', env.output_after_slot())

                break


    del rl
    del env
    gc.collect()

if __name__ == '__main__':

    # dataset = [
    #
    # ]
    #
    #
    # np.random.shuffle(dataset)
    # len_trainset = int( np.ceil( 0.2 *  len(dataset) ) )
    # len_testset = len(dataset) - len_trainset
    #
    # train_set = dataset[:len_trainset]
    # test_set = dataset[:len_testset]

    #Explore = False #Explore = True #del
    
    # Meta = 'Meta'
    Meta = False
    # Meta_save = True
    Meta_save = False
    RUN_TRAIN = True   # <-- 改成 True 才會訓練
    RUN_TEST  = True    # <-- 改成 False 就不跑 eval
    if RUN_TRAIN:
        train(on_group=ON_GROUP)  # train(scenario_list=train_set)

    #train(on_group = ON_GROUP) #train(scenario_list=train_set)
    # cfg.written_to_file(path=cfg.DEFAULT_OUTPUT_FILE_PATH+'training_set.txt', content='\n'.join(train_set), mode='w')


    test_action_set = [
        None,
        # ('channel_quality', 'max_satisfy', 'allocate_efficiency'),
        # ('inspire_time_priority', 'delay_first_proportional_fair', 'allocate_efficiency'),
        #
        # ('inspire_time_priority', 'packet_size', 'allocate_efficiency'),
        # ('inspire_time_priority', 'average', 'allocate_efficiency'),
        # ('channel_quality', 'latency', 'continue_rb_with_min_mcs'),
        # ('delay_priority', 'packet_size', 'continue_rb_with_min_mcs'),
        # ('channel_quality', 'packet_size', 'continue_rb_with_min_mcs'),
        # ('channel_quality', 'packet_size', 'allocate_efficiency'),
        #
        # ('proportion_fair', 'latency', 'allocate_efficiency'),
        #
        # ('channel_quality', 'datarate', 'continue_rb_with_min_mcs'),
        # ('delay_priority', 'latency', 'allocate_efficiency'),
        #
        # ('proportion_fair', 'latency', 'continue_rb_with_min_mcs'),
        # ('proportion_fair', 'packet_size', 'continue_rb_with_min_mcs'),
        # ('channel_quality', 'latency', 'allocate_efficiency'),
    ]
    tolerate_value_set = [0, ]

    # if None in test_action_set:
    #     cfg.written_to_file(path=cfg.DEFAULT_OUTPUT_FILE_PATH + 'testing_set.txt', content='\n'.join(test_set), mode='w')
    # else:
    #     testing_data_config_sets = open(cfg.DEFAULT_OUTPUT_FILE_PATH + 'testing_set.txt', 'r')
    #     test_set = testing_data_config_sets.read().split('\n')
    #Meta = False #modify

    if RUN_TEST:
        for default_test_action in test_action_set:
            for tolerate in tolerate_value_set:
                # eval(scenario_list=test_set, default_test_action=default_test_action, tolerate=tolerate)
                eval(default_test_action=default_test_action, tolerate=tolerate, on_group=ON_GROUP)