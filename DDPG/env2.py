import os
import sys

import torch #add
import torch.nn as nn
import gc
import numpy as np
import pyglet
import math
import json
import re
from operator import is_not
from functools import partial

from OrnsteinUhlenbeckActionNoise import OrnsteinUhlenbeckActionNoise

import Configurations as cfg
import MCS as mcs
from colour import Color
from Traffic import TrafficClasses as Traffic
from UserEquipment import UserEquipment
import Actions as ats
from sklearn.decomposition import PCA


class RRMEnv(object):
    viewer = None # not use
    onTrain = True

    def __init__(self, onTrain, Frequency, default_test_action, amfp, tolerate, on_group):
        # external data
        self.ML_Total_Data_Set = None
        self.External_Data = None
        self.Scenario_Time = 0
        self.default_test_action = default_test_action
        self.reward_ascent = 0
        self.reward_ascent_times = 0
        self.satisfy_last = 0
        self.reward_last = 0
        self.explore = 0.1

        self.onGroup = on_group

        # Traffic classes
        self.Traffic = Traffic()
        self.ALL_TRAFFIC = [ self.Traffic.traffic(traff_cls=x) for x in self.Traffic.EXISTS_CLASS ]

        # height of grid canvas ; resource block quantity in 1-slot of frame
        self.PRBS = cfg.PRBS

        # width of grid canvas ; slot quantity in 1-frame
        self.SLOTS = cfg.SLOTS
        self._SLOT_FREQUENCY = Frequency

        # colors for drawing to grid canvas by ue identifier
        self.UES_COLOR = cfg.UES_COLOR

        # schedule result of 1-frame
        # self.RRM = np.zeros((self.SLOTS, self.PRBS))


        # UE packets
        # self.state_dim = len(self.Traffic.EXISTS_CLASS)
        self.UE_Counter_Of_Traffic = [0] * len(cfg.Traffics.EXISTS_CLASS)
        # print(4 * math.ceil(len(cfg.MCS_INDEX_TABLE) / 6))
        self.UE_Counter_Of_MCS = [0] * math.ceil(len(cfg.MCS_INDEX_TABLE) / 6) * cfg.BS_NUM + [-1] * math.ceil(len(cfg.MCS_INDEX_TABLE) / 6) * (8 - cfg.BS_NUM)
        self.UE_queue = []
        self.state_dim = len(self.UE_Counter_Of_Traffic) + 1
        self.MCS_dim = len(self.UE_Counter_Of_MCS)
        self.UE_anchor = 0
        self.r = 0

        # Resource Block of slot
        # cfg.Acts.set_on_train_mode(ON_TRAIN=onTrain)

        if amfp is None:
            action_mapping_filepath = '{BASE_PATH}Train_{UES}_action_mapping.txt'.format(
                BASE_PATH=cfg.DEFAULT_OUTPUT_FILE_PATH, UES=cfg.MAX_UE_IN_SCHEDULER
            )
        else:
            action_mapping_filepath = amfp

        acts = ats.Actions(ON_TRAIN = onTrain, action_mapping_filepath = action_mapping_filepath)
        cfg.Acts = acts
        self.action_space = cfg.Acts
        # self.action_dim = len(self.action_space.all_actions)
        self.action_dim = len(self.action_space.action_num)
        self.action_num = self.action_space.action_num
        self.action_bound = [-1, 1]

        # set mode
        self.onTrain = onTrain
        self.tolerate = tolerate

        # output to report
        self.throughtput = 0
        self.ep_r = 0
        self.r = 0
        self.min_r = 0
        self.total_pkt = 0
        self.total_pkt_7_ue = 0
        self.deploy_ue_in_slot = np.zeros(0)
        self.current_ue_in_queue = 0
        self.successful_pkt = 0
        self.successful_pkt_when_more_then_7_ue = 0
        self.failure_pkt = 0
        self.satisfy_ue_times = 0
        self.entry_sys_ue = 0
        self.entry_sys_ue_in_slot = 0
        self.total_ue_in_data = 0
        self.traffic_counter = {}
        self.satisfy_traffic_counter = {}
        self.scenario_traffic_counter = {}
        self.empty_rbs_has_packet = 0
        self.empty_rbs_no_packet = 0
        self.all_finish_ues = []
        self.choose_action_times = {}
        self.high_quality_ue_threshold = True
        self.low_quality_ue_threshold = True

        # finish times
        self.prev_buffer_status = []

        # anchor of ue queue for find empty sit
        self.find_anchor = 0

        self.count_finish_ue_of_tti = []

        self.actor_noise = OrnsteinUhlenbeckActionNoise(mu=np.zeros(self.action_dim))

    def __del__(self):
        # external data
        self.ML_Total_Data_Set = None
        self.External_Data = None
        self.Scenario_Time = None
        self.default_test_action = None
        self.reward_ascent = None
        self.reward_ascent_times = None

        # Traffic classes
        self.Traffic = None
        self.ALL_TRAFFIC = None

        # height of grid canvas ; resource block quantity in 1-slot of frame
        self.PRBS = None

        # width of grid canvas ; slot quantity in 1-frame
        self.SLOTS = None
        self._SLOT_FREQUENCY = None

        # colors for drawing to grid canvas by ue identifier
        self.UES_COLOR = None

        # schedule result of 1-frame
        # self.RRM = np.zeros((self.SLOTS, self.PRBS))

        # UE packets
        # self.state_dim = len(self.Traffic.EXISTS_CLASS)
        self.UE_queue = None
        self.state_dim = None
        self.UE_anchor = None
        self.UE_POS = {}          # ue_id -> (x,y,z)
        self.MCS_TABLE = None     # shape: [bs][ue][t_slot] 或 dict

        # Resource Block of slot
        # cfg.Acts.set_on_train_mode(ON_TRAIN=onTrain)
        action_mapping_filepath = None
        cfg.Acts = None
        self.action_space = None
        self.action_dim = None

        # set mode
        self.onTrain = None
        self.tolerate = None

        # output to report
        self.throughtput = None
        self.ep_r = None
        self.r = None
        self.min_r = None
        self.total_pkt = None
        self.total_pkt_7_ue = None
        self.deploy_ue_in_slot = None
        self.current_ue_in_queue = None
        self.successful_pkt = None
        self.successful_pkt_when_more_then_7_ue = None
        self.failure_pkt = None
        self.satisfy_ue_times = None
        self.entry_sys_ue = None
        self.total_ue_in_data = None
        self.traffic_counter = None
        self.satisfy_traffic_counter = None
        self.scenario_traffic_counter = None
        self.empty_rbs_has_packet = None
        self.empty_rbs_no_packet = None
        self.all_finish_ues = None
        self.choose_action_times = None
        self.high_quality_ue_threshold = None
        self.low_quality_ue_threshold = None

        # finish times
        self.prev_buffer_status = None
        self.count_finish_ue_of_tti = None


    def load_external_data_sets(self, filepath_list):
        self.ML_Total_Data_Set = []
        for fp in filepath_list:
            with open(fp, 'r') as f:
                c = f.read()
                c = '{"content":' + c + '}'

                result = re.sub('#.*', '', c)
                result = re.sub('\'', '"', result)

                json_data = json.loads(result)
                #json_data = json.loads(c)

                for data_set in json_data['content']:
                    self.ML_Total_Data_Set.append(data_set)

        self.ML_Total_Data_Set = np.array(self.ML_Total_Data_Set)

    def shuffle_train_test_data_set(self, data_len):
        self.total_ue_in_data = 0
        if self.ML_Total_Data_Set is not None:
            print('\nprepare data set...', end='')
            # np.random.shuffle(self.ML_Total_Data_Set)

            data_set_length = len(self.ML_Total_Data_Set)

            data_random_index = data_set_length - data_len if data_set_length > data_len else data_set_length

            data_random_index = np.random.randint(data_random_index)

            # train_data_length = int(data_set_length * cfg.ML_TRAIN_DATA_RATIO)

            # if self.onTrain :
            #     self.External_Data = self.ML_Total_Data_Set[0:train_data_length]
            # else:
            #     self.External_Data = self.ML_Total_Data_Set[train_data_length:]

            self.External_Data = self.ML_Total_Data_Set[data_random_index:data_random_index+data_len]

            for i in range(len(self.External_Data)) :
                ues = self.External_Data[i]
                for j in range(len(ues)) :
                    self.total_ue_in_data+=1
                    arrival_time = ues[j]['arrival_time']
                    if len(arrival_time) > 0:
                        left_shift = i - arrival_time[0]
                        for t in range(len(arrival_time)):
                            self.External_Data[i][j]['arrival_time'][t] = self.External_Data[i][j]['arrival_time'][t] + left_shift

            self.External_Data = list(self.External_Data)
            self.Scenario_Time = len(self.External_Data)
            cfg.written_to_file(
                cfg.DEFAULT_OUTPUT_FILE_PATH + '{ues}UE_{m_t}slot_{s_t}_scenario.txt'.format(m_t=5000,
                                                                                             s_t='Train',
                                                                                             ues=cfg.MAX_UE_IN_SCHEDULER),
                self.External_Data
            )
            print('done')


    def load_external_data(self, filepath):
        filepath = os.path.normpath(filepath)
        del self.total_ue_in_data
        del self.scenario_traffic_counter
        del self.External_Data
        del self.Scenario_Time
        del self.traffic_counter
        del self.satisfy_traffic_counter

        self.total_ue_in_data = 0
        self.scenario_traffic_counter = {}
        self.traffic_counter = np.zeros(10)
        self.satisfy_traffic_counter = np.zeros(10)
        filepath = os.path.normpath(filepath) 
        with open(filepath, 'r') as f:
            c = f.read()
            c = '{"content":'+ c + '}'

            result = re.sub('#.*', '', c)
            result = re.sub('\'', '"', result)

            json_data = json.loads(result)
            # json_data = json.loads(c)
            self.External_Data = json_data['content']
            # if self.onTrain :
            #     self.External_Data = self.External_Data
            # else:
            #     self.External_Data = self.External_Data[:20000]

            self.Scenario_Time = len(self.External_Data)
            for i in range(len(self.External_Data)) :
                ues = self.External_Data[i]
                for j in range(len(ues)) :
                    self.total_ue_in_data += 1
                    traffic_type = int(self.External_Data[i][j]['traffic'])
                    if traffic_type in self.scenario_traffic_counter:
                        self.scenario_traffic_counter[traffic_type] +=1
                    else:
                        self.scenario_traffic_counter[traffic_type] = 1
                        self.satisfy_traffic_counter[traffic_type] = 0
                        self.traffic_counter[traffic_type] = 0




    def get_scenario_tti(self):
        return self.Scenario_Time

    def choose_base_station(self, candidates):
        ue_best_bs = []
        bs_buffer = np.zeros(cfg.BS_NUM)
        bs = [[] for _ in range(cfg.BS_NUM)]
        number_of_type3 = 0

        for ue in candidates:
            ue_mcs = {
                i: ue.get_tti_top_mcs()[i] for i in range(cfg.BS_NUM)
            }
            sorted_ue_mcs = sorted(ue_mcs.items(), key=lambda ue_mcs: ue_mcs[1], reverse=True)

            ue_best_bs.append(sorted_ue_mcs)

            if ue.get_traffic_type() == 3:
                number_of_type3 += 1

        ue_counter = 0

        # average_ue_in_bs = math.ceil(len(candidates) / cfg.BS_NUM)
        average_ue_in_bs = math.ceil(number_of_type3 / cfg.BS_NUM)
        # print('average', average_ue_in_bs)

        for ue in candidates:
            bs_rank = 0
            ue_scheduled = False
            # print('traffic', ue.get_traffic_type())
            while not ue_scheduled:
                if bs_rank > cfg.BS_NUM - 1:
                    break
                else:
                    # print(ue_best_bs[ue_counter])
                    # print(bs_buffer[ue_best_bs[ue_counter][bs_rank][0]])
                    if bs_buffer[ue_best_bs[ue_counter][bs_rank][0]] < average_ue_in_bs:
                        bs[ue_best_bs[ue_counter][bs_rank][0]].append(ue)
                        if ue.get_traffic_type() == 3:
                            bs_buffer[ue_best_bs[ue_counter][bs_rank][0]] += 1
                        ue.set_ue_in_bs(ue_best_bs[ue_counter][bs_rank][0])
                        ue_scheduled = True
                    else:
                        bs_rank += 1

            ue_counter += 1



        return bs

    """
    Execute one time step of the environment.

    Parameters:
        - t_slot: Current time slot.
        - action: Chosen action for the current time slot.
        - str_type_: Type of the strategy used ('Meta' or other).

    Returns:
        Tuple containing:
        - next_state: Next state information representing the environment after the step.
        - next_state_mcs: MCS (Modulation and Coding Scheme) information.
        - reward: Reward obtained after the step.
        - done: Boolean indicating whether the episode is done.
        - choose_action: Decoded action chosen for the step.
        - act_value: Raw action value(s) used for the step.
    """
    def step(self, t_slot, action, str_type_):
        # print('ue in queue : \t', [ ue.get_identifier() if ue is not None else "None" for ue in self.UE_queue])
        # self.deploy_ue_in_slot.append( self.current_ue_in_queue )
        # print('self.current_ue_in_queue : \t', self.current_ue_in_queue)
        # print('self.deploy_ue_in_slot.shape \t', self.deploy_ue_in_slot.shape)

        # Update the number of deployed UEs in the current time slot
        self.deploy_ue_in_slot[t_slot] = len(np.where(self.UE_queue != None)[0])

        # Check if a default test action is provided
        if self.default_test_action is None:
            # Convert the chosen action to meaningful values
            act_value = 0
            act = self.action_space.action_convert(action, self.action_bound)
            
            if str_type_ == 'Meta':
                act = self.action_space.action_convert(action, self.action_bound)

            # Decode the action value into meaningful components
            choose_action = self.action_space.decode_action(act) # choose_action = self.action_space.decode_action(act_value = act)

        else:
            act_value = None
            choose_action = self.default_test_action
            # print(choose_action)

        # Extract action components
        candidate_action = choose_action[0]
        alloc_action = choose_action[1] # mechanism_action = choose_action[1]
        resource_action = choose_action[2]

        # candidates = { ue_id : (v/max_ if max_ > 0 else 0) for k,v in input.items() }

        # Get UEs with non-empty buffers
        ue_packets = [ ue for ue in self.UE_queue if ue is not None and ue.get_buffer_status() > 0]
        # for ue in self.UE_queue:
        #     if ue is not None:
        #         print(t_slot, 'ue: ', hex(id(ue)))
        
        # for ue in self.UE_queue:
        #     if ue is not None:
        #         if t_slot % 5000 == 0 and t_slot != 0:
        #             print(t_slot, 'ue is not none')
        #         if ue.get_buffer_status() > 0:
        #             if t_slot % 5000 == 0 and t_slot != 0:
        #                 print(t_slot, 'get_buffer_status is ok')
        #         else:
        #             if t_slot % 5000 == 0 and t_slot != 0:
        #                 print(t_slot, 'no enough buffer')
        #     else:
        #         if t_slot % 5000 == 0 and t_slot != 0:
        #             print(t_slot, 'None: ', ue)
        
        # if t_slot % 500 == 0 and t_slot != 0:
        #     print(t_slot, 'ue_packets: ', ue_packets)

        # Perform actions based on the selected strategy
        single = False
        if not single:
            # Multiple actions (candidate, alloc, resource)
            candidates = self.action_space.candidate_action(name = candidate_action, t_slot = t_slot, ue_packets = ue_packets )
            candidates_in_bs = self.choose_base_station(candidates)
            # print('candidates\t', [ '{id}:{bs}'.format(id=ue.get_identifier(), bs=ue.get_buffer_status()) for ue in candidates])
            # 當前預設先不使用 mechanism, 如果要使用, 應該在每一個 alloc 裡面進行並把資訊貸給 resource
            # ue_allocated_rb is a dict who's format with { ue_id : allocated resource block }
            ue_allocated_rb = self.action_space.alloc_action(name = alloc_action, t_slot = t_slot,
                                                             candidates_in_bs = candidates_in_bs)
            resource, throughtput = self.action_space.resource_action(name = resource_action, t_slot = t_slot,
                                                                      candidates_in_bs = candidates_in_bs,
                                                                      ue_allocated_rb = ue_allocated_rb)
        else:
            # Single action
            resource, throughtput = self.action_space.sigle_action(name = candidate_action, t_slot = t_slot, ue_packets = ue_packets)

        # Count the number of empty resource blocks
        len_all_empty = len([_ for _ in resource if _ == -1])

        # Update statistics based on throughput and empty resource blocks
        if throughtput > 0 and sum([ ue.get_buffer_status() for ue in self.UE_queue if ue is not None]) > 0:
            self.empty_rbs_has_packet += len_all_empty
        else:
            self.empty_rbs_no_packet += len_all_empty

        # Initialize the reward
        reward = torch.tensor(0, dtype=torch.float32)

        # Calculate rewards for each UE with non-empty buffers
        for i in range(len(ue_packets)):
            ue = ue_packets[i]
            if ue is not None:
                ue_reward, failure_pkt, successful_pkt = ue.calculate_reward_2(t_slot = t_slot)
                # ===== Reward Debug (print only when large negative happens) =====
                # 你可以先用 t_slot < 200 只看前期；或用條件只抓極端值
                if ue_reward < -50 or failure_pkt > 0:  # 閾值你可調，例如 -10, -100
                    try:
                        ue_id = ue.get_identifier() if hasattr(ue, "get_identifier") else "NA"
                        buf = ue.get_buffer_status() if hasattr(ue, "get_buffer_status") else "NA"
                        grp = getattr(ue, "group_number", "NA")

                        # 取 MCS：你 state 那邊是 pkt.get_mcs(t_slot)[i][0]，這裡 ue 物件是否提供 get_mcs 介面要看你類別
                        mcs0 = None
                        if hasattr(ue, "get_mcs"):
                            # 假設回傳 shape [BS][1] 或類似；若不對你再調
                            try:
                                mcs0 = [ue.get_mcs(t_slot=t_slot)[i][0] for i in range(cfg.BS_NUM)]
                            except Exception:
                                mcs0 = "ERR"

                        print(f"[RWDBG] t={t_slot} ue={ue_id} grp={grp} buf={buf} "
                            f"ue_reward={float(ue_reward):.3f} fail={failure_pkt} succ={successful_pkt} mcs={mcs0}")
                    except Exception as _e:
                        print("[RWDBG] debug print failed:", _e)
                # If the UE reward is positive, set it to 0
                if ue_reward > 0:
                    ue_reward = 0
                    reward += ue_reward
                else:
                    # Accumulate the negative UE reward multiplied by the group number
                    reward += ue_reward * ue.group_number
                    self.r += ue_reward

                # Update counters for failure and successful packets
                self.failure_pkt += failure_pkt
                self.successful_pkt += successful_pkt

        # Normalize the reward
        reward = reward / 96 # 6*4*2 component, len(self._candidate) = 6, len(self._alloc) = 4, len(self._resource) = 2

        # Update minimum reward
        self.min_r = self.min_r if self.min_r < reward else reward

        # Update total episode reward
        self.ep_r += reward

    # join
        # Update UEs with next packet arrivals in the current t_slot
        for ue in self.UE_queue:
            if ue is not None :
                if ue.is_next_pkt_arrival(t_slot = t_slot):
                    self.total_pkt +=1

        # Sense input for the environment
        self.sense_input(t_slot = t_slot)

        #######################
        # Reset counters for MCS, traffic, and delay
        ue_packets = [ue for ue in self.UE_queue if ue is not None and ue.get_buffer_status() > 0]
        self.UE_Counter_Of_MCS = [0] * math.ceil(len(cfg.MCS_INDEX_TABLE) / 6) * cfg.BS_NUM + [-1] * math.ceil(len(cfg.MCS_INDEX_TABLE) / 6) * (8 - cfg.BS_NUM)
        self.UE_Counter_Of_Traffic = [0] * len(cfg.Traffics.EXISTS_CLASS)  # 6
        self.UE_Counter_Of_Delay = [0] * 2

        # Update counters based on MCS, traffic, and delay
        for pkt in ue_packets:
            for i in range(cfg.BS_NUM):
                self.UE_Counter_Of_MCS[pkt.get_mcs(t_slot=t_slot)[i][0] // 6 + i * 5] += 1
            self.UE_Counter_Of_Traffic[pkt.get_traffic_type()] += 1

            if pkt.get_delay_priority() > -5:
                self.UE_Counter_Of_Delay[0] += 1
            else:
                self.UE_Counter_Of_Delay[1] += 1
        #######################
        # print('Mcs', self.UE_Counter_Of_MCS)

        # Create the next state vector next_state
        next_state = torch.tensor(self.UE_Counter_Of_Traffic + [cfg.BS_NUM], dtype = torch.float32)
        next_state_mcs = torch.tensor(self.UE_Counter_Of_MCS, dtype = torch.float32)
        # next_state = np.array(self.UE_Counter_Of_Traffic)
        # print(next_state)

        # Check if the episode is done
        if t_slot >= self.Scenario_Time:
            done = True
        else:
            done = False

        # self.viewer.update_slot(t=t_slot, resource_blocks=resource)

        # Update the UE anchor for the next time slot
        self.UE_anchor = ( (self.UE_anchor+1) % len(self.UE_queue) ) if len(self.UE_queue) > 0 else 0

        # if reward != -2**31:
        # print('TTI reward\t',reward)

        # Return the next state, MCS information, reward, done flag, chosen action, and raw action value
        return next_state, next_state_mcs, reward, done, choose_action, act_value

    def reset(self):

        del self.deploy_ue_in_slot
        del self.current_ue_in_queue
        del self.total_pkt
        del self.total_pkt_7_ue
        del self.successful_pkt
        del self.successful_pkt_when_more_then_7_ue
        del self.failure_pkt
        del self.satisfy_ue_times
        del self.entry_sys_ue
        del self.throughtput
        del self.ep_r
        del self.r
        del self.empty_rbs_has_packet
        del self.empty_rbs_no_packet
        del self.choose_action_times
        del self.reward_ascent
        del self.reward_ascent_times
        del self.prev_buffer_status
        del self.all_finish_ues


        gc.collect()

        # ------------------

        self.deploy_ue_in_slot = np.zeros(self.Scenario_Time+1, dtype=int)
        self.current_ue_in_queue = 0
        self.total_pkt = 0
        self.total_pkt_7_ue = 0
        self.successful_pkt = 0
        self.successful_pkt_when_more_then_7_ue =0
        self.failure_pkt = 0
        self.satisfy_ue_times = 0
        self.entry_sys_ue = 0
        self.throughtput =0
        self.ep_r = 0.
        self.r = 0
        self.empty_rbs_has_packet = 0
        self.empty_rbs_no_packet = 0
        self.choose_action_times = {}
        self.reward_ascent = 0
        self.reward_ascent_times = 0
        self.satisfy_last = 0
        self.reward_last = 0
        self.explore_times = 0

        # finish times
        self.prev_buffer_status = []
        self.all_finish_ues = []

        self._init_queue()


        # used PCA
        state = torch.tensor(self.UE_Counter_Of_Traffic + [cfg.BS_NUM], dtype = torch.float32) # the zero array with length self.UE_Counter_Of_Traffic([0, 0, 0, 0, 0, 0]) + number of basestation([4]) = [0, 0, 0, 0, 0, 0, 4]
        state_mcs = torch.tensor(self.UE_Counter_Of_MCS, dtype = torch.float32)                # [0] * 20 + [-1] * 20
        # s_ = np.array(self.UE_Counter_Of_Traffic)

        return state, state_mcs

    def render(self):
        # if self.viewer is None:
        #     self.viewer = Viewer(self.RRM)
        # self.viewer.render()
        pass

    def _init_queue(self):
        # self.UE_queue = []
        #self.UE_queue = [UserEquipment(ue_identifier, traffic_type, t_slot) for ue_identifier, traffic_type, t_slot in range(self.total_ue_in_data)] # modify # self.UE_queue = np.empty(self.total_ue_in_data, dtype=object)

        # Use torch.empty to initialize an empty tensor
        #ue_queue_tensor = torch.empty(self.total_ue_in_data, dtype=torch.object)

        # Use a list comprehension to initialize each tensor element as an instance of UserEquipment
        #self.UE_queue = [UserEquipment(ue_identifier=i, traffic_type="default_traffic_type", t_slot="default_t_slot") for i in range(self.total_ue_in_data)]
        #self.UE_queue = np.empty(self.total_ue_in_data, dtype=object).tolist() # modify #
        self.UE_queue = np.empty(self.total_ue_in_data * 20, dtype=object) # for de_queue
        '''
        for i in range(self.total_ue_in_data):
            ue_identifier = self.UE_identifier_counter
            self.UE_identifier_counter += 1

            # Create a UserEquipment object and assign it to the array
            new_ue = UserEquipment(ue_identifier=ue_identifier, traffic_type="default_traffic_type", t_slot="default_t_slot")
            self.UE_queue[i] = new_ue

            # Your additional initialization logic goes here

            self.current_ue_in_queue += 1
            self.entry_sys_ue += 1
            self.total_pkt += 1
            self.UE_Counter_Of_Traffic[new_ue.get_traffic_type()] += 1
        '''
        # self.UE_Counter_Of_MCS = [0] * len(cfg.MCS_INDEX_TABLE)  # 29 (0~28)
        self.UE_Counter_Of_MCS = [0] * math.ceil(len(cfg.MCS_INDEX_TABLE) / 6) * cfg.BS_NUM + [-1] * math.ceil(len(cfg.MCS_INDEX_TABLE) / 6) * (8 - cfg.BS_NUM)
        # self.UE_Counter_Of_MCS = [0] * math.ceil(29/6) * 4 + [-1] * math.ceil(29/6) * (8-4) = [0] * 5 * 4 + [-1] * 5 * 4
        # print(self.UE_Counter_Of_MCS)
        self.UE_Counter_Of_Traffic = [0] * len(cfg.Traffics.EXISTS_CLASS)  # 6 traffic type
        self.MCS_dim = len(self.UE_Counter_Of_MCS)
        self.UE_anchor = 0
        self.UE_identifier_counter = 0

        TTI0_temp = self.External_Data.pop(0)


        if self.onGroup:
            TTI0 = []
            crowd_pkt = None
            crowd_counter = 0
            for pkt in TTI0_temp:
                if pkt['crowd'] == -1:
                        TTI0.append(pkt)
                else:
                    if pkt['crowd'] == crowd_pkt['crowd']:
                        crowd_counter += 1
                        mcs = []
                        for bs in range(cfg.BS_NUM):
                            mcs_bs = pkt['mcs'][bs] if np.mean(pkt['mcs'][bs]) < np.mean(crowd_pkt['mcs'][bs]) else crowd_pkt['mcs'][bs]
                            mcs.append(mcs_bs)
                        crowd_pkt['mcs'] = mcs
                        if crowd_counter == pkt['crowd_num']:
                            TTI0.append(crowd_pkt)
                            crowd_counter = 0
                    else:
                        crowd_pkt = pkt
                        crowd_counter += 1

            for pkt in TTI0:
                ue_identifier = self.UE_identifier_counter  # if ue queue has None sit
                self.UE_identifier_counter += 1
                new_ue = UserEquipment(ue_identifier=ue_identifier, traffic_type=pkt['traffic'], t_slot=0,
                                       frequency=self._SLOT_FREQUENCY, init_pkt_=pkt, tolerate=self.tolerate, onGroup=self.onGroup)

                # self.UE_queue.append( new_ue )
                self.UE_queue[np.where(self.UE_queue == None)[0][0]] = new_ue
                self.current_ue_in_queue += 1
                self.entry_sys_ue += 1 * pkt['crowd_num']
                self.total_pkt += 1 * pkt['crowd_num']

                # self.UE_Counter_Of_MCS[new_ue.get_tti_top_mcs()] += 1
                self.UE_Counter_Of_Traffic[new_ue.get_traffic_type()] += 1 * new_ue.group_number
        else:
            for pkt in TTI0_temp:
                ue_identifier = self.UE_identifier_counter # if ue queue has None sit
                self.UE_identifier_counter +=1

                new_ue = UserEquipment(ue_identifier=ue_identifier, traffic_type=pkt['traffic'], t_slot=0, frequency=self._SLOT_FREQUENCY, init_pkt_=pkt, tolerate=self.tolerate, onGroup=self.onGroup)

                # self.UE_queue.append( new_ue )
                self.UE_queue[ np.where(self.UE_queue==None)[0][0] ] = new_ue
                self.current_ue_in_queue += 1
                self.entry_sys_ue +=1
                self.total_pkt += 1

                # self.UE_Counter_Of_MCS[ new_ue.get_tti_top_mcs() ] +=1
                self.UE_Counter_Of_Traffic[ new_ue.get_traffic_type() ] += 1 * new_ue.group_number

    """
    This function manages the state of User Equipment (UE) queue in a simulated system.
    It handles arrivals and departures of UEs, updates statistics, and prepares for the next time slot.

    Functionality:
    - Initialization: Initialize variables and parameters.
    - Clean up: Remove finished UE tasks from the queue and update relevant statistics.
    - Timeout Handling: Handle UEs that have timed out and update statistics accordingly.
    - Update MCS: Update the Modulation and Coding Scheme (MCS) for UEs in the queue for the next time slot.
    - Sensing UEs of Scenario: Retrieve data from an external source and create new UEs based on traffic types and other properties.
    - Update Delay Priority: Update the delay priority for UEs in the queue.
    - Return Minus Reward: Return the calculated minus reward.

    Note: Comments have been added throughout the code to explain each step in detail.
    """
    def sense_input(self, t_slot):
        # Determine the next time slot
        next_slot = t_slot + 1

        # Initialize the minus_reward variable
        minus_reward = 0 # if minus reward < 0, means the ue are timeout who in ue queue
        
        # Clean up finished UE tasks and append them to the 'finish' list
        for i in range(len(self.UE_queue)): # clean empty ue and append into finish
            finish_ue = self.UE_queue[i]
            if finish_ue is None:
                continue
            
            # Check if the UE has no more arrivals and its packet queue is empty
            if not finish_ue.has_more_arrival_period(t_slot=t_slot) and finish_ue.is_pkt_queue_empty():
                # print('UE queue\t',i,'\tassign none')
                finish_ue = self.UE_queue[i]
                
                # Get the minus reward and number of failed packets
                minus_reward, failure_pkt = finish_ue.leave_Sys(t_slot, len([_ for _ in self.UE_queue if _ is not None]))
                self.failure_pkt += failure_pkt
                # self.ep_r += (minus_reward * (failure_pkt + 1))
                
                # Calculate the average minus reward
                minus_reward = ( minus_reward / len([ _ for _ in self.UE_queue if _ is not None]) )
                # Update the minimum reward
                self.min_r = self.min_r if self.min_r < minus_reward else minus_reward
                # self.ep_r += minus_reward

                # Increment traffic counters
                traf_type = int(finish_ue.get_traf_prop(prop_field='traffic'))
                self.traffic_counter[traf_type] += 1 * finish_ue.group_number
                
                # Check if UE satisfaction status is True and update counters accordingly
                if finish_ue.output_satisfaction_status() == True:
                    self.satisfy_ue_times += 1 * finish_ue.group_number
                    # print(finish_ue.group_number)
                    self.satisfy_traffic_counter[traf_type] += 1 * finish_ue.group_number

                # Append finished UE to the 'all_finish_ues' list and mark its slot as None in the queue
                self.all_finish_ues.append(finish_ue)
                #print(t_slot, 'finish_ue: ', hex(id(finish_ue)))
                #self.UE_queue.remove(finish_ue) # modify #
                self.UE_queue[i] = None # for de_queue
                self.current_ue_in_queue -= 1

                # Decrement UE counters
                # self.UE_Counter_Of_MCS[finish_ue.get_tti_top_mcs()] -= 1
                self.UE_Counter_Of_Traffic[finish_ue.get_traffic_type()] -= 1 * finish_ue.group_number

        # Update the list of finished UE counts for each time slot
        self.count_finish_ue_of_tti.append(str(len(self.all_finish_ues)))

        # Clean up timed out UEs
        for i in range(len(self.UE_queue)): # clean timeout ue
            timeout_ue = self.UE_queue[i]

            if timeout_ue is None:
                continue

            if timeout_ue.is_timeout(t_slot=next_slot):
                timeout_ue = self.UE_queue[i]
                m_r, failure_pkt = timeout_ue.leave_Sys(t_slot, len([_ for _ in self.UE_queue if _ is not None]))
                m_r += ( m_r / len([ _ for _ in self.UE_queue if _ is not None]) )
                self.min_r = self.min_r if self.min_r < m_r else m_r
                # self.ep_r+=m_r
                self.failure_pkt += failure_pkt * timeout_ue.group_number

                traf_type = int(timeout_ue.get_traf_prop(prop_field='traffic'))

                self.traffic_counter[traf_type] += 1 * timeout_ue.group_number

                self.all_finish_ues.append(timeout_ue)

                self.UE_queue[i] = None
                self.current_ue_in_queue -= 1

                # self.UE_Counter_Of_MCS[timeout_ue.get_tti_top_mcs()] -= 1
                self.UE_Counter_Of_Traffic[timeout_ue.get_traffic_type()] -= 1 * timeout_ue.group_number

        # Update the MCS for UEs in the queue for the next time slot
        for i in range(len(self.UE_queue)): # update next mcs
            if self.UE_queue[i] is not None:
                self.UE_queue[i].get_mcs(t_slot=next_slot)

        # Sense UEs of scenario
        try: # sensing ue of scenario
            TTI_temp = self.External_Data.pop(0)
            if self.onGroup:
                TTI = []
                crowd_pkt = None
                crowd_counter = 0
                for pkt in TTI_temp:
                    if pkt['crowd'] == -1:
                        TTI.append(pkt)
                    else:
                        if crowd_pkt == None:
                            crowd_pkt = pkt
                            crowd_counter += 1
                        elif pkt['crowd'] == crowd_pkt['crowd']:
                            crowd_counter += 1
                            try:
                                mcs = []
                                for bs in range(cfg.BS_NUM):
                                    mcs_bs = pkt['mcs'][bs] if np.mean(pkt['mcs'][bs]) < np.mean(crowd_pkt['mcs'][bs]) else \
                                    crowd_pkt['mcs'][bs]
                                    mcs.append(mcs_bs)
                                crowd_pkt['mcs'] = mcs
                            except:
                                crowd_pkt['Pos_X'] = pkt['Pos_X']
                                crowd_pkt['Pos_Y'] = pkt['Pos_Y']

                            # print(crowd_counter, pkt['crowd_num'], crowd_counter == int(pkt['crowd_num']))
                            if crowd_counter == int(pkt['crowd_num']):
                                TTI.append(crowd_pkt)
                                crowd_counter = 0
                        else:
                            crowd_pkt = pkt
                            crowd_counter += 1
                for pkt in TTI:
                    # if t_slot != 0:
                    #     print(next_slot, 'TTI', hex(id(pkt)))
                    ue_identifier = self.UE_identifier_counter  # if ue queue has None sit
                    self.UE_identifier_counter += 1
                    new_ue = UserEquipment(ue_identifier=ue_identifier, traffic_type=pkt['traffic'], t_slot=next_slot,
                                           frequency=self._SLOT_FREQUENCY, init_pkt_=pkt, tolerate=self.tolerate,
                                           onGroup=self.onGroup)
                    # if (t_slot != 0):
                    #     print(next_slot, 'new_ue', hex(id(new_ue.pkt_queue)), hex(id(new_ue)))

                    # self.UE_queue.append( new_ue )
                    self.UE_queue[np.where(self.UE_queue == None)[0][0]] = new_ue
                    self.current_ue_in_queue += 1
                    self.entry_sys_ue += 1 * pkt['crowd_num']
                    self.total_pkt += 1 * pkt['crowd_num']

                    # self.UE_Counter_Of_MCS[new_ue.get_tti_top_mcs()] += 1
                    self.UE_Counter_Of_Traffic[new_ue.get_traffic_type()] += 1 * new_ue.group_number
            else:
                for pkt in TTI_temp:
                    ue_identifier = self.UE_identifier_counter  # if ue queue has None sit
                    self.UE_identifier_counter += 1

                    new_ue = UserEquipment(ue_identifier=ue_identifier, traffic_type=pkt['traffic'], t_slot=next_slot,
                                           frequency=self._SLOT_FREQUENCY, init_pkt_=pkt, tolerate=self.tolerate,
                                           onGroup=self.onGroup)

                    self.UE_queue[np.where(self.UE_queue == None)[0][0]] = new_ue
                    self.current_ue_in_queue += 1
                    self.entry_sys_ue += 1
                    self.total_pkt += 1
                    self.entry_sys_ue_in_slot += 1 if 3000 > pkt['arrival_time'][0] else 0

                    # self.UE_Counter_Of_MCS[new_ue.get_tti_top_mcs()] += 1
                    self.UE_Counter_Of_Traffic[new_ue.get_traffic_type()] += 1
        except:
            # print('Error')
            pass

        # Update delay priority for UEs in the queue
        for i in range(len(self.UE_queue)):
            if self.UE_queue[i] is None or self.UE_queue[i].is_pkt_queue_empty():
                continue

            self.UE_queue[i].update_delay_priority(next_slot=next_slot)

        # filter(partial(is_not, None), self.UE_queue)

        return minus_reward

    def leave_sys_all_ue_in_queue(self, t_slot):
        for i in range(len(self.UE_queue)):
            ue = self.UE_queue[i]
            if ue is None:
                continue

            ue.leave_Sys(t_slot, len([_ for _ in self.UE_queue if _ is not None]))
            ue.set_satisfaction(is_satisfaction=False)
            self.all_finish_ues.append(ue)



    def output_deploy_ue(self):
        return self.deploy_ue_in_slot

    def output_pkts_status(self):
        return self.successful_pkt, self.failure_pkt

    def output_serve_status(self):
        return self.total_ue_in_data,  self.entry_sys_ue

    def output_traffic_counter(self):
        # data_rate_qos = np.array([
        #     # np.array([0]),
        #     # np.array([0]),
        #     # np.array([0]),
        #     np.array([ue.get_DataRate_QoS() for ue in self.all_finish_ues if ue.get_traffic_type() == 0]),
        #     np.array([ue.get_DataRate_QoS() for ue in self.all_finish_ues if ue.get_traffic_type() == 1]),
        #     np.array([ue.get_DataRate_QoS() for ue in self.all_finish_ues if ue.get_traffic_type() == 2]),
        #     np.array([ue.get_DataRate_QoS() for ue in self.all_finish_ues if ue.get_traffic_type() == 3]),
        #     np.array([ue.get_DataRate_QoS() for ue in self.all_finish_ues if ue.get_traffic_type() == 4]),
        #     np.array([ue.get_DataRate_QoS() for ue in self.all_finish_ues if ue.get_traffic_type() == 5]),
        #     # np.array([0]),
        #     # np.array([0])
        # ])
        data_rate_qos = [
            np.array([ue.get_DataRate_QoS() for ue in self.all_finish_ues if ue.get_traffic_type() == 0]),
            np.array([ue.get_DataRate_QoS() for ue in self.all_finish_ues if ue.get_traffic_type() == 1]),
            np.array([ue.get_DataRate_QoS() for ue in self.all_finish_ues if ue.get_traffic_type() == 2]),
            np.array([ue.get_DataRate_QoS() for ue in self.all_finish_ues if ue.get_traffic_type() == 3]),
            np.array([ue.get_DataRate_QoS() for ue in self.all_finish_ues if ue.get_traffic_type() == 4]),
            np.array([ue.get_DataRate_QoS() for ue in self.all_finish_ues if ue.get_traffic_type() == 5])
        ]

        mean_data_rate_qos = np.array([
            np.mean(data_rate_qos[0]),
            np.mean(data_rate_qos[1]),
            np.mean(data_rate_qos[2]),
            np.mean(data_rate_qos[3]),
            np.mean(data_rate_qos[4]),
            np.mean(data_rate_qos[5]),

        ])

        std_data_rate_qos = np.array([
            np.std(data_rate_qos[0]),
            np.std(data_rate_qos[1]),
            np.std(data_rate_qos[2]),
            np.std(data_rate_qos[3]),
            np.std(data_rate_qos[4]),
            np.std(data_rate_qos[5]),

        ])

        boundary_data_rate_qos_low = mean_data_rate_qos - std_data_rate_qos
        boundary_data_rate_qos_normal = mean_data_rate_qos
        boundary_data_rate_qos_high = mean_data_rate_qos + std_data_rate_qos

        data_rate_qos_status = np.array([
            [
                len( np.argwhere( data_rate_qos[i] <= boundary_data_rate_qos_low[i] ) ),
                len( np.argwhere( (data_rate_qos[i] > boundary_data_rate_qos_low[i]) & (data_rate_qos[i] <= boundary_data_rate_qos_normal[i]) ) ),
                len( np.argwhere( (data_rate_qos[i] > boundary_data_rate_qos_normal[i]) & (data_rate_qos[i] <= boundary_data_rate_qos_high[i]) ) ),
                len( np.argwhere( data_rate_qos[i] > boundary_data_rate_qos_high[i] ) ),
            ]
            for i in range(len(data_rate_qos))
        ])

        # content percent QoS
        vr_cont = []
        for ue in self.all_finish_ues:
            if ue.get_traffic_type() == 3:
                vr_cont += [ue.get_ContentPercent_QoS()] * ue.group_number

        # content_percent_qos = np.array([
        #     # np.array([0]),
        #     # np.array([0]),
        #     # np.array([0]),
        #     np.array([ue.get_ContentPercent_QoS() for ue in self.all_finish_ues if ue.get_traffic_type() == 0]),
        #     np.array([ue.get_ContentPercent_QoS() for ue in self.all_finish_ues if ue.get_traffic_type() == 1]),
        #     np.array([ue.get_ContentPercent_QoS() for ue in self.all_finish_ues if ue.get_traffic_type() == 2]),
        #     # np.array([ue.get_ContentPercent_QoS() for ue in self.all_finish_ues if ue.get_traffic_type() == 3]),
        #     np.array(vr_cont),
        #     np.array([ue.get_ContentPercent_QoS() for ue in self.all_finish_ues if ue.get_traffic_type() == 4]),
        #     np.array([ue.get_ContentPercent_QoS() for ue in self.all_finish_ues if ue.get_traffic_type() == 5]),
        #     # np.array([0]),
        #     # np.array([0]),
        # ])
        content_percent_qos = [
            np.array([ue.get_ContentPercent_QoS() for ue in self.all_finish_ues if ue.get_traffic_type() == 0]),
            np.array([ue.get_ContentPercent_QoS() for ue in self.all_finish_ues if ue.get_traffic_type() == 1]),
            np.array([ue.get_ContentPercent_QoS() for ue in self.all_finish_ues if ue.get_traffic_type() == 2]),
            np.array([ue.get_ContentPercent_QoS() for ue in self.all_finish_ues if ue.get_traffic_type() == 3]),
            np.array([ue.get_ContentPercent_QoS() for ue in self.all_finish_ues if ue.get_traffic_type() == 4]),
            np.array([ue.get_ContentPercent_QoS() for ue in self.all_finish_ues if ue.get_traffic_type() == 5])
        ]

        vr_cont = list(vr_cont)
        vr = [str(i) for i in vr_cont]
        vr_cont = '{d}\n'.format(d=','.join(vr))
        cfg.written_to_file(cfg.DEFAULT_OUTPUT_FILE_PATH + 'content.txt', vr_cont, mode='a')
        cfg.written_to_file(cfg.DEFAULT_OUTPUT_FILE_PATH + 'content.txt', '\n', mode='a')

        mean_content_percent_qos = np.array([
            np.mean(content_percent_qos[0]),
            np.mean(content_percent_qos[1]),
            np.mean(content_percent_qos[2]),
            np.mean(content_percent_qos[3]),
            np.mean(content_percent_qos[4]),
            np.mean(content_percent_qos[5]),
        ])
        std_content_percent_qos = np.array([
            np.std(content_percent_qos[0]),
            np.std(content_percent_qos[1]),
            np.std(content_percent_qos[2]),
            np.std(content_percent_qos[3]),
            np.std(content_percent_qos[4]),
            np.std(content_percent_qos[5]),
        ])

        boundary_content_percent_qos_low = mean_content_percent_qos - std_content_percent_qos
        boundary_content_percent_qos_normal = mean_content_percent_qos
        boundary_content_percent_qos_high = mean_content_percent_qos + std_content_percent_qos

        content_percent_qos_status = np.array([
            [
                len(np.argwhere(content_percent_qos[i] <= boundary_content_percent_qos_low[i])),
                len(np.argwhere((content_percent_qos[i] > boundary_content_percent_qos_low[i]) & (
                        content_percent_qos[i] <= boundary_content_percent_qos_normal[i]))),
                len(np.argwhere((content_percent_qos[i] > boundary_content_percent_qos_normal[i]) & (
                        content_percent_qos[i] <= boundary_content_percent_qos_high[i]))),
                len(np.argwhere(content_percent_qos[i] > boundary_content_percent_qos_high[i])),
            ]
            for i in range(len(content_percent_qos))
        ])

        np_traffic_type = np.array([
            self.traffic_counter[0],
            self.traffic_counter[1],
            self.traffic_counter[2],
            # 0,0,0,
            self.traffic_counter[3],
            # 0,0
            self.traffic_counter[4],
            self.traffic_counter[5],
        ])

        return np_traffic_type.astype(str), mean_data_rate_qos.astype(str), std_data_rate_qos.astype(str), \
               data_rate_qos_status.astype(str), mean_content_percent_qos.astype(str), std_content_percent_qos.astype(str), \
               content_percent_qos_status.astype(str), data_rate_qos, content_percent_qos
    
    def output_scenario_traffic_counter(self):
        return self.scenario_traffic_counter

    def output_scenario_length(self):
        return len(self.External_Data)

    def output_throughput(self):

        np_traffic_throughput= np.array([
            sum([ue.output_throughput() for ue in self.all_finish_ues if ue.get_traffic_type() == 0]),
            sum([ue.output_throughput() for ue in self.all_finish_ues if ue.get_traffic_type() == 1]),
            sum([ue.output_throughput() for ue in self.all_finish_ues if ue.get_traffic_type() == 2]),
            sum([ue.output_throughput() for ue in self.all_finish_ues if ue.get_traffic_type() == 3]),
            sum([ue.output_throughput() for ue in self.all_finish_ues if ue.get_traffic_type() == 4]),
            sum([ue.output_throughput() for ue in self.all_finish_ues if ue.get_traffic_type() == 5]),
        ])

        throughput_finish = sum(np_traffic_throughput)
        return throughput_finish, np_traffic_throughput.astype(str)

    def output_after_slot(self):
        user_in_slot = sum([ue.get_after_slot() for ue in self.all_finish_ues])
        return user_in_slot

    def output_ep_r(self):
        ep_r, min_r = self.ep_r, self.min_r
        # self.ep_r = 0
        return ep_r, min_r

    def output_empty_rbs(self):
        return self.empty_rbs_has_packet, self.empty_rbs_no_packet

    def output_choose_action_times(self):
        return self.choose_action_times

    def output_counter_finish_ue_of_tti(self):
        return self.count_finish_ue_of_tti

    def output_ue_satisfication_status(self):
        return self.satisfy_ue_times, [
            # '0','0','0',
            str(self.satisfy_traffic_counter[0]),
            str(self.satisfy_traffic_counter[1]),
            str(self.satisfy_traffic_counter[2]),
            str(self.satisfy_traffic_counter[3]),
            str(self.satisfy_traffic_counter[4]),
            str(self.satisfy_traffic_counter[5]),
            # '0','0'
        ]


    """
    Record the number of times the current chosen action has been selected.
    Update the count of chosen actions in the dictionary self.choose_action_times.

    Parameters:
    - chosen_action (any): The currently chosen action to be recorded/updated in the dictionary.

    Description:
    - If the chosen_action is already present in self.choose_action_times, increment its count by 1.
    - If the chosen_action is not in self.choose_action_times, add it to the dictionary with a count of 1.

    Returns:
    - None
    """
    def set_choosen_action(self, choose_action):
        if choose_action in self.choose_action_times:
            # Increment the count if the chosen_action is already in the dictionary
            self.choose_action_times[choose_action] += 1
        else:
            # Add the chosen_action to the dictionary with a count of 1 if it is not present
            self.choose_action_times[choose_action] = 1

    def get_successful_pkt(self):
        return sum([ue.get_successful_pkt() for ue in self.all_finish_ues])

    def get_timeout_pkt(self):
        return sum([ue.get_timeout_pkt() for ue in self.all_finish_ues])

    def get_requirement_pkt(self):
        return sum([ue.get_requirement_pkt() for ue in self.all_finish_ues])

class Viewer(pyglet.window.Window):

    __SHIFT = 16  # pixels

    def __init__(self, RRM):
        super(Viewer, self).__init__(width=640, height=768, resizable=False, caption='RRM', vsync=False)
        pyglet.gl.glClearColor(1, 1, 1, 1)

        self.RRM = RRM
        self.UES_COLOR = cfg.UES_COLOR

        self.batch = pyglet.graphics.Batch()  # display whole batch at once
        self.RBS = []

        # build and draw rect
        for x in range(len(RRM)) :
            slot = RRM[x]
            for y in range(len(slot)):
                #rb = int(slot[y])
                rb = int(slot[y]) if 0 <= slot[y] < len(self.UES_COLOR) else 0 #add
                self.RBS.append(
                    self.batch.add(
                        4, pyglet.gl.GL_QUADS, None,  # 4 corners
                        ('v2f', [(x + 0) * self.__SHIFT , (y + 0) * self.__SHIFT,  # location
                                 (x + 0) * self.__SHIFT , (y + 1) * self.__SHIFT,
                                 (x + 1) * self.__SHIFT , (y + 1) * self.__SHIFT,
                                 (x + 1) * self.__SHIFT , (y + 0) * self.__SHIFT]),
                        ('c3B', self._color_str_to_rgb_tuple(self.UES_COLOR[rb])  * 4)
                    )  # color
                )


        # build and draw line
        for c in range(0, cfg.SLOTS * self.__SHIFT, self.__SHIFT):
            x0, y0, x1, y1 = c, 0, c, cfg.PRBS * self.__SHIFT
            self.RBS.append(
                self.batch.add(
                    2, pyglet.gl.GL_LINES, None,
                    ('v2f', [x0, y0,  # location
                             x1, y1]),
                    ('c3B', self._color_str_to_rgb_tuple('black') * 2)
                )
            )

        for r in range(0, cfg.PRBS * self.__SHIFT, self.__SHIFT):
            x0, y0, x1, y1 = 0, r, cfg.PRBS * self.__SHIFT, r
            self.RBS.append(
                self.batch.add(
                    2, pyglet.gl.GL_LINES, None,
                    ('v2f', [x0, y0,  # location
                             x1, y1]),
                    ('c3B', self._color_str_to_rgb_tuple('black') * 2)
                )
            )

    def reset(self):
        for i in range(cfg.SLOTS * cfg.PRBS):
            self.RBS[i].colors = self._color_str_to_rgb_tuple(self.UES_COLOR[0]) * 4


    def render(self):
        self.switch_to()
        self.dispatch_events()
        self.dispatch_event('on_draw')
        self.flip()

    def on_draw(self):
        self.clear()
        self.batch.draw()

    def update_slot(self, t, resource_blocks):
        if resource_blocks is not None:
            slot = t * cfg.PRBS
            for y in range(len(resource_blocks)):
                rb = int(resource_blocks[y])
                self.RBS[ slot + y ].colors = self._color_str_to_rgb_tuple(self.UES_COLOR[rb]) * 4

    def _color_str_to_rgb_tuple(self, color_str):
        c = Color(color_str)
        t_rgb = tuple([int(i*255) for i in list(c.get_rgb())])
        return t_rgb


if __name__ == '__main__':
    env = RRMEnv(onTrain=True)
    env.render()
    s = env.reset()


