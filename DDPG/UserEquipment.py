import MCS as mcs
import Configurations as cfg
import traceback
import numpy as np
import pandas as pd
import channel_model as ch

class UserEquipment(object) :

    def __del__(self):
        self._id = None
        self.t_slot = None
        self.is_satisfy = None
        self.throughput = None
        self.entry_sys_slot = None
        self.leave_sys_ues = None
        self.leave_sys_slot = None
        self._traf = None
        self.pkt_queue = None
        self._prev_20_slot_alloc = None
        self._prev_20_slot_anchor = None
        self._buffer_status = None
        self._traffic_type = None
        self._mcs = None
        self._delay_priority = None
        self.duration = None
        self.mcs_list = None
        self.tti_top_mcs = None
        self.top_mcs_index = None
        self.alloc_efficiency = None
        self.successful_packet = None
        self.timeout_packet = None
        self.len_requirement_packet = None
        self.DataRateQoS = None
        self.ContentPercentQos = None
        self.first_allocate_slot = None
        self.final_allocate_slot = None
        self.is_first_allocate = None
        self.proportion_channel_quality = None
        self.proportion_allocated_data =None
        self.group_number = None
        self.group = None


    def __init__(self, ue_identifier, traffic_type, t_slot, frequency=1, init_pkt_={}, tolerate=0, onGroup=False):
        self._id = ue_identifier
        self.t_slot = t_slot
        self.is_satisfy = True
        self.throughput = 0.
        self.entry_sys_slot = t_slot
        self.leave_sys_slot = t_slot
        self.leave_sys_ues = 0
        self._delay_priority = 0
        self.tolerate = tolerate
        self.duration = 0
        self.mcs_list = []
        self.tti_top_mcs = [-1 for _ in range(cfg.BS_NUM)]
        self.top_mcs_index = None
        self.pos_x = 0
        self.pos_y = 0
        self.alloc_efficiency = -1
        self.pkt_queue = []
        self._prev_20_slot_alloc = [0] * cfg.SLOTS
        self._prev_20_slot_anchor = 0
        self._buffer_status = 0
        self._mcs = None
        self.successful_packet = 0
        self.successful_packet_more_100slot = 0
        self.timeout_packet = 0
        self.len_requirement_packet = len(init_pkt_['arrival_time']) + 1
        self.pk = init_pkt_['arrival_time']
        self.pk = pd.DataFrame({'arrival_time':self.pk})
        self.len_requirement_packet_more_100slot = 0
        # self.len_requirement_packet_more_100slot = len(self.pk['arrival_time'][self.pk['arrival_time'] >= 1000]) - len(self.pk['arrival_time'][self.pk['arrival_time'] >= 3000])
        # self.len_requirement_packet_more_100slot += 1 if self.pk['arrival_time'][0] > 1000 else 0
        # print(self.len_requirement_packet_more_100slot)
        self.DataRateQoS = 0
        self.ContentPercentQos = 0
        self.first_allocate_slot = 0
        self.final_allocate_slot = 0
        self.is_first_allocate = False
        self.proportion_channel_quality = 0
        self.proportion_allocated_data = 0
        self.group_number = 0
        self.group = -1
        self.onGroup = onGroup
        self.in_bs = -1
        self.in_after_slot = 0

        if ue_identifier > -1:
            self.duration = init_pkt_['duration']
            self.group = init_pkt_['crowd'] if self.onGroup else -1
            self.group_number = init_pkt_['crowd_num'] if self.onGroup else 1
            try:
               # print('h1')
                self.pos_x = init_pkt_['Pos_X']
                self.pos_x = np.array(self.pos_x)
                self.pos_y = init_pkt_['Pos_Y']
                self.pos_y = np.array(self.pos_y)
                if 'mcs' in init_pkt_ and len(init_pkt_['mcs']) > 0:
                    self.mcs_list = init_pkt_['mcs']
                    print(f"UE{ue_identifier}: Using Sionna MCS (Sionna_ID={init_pkt_.get('sionna_ue_id')})")
                else:
                    self.mcs_list = self.set_mcs_2(t_slot=t_slot, bs_pos=cfg.Bs_Pos)
                    print(f"UE{ue_identifier}: Fallback to set_mcs_2()")
            except:
                # print('h2')
                print(f"UE{ue_identifier}: Error reading coords, using CSV MCS")
                self.mcs_list = init_pkt_['mcs']
            # rand_index = np.random.randint(len(self.mcs_list))
            # top_mcs = self.mcs_list[rand_index] if self.mcs_list[rand_index] <= max(cfg.MCS_INDEX_TABLE) else max(cfg.MCS_INDEX_TABLE)
            # print(self.mcs_list)
            # print(self.mcs_list[4][ t_slot - self.entry_sys_slot ])
            _init_offset = max(0, min(t_slot - self.entry_sys_slot,
                                      min(len(self.mcs_list[bs]) - 1 for bs in range(cfg.BS_NUM))))
            self.tti_top_mcs = [self.mcs_list[bs][_init_offset] for bs in range(cfg.BS_NUM)]
            self._mcs, self.top_mcs_index = mcs.gen_mcs_by_assign_top_mcs(top_mcs=self.tti_top_mcs,prev_mcs_index=None)
            # mcs_TBS = [cfg.MCS_INDEX_TABLE[i]['dl_size'] for i in self._mcs]
            # avg_mcs_tbs = sum(mcs_TBS) / len(mcs_TBS)
            # self.proportion_channel_quality = cfg.PROPORTION_CHANNEL_QUALITY_ALPHA * self.proportion_channel_quality + (1 - cfg.PROPORTION_CHANNEL_QUALITY_ALPHA) * avg_mcs_tbs




            self._traffic_type = traffic_type

            self._traf = cfg.Traffics.traffic(traff_cls='BaseTraffic')
            # if(t_slot != 0):
            #     print(t_slot, 'self._traf', self._traf)
            new_pkt = self._traf.init_packet(t_slot=t_slot, init_pkt_=init_pkt_)
            # if(t_slot != 0):
            #     print(t_slot, 'init_packet', hex(id(init_pkt_)), hex(id(new_pkt)))
            self._en_queue(new_pkt, t_slot=t_slot)

            self.proportion_allocated_data = cfg.PROPORTION_CHANNEL_QUALITY_ALPHA * self.proportion_allocated_data + (1 - cfg.PROPORTION_CHANNEL_QUALITY_ALPHA) * (self._buffer_status / self.get_traf_prop(prop_field='data_rate') )
        else :
            self._traf = cfg.Traffics.traffic(traff_cls='BaseTraffic')
            self._traf.init_packet(t_slot=t_slot, init_pkt_=init_pkt_)

    def get_successful_pkt(self):
        return self.successful_packet

    def get_timeout_pkt(self):
        return self.timeout_packet

    def get_requirement_pkt(self):
        return self.len_requirement_packet


    def _en_queue(self, pkt, t_slot):
        pkt['alloc_data'] = 0
        pkt['entry_slot'] = t_slot

        if pkt['entry_slot'] >= 1000:
            self.in_after_slot = 1

        self.pkt_queue.append(pkt)
        # if t_slot != 0:
        #     print(t_slot, 'append', hex(id(self.pkt_queue)), hex(id(pkt)))
        self._buffer_status = sum( [ pkt['data_remaining'] for pkt in self.pkt_queue])

    def _de_queue(self, t_slot):
        failure_pkt = 0
        successful_pkt = 0
        try:
            timeout_packet = []
            for pkt in self.pkt_queue:
                if pkt['data_remaining'] <= 0:
                    if (pkt['entry_slot'] + (pkt['latency'] / cfg.MS_PER_SLOT)) < t_slot:
                        # failure pkt
                        failure_pkt += 1
                        self.tolerate -= 1
                        if pkt['entry_slot'] >= 1000:
                            self.len_requirement_packet_more_100slot += 1
                        # self.is_satisfy = True if self.tolerate > -1 else False
                        pkt['data_remaining'] = pkt['packet_size']
                        timeout_packet.append(pkt)
                    else:
                        successful_pkt += 1
                        if pkt['entry_slot'] >= 1000:
                            # print('entry', pkt['entry_slot'])
                            self.len_requirement_packet_more_100slot += 1
                            self.successful_packet_more_100slot += 1
                        self.set_final_allocated_slot(t_slot=t_slot)

                    self.pkt_queue.remove(pkt)

            if len(self.pkt_queue) > 0:
                self._delay_priority = t_slot - (self.pkt_queue[0]['entry_slot'] + (self.pkt_queue[0]['latency'] / cfg.MS_PER_SLOT) )
            else:
                self._delay_priority = 0

            self.timeout_packet += failure_pkt
            self.successful_packet += successful_pkt

        except:
            traceback.print_exc()
            failure_pkt = 0
            successful_pkt = 0
            raise BaseException
        finally:
            # print(self.len_requirement_packet_more_100slot)
            # print('final')
            # if self.successful_packet - self.successful_packet_more_100slot != 0:
            #     print('success', self.successful_packet - self.successful_packet_more_100slot)
            return failure_pkt, successful_pkt

    def de_queue_2(self, t_slot, scenario_time):
        failure_pkt = 0
        successful_pkt = 0
        r = 0
        a = 0
        try:
            timeout_packet = []
            for pkt in self.pkt_queue:
                print(len(self.pkt_queue))
                if (pkt['entry_slot'] + (pkt['latency'] / cfg.MS_PER_SLOT)) < t_slot:
                    r += self.calculate_reward_3(t_slot=t_slot, pkt=pkt)
                    failure_pkt += 1
                    self.tolerate -= 1
                    if pkt['entry_slot'] >= 1000:
                        self.len_requirement_packet_more_100slot += 1
                    # self.is_satisfy = True if self.tolerate > -1 else False
                    pkt['data_remaining'] = pkt['packet_size']
                    timeout_packet.append(pkt)
                    self.pkt_queue.remove(pkt)
                elif pkt['data_remaining'] <= 0:
                    print('suc')
                    # r += self.calculate_reward_3(t_slot=t_slot, pkt=pkt)
                    successful_pkt += 1
                    if pkt['entry_slot'] >= 1000:
                        # print('entry', pkt['entry_slot'])
                        self.len_requirement_packet_more_100slot += 1
                        self.successful_packet_more_100slot += 1
                    self.set_final_allocated_slot(t_slot=t_slot)
                    self.pkt_queue.remove(pkt)
                elif t_slot == scenario_time:
                    r += self.calculate_reward_3(t_slot=t_slot, pkt=pkt)
                else:
                    a += 1
                    print(a)


            if len(self.pkt_queue) > 0:
                self._delay_priority = t_slot - (self.pkt_queue[0]['entry_slot'] + (self.pkt_queue[0]['latency'] / cfg.MS_PER_SLOT) )
            else:
                self._delay_priority = 0

            self.timeout_packet += failure_pkt
            self.successful_packet += successful_pkt

        except:
            traceback.print_exc()
            failure_pkt = 0
            successful_pkt = 0
            raise BaseException
        finally:
            # print(self.len_requirement_packet_more_100slot)
            # print('final')
            # if self.successful_packet - self.successful_packet_more_100slot != 0:
            #     print('success', self.successful_packet - self.successful_packet_more_100slot)
            return r, failure_pkt, successful_pkt

    def fit_data(self, fit_size, t_slot):

        fited_size = 0
        to_fit_size = fit_size
        pkt_index = 0

        all_remaining_data = 0

        while pkt_index < len(self.pkt_queue) and to_fit_size > 0:
            self.pkt_queue[pkt_index]['alloc_data'] = 0
            pkt = self.pkt_queue[pkt_index]
            pkt_remaining = pkt['data_remaining']

            if pkt_remaining <= 0:
                pkt_index = pkt_index + 1
                continue

            self.set_first_allocate_slot(t_slot=t_slot)
            all_remaining_data += pkt_remaining

            if pkt_remaining <= to_fit_size:
                to_fit = to_fit_size - pkt_remaining
                fited_size = fited_size + self.pkt_queue[pkt_index]['data_remaining']
                self.pkt_queue[pkt_index]['alloc_data'] = pkt_remaining
                self.pkt_queue[pkt_index]['data_remaining'] = 0
            else:
                to_fit = 0
                fited_size = fited_size + to_fit_size
                self.pkt_queue[pkt_index]['alloc_data'] = to_fit_size
                self.pkt_queue[pkt_index]['data_remaining'] = self.pkt_queue[pkt_index]['data_remaining'] - to_fit_size


            to_fit_size = to_fit
            self.pkt_queue[pkt_index]['data_remaining'] = self.pkt_queue[pkt_index]['data_remaining'] if self.pkt_queue[pkt_index]['data_remaining'] > 0 else 0
            pkt_index = pkt_index + 1

        all_allocated_data = fited_size

        self.alloc_efficiency = ( all_allocated_data / all_remaining_data) - 1 if all_remaining_data > 0 else 0
        self.proportion_allocated_data = cfg.PROPORTION_CHANNEL_QUALITY_ALPHA * self.proportion_allocated_data + (1 - cfg.PROPORTION_CHANNEL_QUALITY_ALPHA) * (self._buffer_status / self.get_traf_prop(prop_field='data_rate') )

        self._buffer_status = sum([pkt['data_remaining'] for pkt in self.pkt_queue])
        self._prev_20_slot_alloc[self._prev_20_slot_anchor] = fited_size
        self._prev_20_slot_anchor = (self._prev_20_slot_anchor+1) % cfg.SLOTS
        self.throughput += fited_size

        return fited_size

    def calculate_reward(self, t_slot):

        Mean_Arrival = self.get_traf_prop(prop_field='mean_arrival_period')
        Packet_Size = self.get_traf_prop(prop_field='packet_size')
        G = Packet_Size / Mean_Arrival
        # print('G', G)

        CountTTI = (t_slot - self.entry_sys_slot) + 1
        alloc_efficiency = sum( [ pkt['packet_size'] - (pkt['data_remaining'] if pkt['data_remaining'] >= 0 else 0) for pkt in self.pkt_queue if t_slot >= pkt['entry_slot'] ] )

        reward_left_part = (alloc_efficiency / (CountTTI * G)) - 1

        GBR = self.get_traf_prop(prop_field='GBR')
        Data_Rate = self.get_traf_prop(prop_field='data_rate')

        reward_right_part = (1 + (cfg.GBR_ALPHA * (GBR / Data_Rate)))

        r = reward_left_part * reward_right_part

        """


        Data_Rate = self.get_traf_prop(prop_field='data_rate')

        GBR = self.get_traf_prop(prop_field='GBR')
        reward_right_part = (1 + (cfg.GBR_ALPHA * (GBR / Data_Rate)))


        # self.alloc_efficiency = (all_allocate_data / all_remaining_data) - 1  which compute formula in fit_data function
        r = self.alloc_efficiency * reward_right_part
        """

        failure_pkt, successful_pkt = self._de_queue(t_slot=t_slot)

        return r, failure_pkt, successful_pkt

    """
    Calculate the reward for the UE based on certain traffic properties and system status.

    Parameters:
        - t_slot: Current time slot.

    Returns:
        Tuple containing:
        - reward: Calculated reward.
        - failure_pkt: Number of failed packets.
        - successful_pkt: Number of successfully transmitted packets.
    """
    def calculate_reward_2(self, t_slot):
        # Extract traffic properties
        Mean_Arrival = self.get_traf_prop(prop_field='mean_arrival_period')
        Packet_Size = self.get_traf_prop(prop_field='packet_size')
        G = Packet_Size / Mean_Arrival

        # Count TTI (Transmission Time Interval)
        CountTTI = (t_slot - self.entry_sys_slot) + 1
        
        # Calculate allocation efficiency
        alloc_efficiency = sum( [ pkt['packet_size'] - (pkt['data_remaining'] if pkt['data_remaining'] >= 0 else 0) for pkt in self.pkt_queue if t_slot >= pkt['entry_slot'] ] )

        # Calculate allocated data and remaining data
        alloc_data = sum([pkt['alloc_data'] for pkt in self.pkt_queue if t_slot >= pkt['entry_slot']])
        data_reamining = sum([pkt['data_remaining'] + pkt['alloc_data'] for pkt in self.pkt_queue if t_slot >= pkt['entry_slot']])

        # Calculate the left part of the reward
        reward_left_part = (alloc_data / data_reamining) - 1 # reward_left_part = (alloc_efficiency / (CountTTI * G)) - 1

        # Extract GBR (Guaranteed Bit Rate) and Data Rate properties
        GBR = self.get_traf_prop(prop_field='GBR')
        Data_Rate = self.get_traf_prop(prop_field='data_rate')

        # Calculate the right part of the reward
        if GBR > alloc_data and GBR != 0:
            reward_right_part = (1.5 - (cfg.GBR_ALPHA * (alloc_data / GBR)))
        else:
            reward_right_part = 1

        # Calculate the final reward
        reward = reward_left_part * reward_right_part

        # Dequeue packets and count failures and successes
        failure_pkt, successful_pkt = self._de_queue(t_slot=t_slot)

        # Return the calculated reward and packet statistics
        return reward, failure_pkt, successful_pkt

    def calculate_reward_3(self, t_slot, pkt):

        Mean_Arrival = self.get_traf_prop(prop_field='mean_arrival_period')
        Packet_Size = self.get_traf_prop(prop_field='packet_size')
        G = Packet_Size / Mean_Arrival

        alloc_data = pkt['alloc_data']
        data_reamining = pkt['data_remaining'] + pkt['alloc_data']
        # print('remaining', data_reamining)
        # print('alloc', alloc_data)
        # print('a/r', alloc_data / data_reamining)

        # reward_left_part = (alloc_efficiency / (CountTTI * G)) - 1
        if data_reamining != 0:
            reward_left_part = (alloc_data / data_reamining) - 1
        else:
            reward_left_part = 0

        GBR = self.get_traf_prop(prop_field='GBR')
        # print('GBR', GBR)
        # print('Alloc', alloc_data)
        Data_Rate = self.get_traf_prop(prop_field='data_rate')
        if GBR > alloc_data and GBR != 0:
            reward_right_part = (1.5 - (cfg.GBR_ALPHA * (alloc_data / GBR)))
        else:
            reward_right_part = 1

        r = reward_left_part * reward_right_part

        return r

    def set_mcs(self, t_slot, list_mcs_index):
        t_slot = t_slot % cfg.SLOTS
        self._mcs[t_slot] = list_mcs_index

    def set_mcs_2(self, t_slot, bs_pos):
        # print(np.sqrt((self.pos_x[int((t_slot - self.entry_sys_slot)//1000)] - bs_pos[0][0])**2 + (self.pos_y[int((t_slot - self.entry_sys_slot)//1000)] - bs_pos[0][1])**2))
        t_slot_ = t_slot % cfg.SLOTS
        mcs_bs = []
        for i in range(cfg.BS_NUM):
            Dis = np.sqrt((self.pos_x - bs_pos[i][0])**2 + (self.pos_y - bs_pos[i][1])**2)/1000
            Dis2SNR = ch.DistanceToSNR(d=Dis)
            SNR2MCS = ch.toMCS(Dis2SNR)
            MCS = []
            for j in range(self.duration // 1000 + 1):
                 MCS += [int(SNR2MCS[j])] * 1000
            mcs_bs.append(MCS)
        # print(mcs_bs)
        return mcs_bs

    def get_mcs(self, t_slot):
        if self.t_slot < t_slot :
            # matrix_minus = [1] * len(mcs_list)
            # mcs_list = list(map(lambda x : x[0] - x[1], zip(mcs_list, matrix_minus)))
            # rand_index = np.random.randint(len(self.mcs_list))
            # top_mcs = self.mcs_list[rand_index] if self.mcs_list[rand_index] <= max(cfg.MCS_INDEX_TABLE) else max(cfg.MCS_INDEX_TABLE)
            try:
                offset = t_slot - self.entry_sys_slot
                max_idx = min(len(self.mcs_list[bs]) - 1 for bs in range(cfg.BS_NUM))
                offset = min(offset, max_idx)  # clamp: UE 存活超過 duration 時重用最後一筆 MCS
                self.tti_top_mcs = [self.mcs_list[bs][offset] for bs in range(cfg.BS_NUM)]

                new_mcs, self.top_mcs_index = mcs.gen_mcs_by_assign_top_mcs(top_mcs=self.tti_top_mcs, prev_mcs_index=self.top_mcs_index)
                if new_mcs is not None:
                    self._mcs = new_mcs
                    # mcs_TBS = [cfg.MCS_INDEX_TABLE[i]['dl_size'] for i in self._mcs]
                    # avg_mcs_tbs = sum(mcs_TBS) / len(mcs_TBS)
                    # self.proportion_channel_quality = cfg.PROPORTION_CHANNEL_QUALITY_ALPHA * self.proportion_channel_quality + (1 - cfg.PROPORTION_CHANNEL_QUALITY_ALPHA) * avg_mcs_tbs

                self.t_slot = t_slot
            except:
                print('error ue ', self._id, '\tt_slot\t', t_slot,'\tentry\t',self.entry_sys_slot,'\tlen mcs list\t',len(self.mcs_list) )
                raise
        return self._mcs

    def get_traf_prop(self, prop_field):
        # if prop_field in ['entry_slot', 'data_remaining'] :
        #     return self.pkt_queue[0][prop_field]
        # else :
        #     return self._traf.get_prop(prop_field=prop_field)
        return self._traf.get_prop(prop_field=prop_field)

    # def set_prop(self, prop_field, value):
    #     return self._traf.set_prop(prop_field=prop_field, value=value)

    def get_buffer_status(self):
        return self._buffer_status

    def get_identifier(self):
        return self._id

    def bs_get_avg_TBS(self, bs_mcs_index):
        mcs_TBS = [ cfg.MCS_INDEX_TABLE[i]['dl_size'] for i in bs_mcs_index ]
        result = sum(mcs_TBS) / len(mcs_TBS)
        return result

    def get_avg_TBS(self, t_slot):
        result = 0
        mcs_index = self.get_mcs(t_slot=t_slot)
        for bs in range(cfg.BS_NUM):
            result += self.bs_get_avg_TBS(mcs_index[bs])

        result /= cfg.BS_NUM

        return result

    def get_bst_cqi(self, t_slot):
        result = np.zeros(cfg.BS_NUM)
        mcs_index = self.get_mcs(t_slot=t_slot)
        for bs in range(cfg.BS_NUM):
            result[bs] = self.bs_get_avg_TBS(mcs_index[bs])
        # print('mcs', result)
        return max(result)

    def get_proportion_fair_channel_quality(self):
        return self.proportion_channel_quality

    def get_proportion_fair_allocated_data(self):
        return self.proportion_allocated_data

    def get_recent_20_slot_alloc(self):
        return sum(self._prev_20_slot_alloc)

    def get_total_pkts(self):
        return len(self._traf.get_prop(prop_field='arrival_time'))

    def get_delay_priority(self):
        return self._delay_priority

    def update_delay_priority(self, next_slot):
        self._delay_priority = next_slot - (self.pkt_queue[0]['entry_slot'] + (self.pkt_queue[0]['latency'] / cfg.MS_PER_SLOT) )
        # self._delay_priority = next_slot - (self.pkt_queue[0]['entry_slot'] + self.get_traf_prop(prop_field='mean_arrival_period'))

    def get_duration(self):
        return self.duration

    def get_ue_entry_slot(self):
        return self.entry_sys_slot

    def get_tti_top_mcs(self):
        return self.tti_top_mcs

    def get_traffic_type(self):
        return int(self._traffic_type)

    def get_DataRate_QoS(self):
        return self.DataRateQoS

    def get_ContentPercent_QoS(self):
        return self.ContentPercentQos

    def get_data_quality_value(self):
        # return self._traf.get_prop(prop_field='data_rate') / ( self._traf.get_prop(prop_field='latency') / cfg.MS_PER_SLOT)
        return 1 / (self._traf.get_prop(prop_field='latency') / cfg.MS_PER_SLOT)

    def get_after_slot(self):
        return self.in_after_slot * self.group_number

    def set_first_allocate_slot(self,t_slot):
        if self.is_first_allocate == False:
            self.is_first_allocate = True
            self.first_allocate_slot = t_slot

    def set_final_allocated_slot(self, t_slot):
        self.final_allocate_slot = t_slot if t_slot > self.final_allocate_slot else self.final_allocate_slot

    def is_someone(self, ue_identifier):
        return self._id is ue_identifier

    def is_timeout(self, t_slot):
        result = (t_slot - self.entry_sys_slot) >= self.duration
        return result

    def has_more_arrival_period(self, t_slot):

        arrival_time_list = self._traf.get_prop(prop_field='arrival_time')
        max_period = max(arrival_time_list) if len(arrival_time_list) > 0 else 0
        result = True if max_period > t_slot else False

        return result

    def is_pkt_queue_empty(self):
        return len(self.pkt_queue) == 0

    def is_next_pkt_arrival(self, t_slot):
        next_slot = t_slot+1
        # an arrival_period unit to present 2 slot
        arrival_time_list = self._traf.get_prop(prop_field='arrival_time')
        result = True if next_slot in arrival_time_list else False
        if result :
            # if t_slot != 0:
            #     print(next_slot, 'is_next_pkt_arrival', hex(id(self._traf.gen_packet(t_slot=next_slot))))
            self._en_queue(self._traf.gen_packet(t_slot=next_slot), t_slot=next_slot)
        return result

    def leave_Sys(self, t_slot, ues):
        self.leave_sys_slot=t_slot
        self.leave_sys_ues=ues

        minus_reward = 0
        failure_pkt = 0
        GBR = self.get_traf_prop(prop_field='GBR') * cfg.KILO  # bps
        Data_Rate = self.get_traf_prop(prop_field='data_rate') * cfg.KILO  # bps

        Mean_Arrival = self.get_traf_prop(prop_field='mean_arrival_period')
        packet_size = self.get_traf_prop(prop_field='packet_size')

        guaranty_bitrate_ = (1 + (cfg.GBR_ALPHA * (GBR / Data_Rate)))

        self.set_final_allocated_slot(t_slot=t_slot)


        for pkt in self.pkt_queue:
            if pkt['data_remaining'] > 0:
                # failure pkt

                failure_pkt += 1

                Mean_Arrival = pkt['mean_arrival_period']
                Packet_Size = pkt['packet_size']

                CountTTI = (t_slot - pkt['entry_slot']) + 1

                time_period = CountTTI / Mean_Arrival

                data_remaining = pkt['data_remaining'] if pkt['data_remaining'] > 0 else 0
                TotalAlloc = Packet_Size - data_remaining

                data_period = (TotalAlloc / Packet_Size) - 1

                reward_left_part = time_period * data_period                

                minus_reward = reward_left_part * guaranty_bitrate_

                self.tolerate -= 1
                # self.is_satisfy = True if self.tolerate > -1 else False


        # Normalize( ContentPercent.Qos, DataRate.Qos )

        # calculate DataRate.Qos

        # data rate QoS
        # self.DataRateQoS = self.successful_packet * packet_size / ( ( ( (self.final_allocate_slot - self.first_allocate_slot) / cfg.MS_PER_SLOT ) + 1 ) * cfg.KILO ) # ms * KILO = sec

        self.DataRateQoS = self.successful_packet * packet_size / ( ( (self.final_allocate_slot - self.first_allocate_slot ) + 1 ) * cfg.MS_PER_SLOT * cfg.KILO)

        # successful packets / total packets => Content rate QoS
        # if GBR > 0 :
        #     self.DataRateQoS = self.DataRateQoS if (packet_size * self.successful_packet) >= GBR else 0

        # calculate ContentPercent.Qos
        self.ContentPercentQos = self.successful_packet / self.len_requirement_packet

        # Is UE Satisfy ?
        if GBR > 0 :
            guaranty_packet_ratio = GBR / Data_Rate
            success_packet_ratio = self.successful_packet / self.len_requirement_packet
            # if self.len_requirement_packet_more_100slot != 0:
            #     success_packet_ratio = self.successful_packet_more_100slot / self.len_requirement_packet_more_100slot
            # else:
            #     success_packet_ratio = 0

            # if (self.successful_packet + self.timeout_packet) != self.len_requirement_packet:
            #     print('total', self.successful_packet + self.timeout_packet)
            #     print('req', self.len_requirement_packet)
            # total_pkt = self.successful_packet + self.timeout_packet

            self.is_satisfy = (success_packet_ratio >= guaranty_packet_ratio)
            # if self.is_satisfy == 1:
            #     print(success_packet_ratio, guaranty_packet_ratio)
        else:
            traffic = self.get_traffic_type()
            QPER = cfg.QOS_PACKET_ERROR_RATE[traffic]
            req_packet_of_data_rate = np.ceil(Data_Rate / packet_size)

            self.is_satisfy = ( (self.len_requirement_packet - self.successful_packet) <= np.ceil(self.len_requirement_packet*QPER) )
            # if self.len_requirement_packet_more_100slot != 0:
            #     self.is_satisfy = ((self.len_requirement_packet_more_100slot - self.successful_packet_more_100slot) <= np.ceil(self.len_requirement_packet_more_100slot * QPER))
            # else:
            #     self.is_satisfy = 0
                # if self.is_satisfy == 1:
                #     print(self.len_requirement_packet_more_100slot, self.successful_packet_more_100slot)

            # self.is_satisfy = ((self.timeout_packet) < (req_packet_of_data_rate * QPER))



        return minus_reward, failure_pkt

    def set_ue_in_bs(self, bs):
        self.in_bs = bs

    def get_ue_bs(self):
        return self.in_bs

    def set_satisfaction(self, is_satisfaction):
        self.is_satisfy = is_satisfaction

    def output_throughput(self):
        return self.throughput * self.group_number

    def output_satisfaction_status(self):
        return self.is_satisfy

    def get_remained_data(self):
        for pkt in self.pkt_queue:
            data_remaining = pkt['data_remaining'] if pkt['data_remaining'] > 0 else 0
        return data_remaining

    def get_throughput(self):
        return self.throughput

    def __str__(self):
        return str(self._traf.props())
