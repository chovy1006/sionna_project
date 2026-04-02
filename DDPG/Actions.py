import traceback
import inspect
import Configurations as cfg
import numpy as np
import ActionUnit as au
import MCS
import re
import json
import operator
import math

class Actions(object):

    def __init__(self, ON_TRAIN, action_mapping_filepath):
        self.ON_TRAIN = ON_TRAIN
        self.action_mapping_filepath = action_mapping_filepath
        self.prefix_method_name = '_' + type(self).__name__
        self._candidate_bitwise_map = {}
        self._mechanism_bitwise_map = {}
        self._alloc_bitwise_map = {}
        self._resource_bitwise_map = {}
        self._candidate = self._all_candidate_actions()
        self._mechanism = self._all_mechanism_actions()
        self._alloc = self._all_alloc_actions()
        self._resource = self._all_resource_actions()
        self._single = self._all_single_actions()
        render_action_set = self._all_action_set()
        self.all_actions = render_action_set
        self._max_ue_in_slot = cfg.MAX_UE_IN_SCHEDULER
        self.action_num = [len(self._candidate), len(self._alloc), len(self._resource)]


    def set_on_train_mode(self, ON_TRAIN):
        self.ON_TRAIN = ON_TRAIN

    def _candidate_channel_quality(self, t_slot, ue_packets, ue_anchor=0):
        source = np.zeros(cfg.MAX_UE_IN_SCHEDULER)
        au_result = au.candidate_channel_quality(input=ue_packets, t_slot=t_slot)
        # print(au_result)
        # for k, v in au_result.items():
        #     source[k] += v
        # print(au_result)
        return self._take_ue(source=au_result, ue_packets=ue_packets)

    # def _candidate_a_channel_quality_fair(self, t_slot, ue_packets, ue_anchor=0):
    #     source = np.zeros(cfg.MAX_UE_IN_SCHEDULER)
    #     au_result = au.candidate_bst_channel_quality(input=ue_packets, t_slot=t_slot)
    #     # print('Result')
    #     # print(au_result)
    #
    #     return self._take_ue(source=au_result, ue_packets=ue_packets)

    def _candidate_inspire_time_priority(self, t_slot, ue_packets, ue_anchor=0):
        source = np.zeros(cfg.MAX_UE_IN_SCHEDULER)
        au_result = au.candidate_delay_priority(input=ue_packets, t_slot=t_slot)
        # for k, v in au_result.items():
        #     source[k] += v
        return self._take_ue(source=au_result, ue_packets=ue_packets)

    def _candidate_group_priority(self, t_slot, ue_packets, ue_anchor=0):
        source = np.zeros(cfg.MAX_UE_IN_SCHEDULER)
        au_result = au.candidate_group_priority(input=ue_packets, t_slot=t_slot)
        # for k, v in au_result.items():
        #     source[k] += v
        return self._take_ue(source=au_result, ue_packets=ue_packets)

    def _candidate_proportion_fair(self, t_slot, ue_packets, ue_anchor=0):
        source = np.zeros(cfg.MAX_UE_IN_SCHEDULER)
        au_result = au.candidate_proportion_fair(input=ue_packets, t_slot=t_slot)
        return self._take_ue(source=au_result, ue_packets=ue_packets)

    def _candidate_first_in(self, t_slot, ue_packets, ue_anchor=0):
        au_result = au.candidate_fifo(input=ue_packets, t_slot=t_slot)
        # for k, v in au_result.items():
        #     source[k] += v
        return self._take_ue(source=au_result, ue_packets=ue_packets)

    def _candidate_remaining_data(self, t_slot, ue_packets, ue_anchor=0):
        au_result = au.candidate_remaining_data(input=ue_packets, t_slot=t_slot)

        return self._take_ue(source=au_result, ue_packets=ue_packets)

    # def _candidate_guaranty_bitrate(self, t_slot, ue_packets, ue_anchor=0):
    #     source = np.zeros(cfg.MAX_UE_IN_SCHEDULER)
    #     au_result = au.candidate_guaranty_bitrate(input=ue_packets, t_slot=t_slot)
    #     return self._take_ue(source=au_result, ue_packets=ue_packets)



    def bs_alloc_packet_size(self, t_slot, candidates, used_gbr=None):
        result = []
        sum_packet_size_requirement = sum( [ ue.get_traf_prop(prop_field='packet_size') for ue in candidates if ue is not None] )

        for ue in candidates:
            if ue is None:
                continue

            ue_identifier = ue.get_identifier()
            pkt_size = ue.get_traf_prop(prop_field='packet_size')
            alloc_TTI =  math.ceil( cfg.PRBS * (pkt_size / sum_packet_size_requirement) )
            result.append({
                ue_identifier : alloc_TTI
            })

        return self._assign_alloc_to_ue(candidates=candidates, alloc_result=result)


    def bs_alloc_latency(self, t_slot, candidates, used_gbr=None):
        result = []
        sum_latency_requirement = sum(
            [ 1 / math.fabs(ue.get_traf_prop(prop_field='latency')) for ue in candidates if ue is not None])

        for ue in candidates:
            if ue is None:
                continue

            ue_identifier = ue.get_identifier()
            latency = 1 / math.fabs(ue.get_traf_prop(prop_field='latency'))
            alloc_TTI = math.ceil(cfg.PRBS * (latency / sum_latency_requirement))
            result.append({
                ue_identifier: alloc_TTI
            })

        return self._assign_alloc_to_ue(candidates=candidates, alloc_result=result)

    def bs_alloc_datarate(self, t_slot, candidates, used_gbr=None):
        result = []
        sum_data_rate_requirement = sum(
            [ue.get_traf_prop(prop_field='data_rate') for ue in candidates if ue is not None])

        for ue in candidates:
            if ue is None:
                continue

            ue_identifier = ue.get_identifier()
            datarate = ue.get_traf_prop(prop_field='data_rate')
            alloc_TTI = math.ceil(cfg.PRBS * (datarate / sum_data_rate_requirement))
            result.append({
                ue_identifier: alloc_TTI
            })
            # print(result)

        return self._assign_alloc_to_ue(candidates=candidates, alloc_result=result)

    def bs_alloc_average(self, t_slot, candidates, used_gbr = None):
        result = []
        total_user = len(candidates)
        PRBS = cfg.PRBS
        average_alloc = PRBS // total_user if total_user != 0 else 0
        PRBS -= average_alloc * total_user
        for ue in candidates:
            if ue is None:
                continue
            ue_identifier = ue.get_identifier()
            if PRBS > 0:
                alloc_TTI = average_alloc + 1
                PRBS -= 1
            else:
                alloc_TTI = average_alloc

            result.append({
              ue_identifier: alloc_TTI
            })

        return self._assign_alloc_to_ue(candidates=candidates, alloc_result=result)

    def bs_alloc_max_satisfy(self, t_slot, candidates, used_gbr=None):
        result = []
        remained_resource = cfg.PRBS

        for ue in candidates:
            if ue is None:
                continue

            ue_identifier = ue.get_identifier()
            mcs_id = ue.get_mcs(t_slot)[ue.get_ue_bs()][0]
            ue_packet_size = ue.get_traf_prop(prop_field='packet_size')
            ue_remained_data = ue.get_remained_data() if ue.get_remained_data() < ue_packet_size else ue_packet_size
            satisfy_resource = math.ceil(ue_remained_data / cfg.MCS_INDEX_TABLE[mcs_id]['dl_size'])

            if remained_resource >= satisfy_resource:
                alloc_TTI = satisfy_resource
            else:
                alloc_TTI = remained_resource

            remained_resource -= remained_resource

            result.append({
                ue_identifier: alloc_TTI
            })
            if remained_resource != 0:
                print(remained_resource)
            if remained_resource == 0:
                break
        # print('result', result)
        return self._assign_alloc_to_ue(candidates=candidates, alloc_result=result)

    def bs_remaining_data(self, t_slot, candidates, used_gbr = None):
        result = []
        remain = [ue.get_remained_data() for ue in candidates if ue is not None]

        # print('remain', remain)
        sum_data_remaining = sum(remain)

        for ue in candidates:
            if ue is None:
                continue

            ue_identifier = ue.get_identifier()
            remain = ue.get_remained_data()
            alloc_TTI = math.floor(cfg.PRBS * (remain / sum_data_remaining))
            result.append({
                ue_identifier: alloc_TTI
            })

        return self._assign_alloc_to_ue(candidates=candidates, alloc_result=result)

    def bs_proportional_fair(self, t_slot, candidates, used_gbr = None):
        result = []
        PRBS = cfg.PRBS
        if candidates is not None:
            alloc = [ue.get_throughput() for ue in candidates if ue is not None]
            for i in range(len(alloc)):
                alloc[i] = 1 if alloc[i] is None else alloc[i]
                alloc[i] = 1 if alloc[i] == 0 else alloc[i]
            mcs = [ue.get_mcs(t_slot)[ue.get_ue_bs()][0] for ue in candidates if ue is not None]
            # print('mcs', mcs)
            # print('alloc', alloc)
            sum_fair = sum(cfg.MCS_INDEX_TABLE[mcs[i]]['dl_size'] / alloc[i] for i in range(len(mcs)))

        for ue in candidates:
            if ue is None:
                continue

            ue_identifier = ue.get_identifier()
            previous_alloc = ue.get_throughput()
            previous_alloc = 1 if previous_alloc is None else previous_alloc
            previous_alloc = 1 if previous_alloc == 0 else previous_alloc
            mcs_id = ue.get_mcs(t_slot)[ue.get_ue_bs()][0]
            fair_weight = cfg.MCS_INDEX_TABLE[mcs_id]['dl_size'] / previous_alloc
            # print('wei', fair_weight)
            # print('sum', sum_fair)
            alloc_TTI = math.floor(cfg.PRBS * (fair_weight / sum_fair)) if sum_fair != 0 else 0
            result.append({
                ue_identifier: alloc_TTI
            })
            PRBS -= alloc_TTI
        i = 0
        while PRBS > 0 and len(result) != 0:
            # print('PRBS', PRBS)
            # print('result', result)
            id = i % len(result)
            result[id][candidates[id].get_identifier()] += 1
            i += 1
            PRBS -= 1

        return self._assign_alloc_to_ue(candidates=candidates, alloc_result=result)

    def bs_delay_first_proportional_fair(self, t_slot, candidates, used_gbr = None):
        result = []
        PRBS = cfg.PRBS
        # print(candidates)
        if len(candidates) != 0:
            alloc_RB = np.zeros(len(candidates))
            alloc = [ue.get_throughput() for ue in candidates if ue is not None]
            for i in range(len(alloc)):
                alloc[i] = 1 if alloc[i] is None else alloc[i]
                alloc[i] = 1 if alloc[i] == 0 else alloc[i]
            mcs = [ue.get_mcs(t_slot)[ue.get_ue_bs()][0] for ue in candidates if ue is not None]
            inspire = [ue.get_delay_priority() for ue in candidates if ue is not None]
            # print('inspire', inspire)
            # print('mcs', mcs)
            # print('alloc', alloc)
            while PRBS > 0:
                utility = [cfg.MCS_INDEX_TABLE[mcs[i]]['dl_size'] * inspire[i] / alloc[i] for i in range(len(mcs))]
                # print('utility', utility)
                get_ue = utility.index(max(utility))
                alloc_RB[get_ue] += 1
                PRBS -= 1
                alloc[get_ue] += cfg.MCS_INDEX_TABLE[mcs[get_ue]]['dl_size']
        i = 0
        for ue in candidates:
            if ue is None:
                continue

            ue_identifier = ue.get_identifier()
            alloc_TTI = int(alloc_RB[i])
            result.append({
                ue_identifier: alloc_TTI
            })
            i += 1
            # PRBS -= alloc_TTI
        # print('result', result)

        return self._assign_alloc_to_ue(candidates=candidates, alloc_result=result)

    # def bs_maximum_rate(self, t_slot, candidates, used_gbr = None):
    #     result = []
    #     PRBS = cfg.PRBS
    #     if candidates is not None:
    #         alloc_RB = np.zeros(len(candidates))
    #         mcs = [ue.get_mcs(t_slot)[ue.get_ue_bs()][0] for ue in candidates if ue is not None]
    #         for _ in range(cfg.PRBS):
    #             utility = [cfg.MCS_INDEX_TABLE[mcs[i]]['dl_size'] for i in range(len(mcs))]
    #             get_ue = utility.index(max(utility))
    #             alloc_RB[get_ue] += 1
    #             PRBS -= 1
    #
    #     i = 0
    #     for ue in candidates:
    #         if ue is None:
    #             continue
    #
    #         ue_identifier = ue.get_identifier()
    #         alloc_TTI = alloc_RB[i]
    #         result.append({
    #             ue_identifier: alloc_TTI
    #         })
    #
    #     return self._assign_alloc_to_ue(candidates=candidates, alloc_result=result)

    # def _alloc_min_guarantee(self, t_slot, candidates, used_gbr=None):
    #     num_ue = 1
    #     ue_anchor = 0
    #     remained_resource = cfg.PRBS
    #     guarantee_resource = math.ceil(0.67 * cfg.PRBS)
    #     min_guarantee_resource = 0
    #     result = []
    #     alloc_candidate = []
    #     min_data_rate = None
    #     avg_cqi = 5
    #
    #     if len(candidates) is not 0:
    #         while 1:
    #             # print('num_ue: ', num_ue, 'ue_anchor: ', ue_anchor, 'candidate: ', len(candidates))
    #             min_data_rate = min(candidates[ue_anchor].get_traf_prop(prop_field='data_rate'), min_data_rate) if min_data_rate is not None else candidates[ue_anchor].get_traf_prop(prop_field='data_rate')
    #             min_guarantee_resource = math.ceil(min_data_rate / (
    #                         self.precoder(precoder)[num_ue][avg_cqi] * cfg.bandwidth * cfg.MILLISECOND / cfg.ANTENNA_NUM))
    #             # print(min_guarantee_resource)
    #
    #             # print('satisfy_resource:', satisfy_resource, 'efficiency: ', self.precoder(precoder)[num_ue][CQI], 'remaining data: ', candidates[i].get_remained_data())
    #             if min_guarantee_resource * num_ue > guarantee_resource or len(candidates) < num_ue + 1:
    #                 remained_resource -= min_guarantee_resource * num_ue
    #                 for i in range(num_ue):
    #                     alloc_candidate.append(candidates[i])
    #                 break
    #
    #             ue_anchor += 1
    #             num_ue += 1
    #
    #         for ue in alloc_candidate:
    #             CQI = ue.get_CQI()
    #             ue_remained_data = ue.get_remained_data()
    #             # print(ue_remained_data)
    #             ue_packet_size = ue.get_traf_prop(prop_field='packet_size')
    #             ue_remained_data = ue_remained_data if ue_remained_data < ue_packet_size else ue_packet_size
    #             rank_resource = math.ceil(ue_remained_data / (
    #                         self.precoder(precoder)[num_ue][CQI] * cfg.bandwidth * cfg.MILLISECOND / cfg.ANTENNA_NUM)) - min_guarantee_resource
    #
    #             if rank_resource <= remained_resource:
    #                 remained_resource -= rank_resource
    #                 alloc_antennas = rank_resource + min_guarantee_resource
    #             else:
    #                 remained_resource -= remained_resource
    #                 alloc_antennas = remained_resource + min_guarantee_resource
    #
    #             result.append({ue.get_identifier(): alloc_antennas})
    #
    #     return self._assign_alloc_to_ue(candidates=candidates, alloc_result=result)

    # def _alloc_packet_size(self, t_slot, candidates_in_bs, used_gbr=None):
    #     alloc_rb = []
    #     for candidates in candidates_in_bs:
    #         alloc_rb.append(self.bs_alloc_packet_size(t_slot, candidates, used_gbr))
    #
    #     return alloc_rb
    # #
    # def _alloc_latency(self, t_slot, candidates_in_bs, used_gbr=None):
    #     alloc_rb = []
    #     for candidates in candidates_in_bs:
    #         alloc_rb.append(self.bs_alloc_latency(t_slot, candidates, used_gbr))
    #
    #     return alloc_rb
    # #
    # def _alloc_datarate(self, t_slot, candidates_in_bs, used_gbr=None):
    #     alloc_rb = []
    #     for candidates in candidates_in_bs:
    #         alloc_rb.append(self.bs_alloc_datarate(t_slot, candidates, used_gbr))
    #
    #     return alloc_rb

    def _alloc_average(self, t_slot, candidates_in_bs, used_gbr=None):
        alloc_rb = []
        for candidates in candidates_in_bs:
            alloc_rb.append(self.bs_alloc_average(t_slot, candidates, used_gbr))

        return alloc_rb

    def _alloc_max_satisfy(self, t_slot, candidates_in_bs, used_gbr=None):
        alloc_rb = []
        for candidates in candidates_in_bs:
            alloc_rb.append(self.bs_alloc_max_satisfy(t_slot, candidates, used_gbr))

        return alloc_rb

    def _alloc_remaining_data(self, t_slot, candidates_in_bs, used_gbr=None):
        alloc_rb = []
        for candidates in candidates_in_bs:
            alloc_rb.append(self.bs_remaining_data(t_slot, candidates, used_gbr))

        return alloc_rb

    def _alloc_proportional_fair(self, t_slot, candidates_in_bs, used_gbr=None):
        alloc_rb = []
        for candidates in candidates_in_bs:
            alloc_rb.append(self.bs_proportional_fair(t_slot, candidates, used_gbr))

        return alloc_rb

    # def _alloc_delay_first_proportional_fair(self, t_slot, candidates_in_bs, used_gbr=None):
    #     alloc_rb = []
    #     for candidates in candidates_in_bs:
    #         alloc_rb.append(self.bs_delay_first_proportional_fair(t_slot, candidates, used_gbr))
    #
    #     return alloc_rb

    def bs_resource_continue_rb_with_min_mcs(self, t_slot, candidates, ue_allocated_rb, bs):
        TTI = np.zeros(cfg.PRBS, dtype=int)
        TTI.fill(-1)
        start_anchor = 0
        throughtput = 0

        # [ { ue_id : allocate_rb }, { ue_id : allocate_rb }, ...]
        for ue in candidates:
            ue_id = ue.get_identifier()
            allocate_rb = ue_allocated_rb[ue_id] if ue_id in ue_allocated_rb else 0

            if allocate_rb == 0:
                continue

            mcs_ = ue.get_mcs(t_slot=t_slot)[bs]

            end_anchor = allocate_rb + start_anchor

            if end_anchor > cfg.PRBS :
                end_anchor = cfg.PRBS

            alloc_TTI_ = mcs_[start_anchor:end_anchor]
            # print('alloc_tti', alloc_TTI_)

            if len(alloc_TTI_) > 0:
                choose_mcs_id = min(alloc_TTI_)
                fit_size = len(alloc_TTI_) * cfg.MCS_INDEX_TABLE[choose_mcs_id]['dl_size']
                # print('f', fit_size)
                # 實際消耗 ue 的 buffer_status, take min mcs index because the allocated resource block perhaps over-head
                fited_size = ue.fit_data(fit_size=fit_size , t_slot=t_slot)
                TTI[start_anchor: end_anchor] = ue_id
                throughtput += fited_size

            if end_anchor is cfg.PRBS:
                break
            else:
                start_anchor = end_anchor


        return TTI, throughtput

    def bs_resource_allocate_efficiency(self, t_slot, candidates, ue_allocated_rb, bs):
        TTI = np.zeros(cfg.PRBS, dtype=int)
        TTI.fill(-1)
        throughtput = 0

        # [ { ue_id : allocate_rb }, { ue_id : allocate_rb }, ...]
        for ue in candidates:

            # if all resource blocks has been used of this TTI, then break channel allcate
            if len(np.where(TTI == -1)[0]) == 0:
                break

            ue_id = ue.get_identifier()
            allocate_rb = ue_allocated_rb[ue_id] if ue_id in ue_allocated_rb else 0

            if allocate_rb == 0:
                continue

            # get non empty resource blocks
            non_empty_resource_blocks, = np.where(TTI > -1)

            # get mcs of ue
            mcs_ = np.array(ue.get_mcs(t_slot=t_slot)[bs])

            # remove non empty resource blocks
            for i in sorted(non_empty_resource_blocks, reverse=True):
                mcs_[i] = -1

            # update allocatre resource blocks
            allocate_rb = allocate_rb if len(np.where(mcs_ > -1)[0]) > allocate_rb else len(np.where(mcs_ > -1)[0])

            # get mcs index by max spatial_efficiency
            mcs_index_set = list(set(mcs_))
            number_of_mcs_index = { mi : len(np.where(mcs_ >= mi)[0]) if len(np.where(mcs_ >= mi)[0]) < allocate_rb else allocate_rb for mi in mcs_index_set if mi > -1}
            find_rb_less_than_alloc_key = [ k for (k,v) in number_of_mcs_index.items() if v < allocate_rb]
            find_mcs_rb_large_than_alloc = [ k for (k,v) in number_of_mcs_index.items() if v >= allocate_rb]

            # rule outs mcs rb less than allocate
            for k in find_rb_less_than_alloc_key:
                del number_of_mcs_index[k]


            mcs_index_set = { mi : ( cfg.MCS_INDEX_TABLE[mi]['dl_size'] * rbs ) if mi > -1 else 0 for (mi,rbs) in number_of_mcs_index.items() }
            max_spatial_efficiency_mcs_index = max(mcs_index_set.items(), key=operator.itemgetter(1))[0]

            chosen_resource_blocks_index = list(np.where(mcs_ >= max_spatial_efficiency_mcs_index)[0])
            take_index_length = len(chosen_resource_blocks_index) if len(chosen_resource_blocks_index) <= allocate_rb else allocate_rb
            take_TTI_index = chosen_resource_blocks_index[:take_index_length]


            fited_size = ue.fit_data( fit_size=mcs_index_set[max_spatial_efficiency_mcs_index], t_slot=t_slot)
            throughtput += fited_size
            TTI[take_TTI_index] = ue_id

        return TTI, throughtput

    def bs_resource_nothing(self, t_slot, candidates, ue_allocated_rb, bs):
        TTI = np.zeros(cfg.PRBS, dtype=int)
        TTI.fill(-1)
        throughtput = 0
        return TTI, throughtput

    def _resource_continue_rb_with_min_mcs(self, t_slot, candidates_in_bs, ue_allocated_rb):
        TTI = []
        throughtput = []
        bs_counter = 0

        for candidates in candidates_in_bs:
            TTI_temp, throughtput_temp = self.bs_resource_continue_rb_with_min_mcs(t_slot, candidates=candidates,
                                                                                          ue_allocated_rb=
                                                                                          ue_allocated_rb[bs_counter],
                                                                                          bs=bs_counter)
            bs_counter += 1
            TTI.append(TTI_temp)
            throughtput.append(throughtput_temp)

        TTI = np.array(TTI)

        return TTI.reshape(-1), sum(throughtput)

    def _resource_allocate_efficiency(self, t_slot, candidates_in_bs, ue_allocated_rb):
        TTI = []
        throughtput = []
        bs_counter = 0

        for candidates in candidates_in_bs:
            TTI_temp, throughtput_temp = self.bs_resource_allocate_efficiency(t_slot, candidates=candidates,
                                                                                   ue_allocated_rb=
                                                                                   ue_allocated_rb[bs_counter],
                                                                                   bs=bs_counter)
            bs_counter += 1
            TTI.append(TTI_temp)
            throughtput.append(throughtput_temp)

        TTI = np.array(TTI)

        return TTI.reshape(-1), sum(throughtput)

    # def _resource_nothing(self, t_slot, candidates_in_bs, ue_allocated_rb):
    #     TTI = []
    #     throughtput = []
    #     bs_counter = 0
    #
    #     for candidates in candidates_in_bs:
    #         TTI_temp, throughtput_temp = self.bs_resource_nothing(t_slot, candidates=candidates,
    #                                                                                ue_allocated_rb=
    #                                                                                ue_allocated_rb[bs_counter],
    #                                                                                bs=bs_counter)
    #         bs_counter += 1
    #         TTI.append(TTI_temp)
    #         throughtput.append(throughtput_temp)
    #
    #     TTI = np.array(TTI)
    #
    #     return TTI.reshape(-1), sum(throughtput)

    def _take_ue(self, source, ue_packets):

        # print('_take_ue source : \t', source)

        # source[ue_identifier-1] = sorted_source
        result = []

        ues = {ue.get_identifier() : ue for ue in ue_packets}

        ue_ids = ues.keys()

        # source_index = { index : source[index] for index in range(len(source))}

        sorted_item = [ (k, source[k]) for k in sorted(source, key=source.get, reverse=True) ]
        # print(sorted_item)

        for item in sorted_item:
            if item[0] in ue_ids:
                result.append( ues[item[0]] )

        len_candidate = self._max_ue_in_slot if self._max_ue_in_slot < len(source) else len(source)
        result = result[:len_candidate]

        return result

    def _assign_alloc_to_ue(self, candidates, alloc_result):
        ue_allocated_rb = {}
        for alloc_ue in alloc_result:
            ue_id = list(alloc_ue.keys())[0]
            alloc_rb = alloc_ue[ue_id]
            ue_allocated_rb[ue_id] = alloc_rb
        return ue_allocated_rb


    def _all_candidate_actions(self):
        methods = dict(inspect.getmembers(self,predicate=inspect.ismethod))
        render_method_name = []
        render_method = {}

        map_shift = 0

        for method_name in methods:
            if( method_name.startswith(  '_candidate_' ) ):
                render_method_name.append( method_name.split('_candidate_')[1])

        for method_name in render_method_name:
            render_method[method_name] = methods['_candidate_'+method_name]
            # action map 的概念可以進一步衍伸到 ActionUnit, 讓 Unit 的組合透過 bitwise 的方式變成一段連續值,
            # 然後再讓 RL 去學習該怎麼從連續值中選取合適的數字, 進一步反解對應採用那些 Action Unit
            bitwise = 1 << map_shift
            self._candidate_bitwise_map[ bitwise ] = method_name
            map_shift = map_shift + 1

        return render_method

    def _all_mechanism_actions(self):
        methods = dict(inspect.getmembers(self, predicate=inspect.ismethod))
        render_method_name = []
        render_method = {}

        map_shift = 0

        for method_name in methods:
            if( method_name.startswith(  '_mechanism_' ) ):
                render_method_name.append( method_name.split('_mechanism_')[1])

        for method_name in render_method_name:
            render_method[method_name] = methods['_mechanism_'+method_name]
            # action map 的概念可以進一步衍伸到 ActionUnit, 讓 Unit 的組合透過 bitwise 的方式變成一段連續值,
            # 然後再讓 RL 去學習該怎麼從連續值中選取合適的數字, 進一步反解對應採用那些 Action Unit
            bitwise = 1 << (map_shift + 5)  # 使用不同的位移，以避免冲突
            self._mechanism_bitwise_map[ bitwise ] = method_name
            map_shift = map_shift + 1

        return render_method

    def _all_alloc_actions(self):
        methods = dict(inspect.getmembers(self, predicate=inspect.ismethod))
        render_method_name = []
        render_method = {}

        map_shift = 0

        for method_name in methods:
            if( method_name.startswith(  '_alloc_' ) ):
                render_method_name.append( method_name.split('_alloc_')[1])

        for method_name in render_method_name:
            render_method[method_name] = methods['_alloc_'+method_name]
            # action map 的概念可以進一步衍伸到 ActionUnit, 讓 Unit 的組合透過 bitwise 的方式變成一段連續值,
            # 然後再讓 RL 去學習該怎麼從連續值中選取合適的數字, 進一步反解對應採用那些 Action Unit
            bitwise = 1 << map_shift
            self._alloc_bitwise_map[ bitwise ] = method_name
            map_shift = map_shift + 1

        return render_method

    def _all_resource_actions(self):
        methods = dict(inspect.getmembers(self, predicate=inspect.ismethod))
        render_method_name = []
        render_method = {}

        map_shift = 0

        for method_name in methods:
            if( method_name.startswith(  '_resource_' ) ):
                render_method_name.append( method_name.split('_resource_')[1])

        for method_name in render_method_name:
            render_method[method_name] = methods['_resource_'+method_name]
            # action map 的概念可以進一步衍伸到 ActionUnit, 讓 Unit 的組合透過 bitwise 的方式變成一段連續值,
            # 然後再讓 RL 去學習該怎麼從連續值中選取合適的數字, 進一步反解對應採用那些 Action Unit
            bitwise = 1 << map_shift
            self._resource_bitwise_map[ bitwise ] = method_name
            map_shift = map_shift + 1

        return render_method

    def _all_single_actions(self):
        methods = dict(inspect.getmembers(self, predicate=inspect.ismethod))
        render_method_name = []
        render_method = {}

        map_shift = 0

        for method_name in methods:
            if( method_name.startswith(  '_other_' ) ):
                render_method_name.append( method_name.split('_other_')[1])

        for method_name in render_method_name:
            render_method[method_name] = methods['_other_'+method_name]
            bitwise = 1 << map_shift
            self._resource_bitwise_map[ bitwise ] = method_name
            map_shift = map_shift + 1

        return render_method

    """
    Decode the raw action values into meaningful action components.

    Parameters:
        - act (act_value): The raw action value(s) to be decoded. It can be a single value or a list of values.

    Returns:
        Tuple containing decoded action components (candidate_action, alloc_action, resource_action).
    """
    def decode_action(self, act):
        # Check if the input act is an integer
        if isinstance(act, int):
            # If it's an integer, retrieve the corresponding action value from the predefined list
            act = self.all_actions[act]
        else:
            # If it's a list, interpret it as bitwise values and convert to actual action values
            act = [2**act[0], 2**act[1], 2**act[2]]

        # Decode the action values using predefined maps
        candidate_action =  self._candidate_bitwise_map[act[0]] if act[0] in self._candidate_bitwise_map else None
        alloc_action = self._alloc_bitwise_map[act[1]] if act[1] in self._alloc_bitwise_map else None # mechanism_action = self._mechanism_bitwise_map[act_value[1]] if act_value[1] in self._mechanism_bitwise_map else None
        resource_action = self._resource_bitwise_map[act[2]] if act[2] in self._resource_bitwise_map else None

        # Return a tuple of decoded action components
        return (candidate_action, alloc_action, resource_action)

    def candidate_action(self, name, **kwargs):
        return self._candidate[name](**kwargs)

    def mechanism_action(self, name, **kwargs):
        return self._mechanism[name](**kwargs)

    def alloc_action(self, name, **kwargs):
        return self._alloc[name](**kwargs)

    def resource_action(self, name, **kwargs):
        return self._resource[name](**kwargs)

    def single_action(self, name, **kwargs):
        return self._single[name](**kwargs)

    def _all_action_set(self):
        if self.ON_TRAIN:
            render_action_set = {}
            written_down_action_set = {}
            index = 0

            for c_a in self._candidate_bitwise_map.keys():
                for a_a in self._alloc_bitwise_map.keys():
                    for r_a in self._resource_bitwise_map.keys():
                        render_action_set[index] = (c_a, a_a, r_a)
                        written_down_action_set[ str(index) ] = { \
                                str((c_a, a_a, r_a)) : "{candidate},{alloc},{resource}".format(
                                    candidate = self._candidate_bitwise_map[c_a],
                                    alloc=self._alloc_bitwise_map[a_a],
                                    resource=self._resource_bitwise_map[r_a],
                            )}
                        #print('action_set :', index, written_down_action_set[ str(index) ])
                        index += 1

            # opt_action_sets = [ '"{k}" : "{v}"'.format(k=k,v=v) for k,v in written_down_action_set.items() ]

            # print('written_down_action_set\t',','.join(opt_action_sets))

            written_down_action_set=json.dumps(written_down_action_set, sort_keys=True)

            cfg.written_to_file(self.action_mapping_filepath, written_down_action_set)
        else:
            with open(self.action_mapping_filepath, 'r') as f:

                render_action_set = json.loads(f.read())
                render_action_set = { int(k) : v for k,v in render_action_set.items() }
                self._candidate_bitwise_map = {}
                self._alloc_bitwise_map = {}
                self._resource_bitwise_map = {}

                for key in render_action_set.keys():
                    val_obj = render_action_set[key]
                    for k, v in val_obj.items():
                        tk = tuple(map( int, str(k)[1:-1].split(',')))
                        candidate = tk[0]
                        alloc = tk[1]
                        resource = tk[2]

                        action_pair = v.split(',')
                        pair_candidate = action_pair[0]
                        pair_alloc = action_pair[1]
                        pair_resource = action_pair[2]
                        self._candidate_bitwise_map[candidate] = pair_candidate
                        self._alloc_bitwise_map[alloc] = pair_alloc
                        self._resource_bitwise_map[resource] = pair_resource
                        # del val_obj[val_obj_key]
                        # val_obj[tk] = action_pair
                        render_action_set[key] = tk

        return render_action_set

    """
    Converts continuous action values to discrete actions based on specified action bounds.

    Parameters:
        - action_value: Continuous action value(s) to be converted. It can be a single value or a list of values.
        - action_bound: Tuple representing the lower and upper bounds of the action space.

    Returns:
        List of discrete actions corresponding to the input continuous action value(s).
    """
    def action_convert(self, action_value, action_bound):
        # Initialize an empty list to store the resulting discrete actions
        actions = []

        # Iterate over each action value and its corresponding number of actions
        for act_value, act_num in zip(action_value, self.action_num):
            # Calculate the step size for each discrete action based on the action bounds and the number of actions
            # Create a 1x3 array such that, based on the lengths of [len(self._candidate), len(self._alloc), len(self._resource)]
            # the range from -1 to 1 in the action_bound is divided into 6, 4, 2 intervals, because len(self._candidate) = 6, len(self._alloc) = 4, len(self._resource) = 2
            step = abs(action_bound[1] - action_bound[0]) / act_num

            # Iterate over each discrete action
            # the action would be 0~5, 0~3, 0~1
            for action in range(act_num):
                # Check if the current action value falls within the range of the current discrete action
                if act_value <= action_bound[0] + step * (action + 1):
                    # Append the discrete action to the list and break out of the inner loop
                    actions.append(action)
                    break
                
        # Return the list of discrete actions
        return actions

if __name__ == '__main__':
    a = Actions()

