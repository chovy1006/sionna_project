import numpy as np
import Configurations as cfg

def normalize(input):
    np.seterr(divide='ignore', invalid='ignore')
    result = {}

    # print('normalize input : \t', input)

    if len(input.items()) > 0:
        max_ = max(input.values())
        result = { k : (v/max_ if max_ > 0 else 0) for k,v in input.items() }
    return result

def _candidate_datarate(input, t_slot):
    result = {
        ue.get_identifier(): ue.get_traf_prop(prop_field='data_rate')
        for ue in input
        if ue is not None and not ue.is_pkt_queue_empty()
    }

    return normalize(result)

def candidate_latency(input, t_slot):
    # result = { ue.get_identifier() : ((( t_slot - ue.get_delay_priority() ) / (1/ cfg.MS_PER_SLOT)) - ue.get_traf_prop(prop_field='latency')) for ue in input if ue is not None and not ue.is_pkt_queue_empty() }
    result = {
        ue.get_identifier() :  1 / ue.get_traf_prop(prop_field='latency')
        for ue in input
        if ue is not None and not ue.is_pkt_queue_empty()
    }

    return normalize(result)

def candidate_packet_size(input, t_slot):
    # result = { ue.get_identifier() : ((( t_slot - ue.get_delay_priority() ) / (1/ cfg.MS_PER_SLOT)) - ue.get_traf_prop(prop_field='latency')) for ue in input if ue is not None and not ue.is_pkt_queue_empty() }
    result = {
        ue.get_identifier() :  ue.get_traf_prop(prop_field='packet_size')   # ue.get_delay_priority()
        for ue in input
        if ue is not None and not ue.is_pkt_queue_empty()
    }

    return normalize(result)

def candidate_large_remain(input, t_slot):
    result = { ue.get_identifier() : (ue.get_buffer_status()) for ue in input if ue is not None and not ue.is_pkt_queue_empty() }

    return normalize(result)

def candidate_channel_quality(input, t_slot):
    # result = {ue.get_identifier() : (np.average([ k+1 for k in ue.get_mcs(t_slot)]))  for ue in input if ue is not None and not ue.is_pkt_queue_empty() }

    result ={
        ue.get_identifier() : ue.get_avg_TBS(t_slot=t_slot)
        for ue in input
        if ue is not None and not ue.is_pkt_queue_empty()
    }

    return normalize(result)

def candidate_bst_channel_quality(input, t_slot):

    result_remain = {
        ue.get_identifier(): (ue.get_remained_data())
        for ue in input
        if ue is not None and not ue.is_pkt_queue_empty()
    }
    result_remain = normalize(result_remain)

    result ={
        ue.get_identifier() : ue.get_bst_cqi(t_slot=t_slot) + result_remain[ue.get_identifier()]
        for ue in input
        if ue is not None and not ue.is_pkt_queue_empty()
    }

    return normalize(result)

def candidate_proportion_fair(input, t_slot):
    # result = {ue.get_identifier() : (np.average([ k+1 for k in ue.get_mcs(t_slot)]))  for ue in input if ue is not None and not ue.is_pkt_queue_empty() }

    result ={
        ue.get_identifier() : ue.get_proportion_fair_allocated_data()
        for ue in input
        if ue is not None and not ue.is_pkt_queue_empty()
    }

    return normalize(result)

def candidate_delay_priority(input, t_slot):
    # result = {ue.get_identifier() : (np.average([ k+1 for k in ue.get_mcs(t_slot)]))  for ue in input if ue is not None and not ue.is_pkt_queue_empty() }

    result ={
        ue.get_identifier() : 1 / np.abs(ue.get_delay_priority())
        for ue in input
        if ue is not None and not ue.is_pkt_queue_empty()
    }

    return normalize(result)

def candidate_group_priority(input, t_slot):
    # result = {ue.get_identifier() : (np.average([ k+1 for k in ue.get_mcs(t_slot)]))  for ue in input if ue is not None and not ue.is_pkt_queue_empty() }

    result ={
        ue.get_identifier() : 1 / ue.group_number
        for ue in input
        if ue is not None and not ue.is_pkt_queue_empty()
    }

    return normalize(result)

def candidate_fifo(input, t_slot):
    # result = {ue.get_identifier() :((t_slot - ue.get_traf_prop(prop_field='entry_slot'))+1 ) for ue in input if ue is not None and not ue.is_pkt_queue_empty() }

    result = {
        ue.get_identifier() : 1 / (ue.get_ue_entry_slot() + 1)
        for ue in input
        if ue is not None and not ue.is_pkt_queue_empty()
    }

    return normalize(result)

def candidate_remaining_data(input, t_slot):
    # result = {ue.get_identifier() :((t_slot - ue.get_traf_prop(prop_field='entry_slot'))+1 ) for ue in input if ue is not None and not ue.is_pkt_queue_empty() }

    result = {
        ue.get_identifier() : (ue.get_remained_data())
        for ue in input
        if ue is not None and not ue.is_pkt_queue_empty()
    }

    return normalize(result)

def candidate_random(input, t_slot):
    result = {ue.get_identifier() : (float(np.random.rand(1)) ) for ue in input if ue is not None and not ue.is_pkt_queue_empty() }

    return normalize(result)

def candidate_round_robin(input, t_slot, ue_anchor) :
    input = [ ue for ue in input if ue is not None and not ue.is_pkt_queue_empty() ]
    ue_serialize_by_anchor = input[ue_anchor : ]
    if ue_anchor > 0 :
        ue_serialize_by_anchor += input[0 : ue_anchor]
    result = {}
    len_input = len(ue_serialize_by_anchor)
    for i in range(len_input) :
        if ue_serialize_by_anchor[i] is not None:
            result[ ue_serialize_by_anchor[i].get_identifier() ] = len_input-i

    return normalize(result)

def candidate_guaranty_bitrate(input, t_slot):
    result = {
        ue.get_identifier(): ue.get_traf_prop(prop_field='GBR')
        for ue in input
        if ue is not None and not ue.is_pkt_queue_empty()
    }

    return normalize(result)