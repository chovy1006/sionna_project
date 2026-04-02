import numpy as np
import Configurations as cfg

class TrafficClasses:

    EXISTS_CLASS = ['0', '1', '2', '3', '4', '5']
    def traffic(self, traff_cls):
        traf_ = None
        # if traff_cls in self.EXISTS_CLASS:
        #     targetClass = getattr(self,traff_cls)
        #     traf_ = targetClass()
        # else:
        targetClass = getattr(self, 'BaseTraffic')
        traf_ = targetClass(pkt={})
        return traf_

    def list_all_traffic(self):
        list_traffic = []
        for traff_cls in self.EXISTS_CLASS:
            list_traffic.append(
                self.traffic(traff_cls=traff_cls)
            )
        return list_traffic

    class BaseTraffic(object):
        _packet = {
            'traffic': None,
            'latency': None,  # ms
            'data_rate': None,  # kbps
            'packet_size': None,  # bits
            'arrival_time': None,  # ms
            'GBR': None,  # kbps
            'p_in': None,  # 0~1
            'time_out': None,  # slot
        }

        IS_TIME_OUT = False

        def __init__(self, pkt):
            self._packet = {**self._packet, **pkt}


        def gen_packet(self, t_slot):
            pkt = {**self._packet, **{
                'entry_slot' : t_slot,
                'data_remaining' : self._packet['packet_size'],
                'alloc_data' : 0,
            }}
            return pkt

        def init_packet(self, t_slot, init_pkt_):
            self._packet = {**self._packet, **init_pkt_}
            pkt = {**self._packet, **{
                'entry_slot' : t_slot,
                'data_remaining' : init_pkt_['packet_size'],
                'alloc_data' : 0,
            }}
            return pkt

        def get_prop(self, prop_field):
            result = None
            if prop_field in self._packet.keys() :
                result = self._packet[prop_field]
            return result

        def set_prop(self, prop_field, value):
            result = False
            if prop_field in self._packet.keys():
                self._packet[prop_field] = value
                result = True
            return result

        def time_out(self, t_slot):
            time_out = self._packet['time_out'] * 100 * 20
            self.IS_TIME_OUT = True if t_slot >= time_out else False

        def props(self):
            return self._packet

        def calculate_reward(self, t_slot, pkt):
            """
            Mean_Arrival = pkt['mean_arrival_period']
            Packet_Size = pkt['packet_size']
            G = Packet_Size / Mean_Arrival

            CountTTI = (t_slot - pkt['entry_slot']) + 1
            data_remaining = pkt['data_remaining'] if pkt['data_remaining'] > 0 else 0
            TotalAlloc = pkt['packet_size'] - data_remaining

            reward_left_part = ( TotalAlloc / (CountTTI * G) ) - 1

            GBR = pkt['GBR']
            Data_Rate = pkt['data_rate']
            reward_right_part = (1 + (cfg.GBR_ALPHA * (GBR / Data_Rate)))

            reward = reward_left_part * reward_right_part
            """

            Mean_Arrival = pkt['mean_arrival_period']
            Packet_Size = pkt['packet_size']

            CountTTI = (t_slot - pkt['entry_slot']) + 1

            time_period = CountTTI / Mean_Arrival

            data_remaining = pkt['data_remaining'] if pkt['data_remaining'] > 0 else 0
            TotalAlloc = Packet_Size - data_remaining

            data_period = (TotalAlloc / Packet_Size) - 1

            reward_left_part = time_period * data_period

            GBR = pkt['GBR']
            Data_Rate = pkt['data_rate']
            reward_right_part = (1 + (cfg.GBR_ALPHA * (GBR / Data_Rate)))

            reward = reward_left_part * reward_right_part


            pkt['alloc_data'] = 0
            return reward

        def __str__(self):
            return str(self._packet)

    class Voice(BaseTraffic):
        def __init__(self):
            super().__init__(pkt={
                'name' : 'Voice',
                'latency': 100,  # ms
                'data_rate': 160,  # kbps
                'packet_size': 1600,  # bits
                'arrival_time': 10,  # ms
                'GBR': 80,  # kbps
                'p_in' : 33, # divide 10000
                'time_out' : np.random.randint(1,15), # second
            })

    class Video(BaseTraffic):
        def __init__(self):
            super().__init__(pkt={
                'name': 'Video',
                'latency': 150,  # ms
                'data_rate': 1000,  # kbps
                'packet_size': 10000,  # bits
                'arrival_time': 10,  # ms
                'GBR': 500,  # kbps
                'p_in' : 33, # divide 10000
                'time_out': np.random.randint(10, 30),  # second
            })

    class OnlineGame(BaseTraffic):
        def __init__(self):
            super().__init__(pkt={
                'name': 'OnlineGame',
                'latency': 50,  # ms
                'data_rate': 800,  # kbps
                'packet_size': 4000,  # bits
                'arrival_time': 5,  # ms
                'GBR': 560,  # kbps
                'p_in' : 33, # divide 10000
                'time_out' : np.random.randint(30,60), # second
            })

    class ARVR(BaseTraffic):
        def __init__(self):
            super().__init__(pkt={
                'name': 'ARVR',
                'latency': 10,  # ms
                'data_rate': 2000,  # kbps
                'packet_size': 10000,  # bits
                'arrival_time': 5,  # ms
                'p_in' : 33, # divide 10000
                'time_out' : np.random.randint(10,30), # second
            })

    class Normal(BaseTraffic):
        def __init__(self):
            super().__init__(pkt={
                'name': 'Normal',
                'latency': 100,  # ms
                'data_rate': 1000,  # kbps
                'packet_size': 10000,  # bits
                'arrival_time': 10,  # ms
                'p_in' : 200, # divide 10000
                'time_out': np.random.randint(1, 15),  # second
            })

    class FTP(BaseTraffic):
        def __init__(self):
            super().__init__(pkt={
                'name': 'FTP',
                'latency': 300,  # ms
                'data_rate': 4000,  # kbps
                'packet_size': 10000,  # bits
                'arrival_time': 2.5,  # ms
                'p_in': 200,  # divide 10000
                'time_out': np.random.randint(1, 60),  # second
            })

