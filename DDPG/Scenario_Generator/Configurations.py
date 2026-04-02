import numpy as np


TRAFFIC_TYPE_NUM = 6
MCS_UE_NUM = 1000
DIMENSION = 8
# DIMENSION = 5
FILE_PATH = 'Scenario_final/'
CROWD_NUM = 3
MAX_UE = 25


NUMEROLOGY = {
    'n1' : {
        'numerology' : 1,
        'simulation_time' : 1,
        'slot_per_subframe' : 2,
        'total_simulation' : 5000,
        'duration' : [ 60, 70, 80, 90, 100]
        # 'duration' : [ 120, 140, 160, 180, 200]
    },
    'n2' : {
        'numerology' : 2,
        'simulation_time' : 1,
        'slot_per_subframe' : 4,
        'total_simulation' : 5000,
        'duration' : [140, 150, 160, 170, 180]
    },
    'test1' : {
        'numerology' : 1,
        ' simulation_time' : 1,
        'slot_per_subframe' : 2,
        'total_simulation' : 60000,
        'duration' : [ 60, 70, 80, 90, 100]
    },
    'test2' : {
        'numerology' : 2,
        ' simulation_time' : 1,
        'slot_per_subframe' : 4,
        'total_simulation' : 60000,
        'duration' : [140, 150, 160, 170, 180]
    }
}

TRAFFIC= {
    0: {
        'traffic_context': 'VOICE',
        'latency': 100,
        'data_rate': 160,
        'packet_size': 1600,
        'mean_packet_arrival': 15,
        'gbr': 112, 
        'duration' : [300, 310, 320, 330, 340]
        # 'duration' : [ 10]
    },
    1: {
        'traffic_context': 'VIDEO',
        'latency': 150,
        'data_rate': 1000,
        'packet_size': 10000,
        'mean_packet_arrival': 5,
        'gbr': 800,
        # 'duration' : [ 10]
        'duration' : [400, 420, 440, 460, 480]
    },
    2: {
        'traffic_context': 'GAME',
        'latency': 50,
        'data_rate': 800,
        'packet_size': 4000,
        'mean_packet_arrival': 8,
        'gbr': 720,
        # 'duration' : [ 10]
        'duration' : [200, 220, 240, 260, 280]
    },
    3: {
        'traffic_context': 'AR/VR',
        'latency': 10,
        'data_rate': 2000,
        'packet_size': 10000,
        'mean_packet_arrival': 3,
        'gbr': 0,
        # 'duration' : [ 10]
        'duration' : [200, 250, 300, 350, 400]
    },
    4: {
        'traffic_context': 'NORMAL',
        'latency': 100,
        'data_rate': 1000,
        'packet_size': 10000,
        'mean_packet_arrival': 10,
        'gbr': 0,
        # 'duration' : [ 10]
        'duration' : [300, 350, 400, 450, 500]
    },
    5: {
        'traffic_context': 'FTP',
        'latency': 300,
        'data_rate': 4000,
        'packet_size': 10000,
        'mean_packet_arrival': 6,
        'gbr': 0,
        # 'duration' : [ 10]
        'duration' : [600, 620, 630, 640, 650]
    }
}

def written_to_file(path, content, mode = 'w'):
    with open(path, mode) as f:
        f.write(str(content))
        f.flush()
