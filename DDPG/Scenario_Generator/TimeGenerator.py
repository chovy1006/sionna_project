import numpy as np
import math
import random


def get_arrival_time(lamda):
    arrival_prob = random.random()
    arrival_time = revPoison(arrival_prob, lamda)
    return arrival_time


def traffic_arrival_time( time, duration, lamda):
    inter_arrival_time = []
    temp_time = 0
    while(temp_time < duration):
        arrival_prob = random.random()
        arrival_time = revPoison(arrival_prob, lamda)
        temp_time += math.ceil(arrival_time)
        if(temp_time < duration):
            inter_arrival_time.append(temp_time + time)
    return inter_arrival_time



def revPoison(prob, lamda):
    x = (-1/lamda)*np.log(1-prob)
    return x
