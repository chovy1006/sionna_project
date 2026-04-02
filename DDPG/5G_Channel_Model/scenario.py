import matplotlib.pyplot as plt
import math
import random
import numpy as np

class scenario:

    def __init__( self, size):
        self.size = size

    def normal_sce(self):
        x = np.random.normal( 0, 1, self.size)
        y = np.random.normal( 0, 1, self.size)

        angle = 120 * np.random.uniform( 0, 1, self.size) - 60 

        dist = ( x**2 + y**2 )**(1/2)   

        self.distance = dist
        self.angle = angle 
        print(angle)
        plt.scatter(x,y)
        plt.xlabel('X label(km)')
        plt.ylabel('Y label(km)')
        plt.show()

        return
    
    def poison_point_process( self, lamda, D):
        
        N = np.random.poisson( lamda * D **2)
        x = np.random.uniform( -D, D, N)
        y = np.random.uniform( -D, D, N)

        angle = 120 * np.random.uniform( 0, 1, N) - 60
        #angle = np.zeros(N) 
        dist = ( x**2 + y**2 )**(1/2)

        self.distance = dist
        self.angle = angle    

        plt.scatter(x,y)
        plt.xlabel('X label(km)')
        plt.ylabel('Y label(km)')
        plt.show()
        return

    def hot_spot( self, number_of_spot, number_of_user):

        r = 0.1         # radius
        x_spot = [0]
        y_spot = [0]
        if number_of_spot >= 2:
            x_spot.append(2)
            y_spot.append(0)
        if number_of_spot >= 3:
            x_spot.append(1)
            y_spot.append(2*math.cos(1/6*math.pi))
        if number_of_spot >= 4:
            x_spot.append(-1)
            y_spot.append(2*math.cos(1/6*math.pi))
        if number_of_spot >= 5:
            x_spot.append(-2)
            y_spot.append(0)
        if number_of_spot >= 6:
            x_spot.append(-1)
            y_spot.append(-2*math.cos(1/6*math.pi))
        if number_of_spot >= 7:
            x_spot.append(1)
            y_spot.append(-2*math.cos(1/6*math.pi))

        x_spot = [i * r for i in x_spot]
        y_spot = [i * r for i in y_spot]

        x = np.zeros(number_of_user)
        y = np.zeros(number_of_user)

        spot = np.random.randint(0,number_of_spot,number_of_user)

        for i in range(number_of_user):
            x[i] = np.random.normal(x_spot[spot[i]],0.04)
            y[i] = np.random.normal(y_spot[spot[i]],0.04)

        angle = 120 * np.random.uniform( 0, 1, number_of_user) - 60
        dist = ( x**2 + y**2 )**(1/2)

        self.distance = dist
        self.angle = angle

        plt.scatter(x,y,marker = '.')
        plt.scatter(x_spot,y_spot,marker = '^')
        plt.xlabel('X label(km)')
        plt.ylabel('Y label(km)')
        plt.show()

        return
    

    def M_sce(self):
        angle = 120 * np.random.uniform( 0, 1, self.size) - 60 

        dist = [] 
        for i in range(100):
            if i<50:
                d = np.random.uniform(0.4,0.8)
            else:
                d = np.random.uniform(1.1,1.3)
            
            dist.append(d)
        
        random.shuffle(dist)
        self.distance = dist
        self.angle = angle

        return
