#import tensorflow.compat.v1 as tf #cancel
#tf.disable_v2_behavior() #cancel
import torch #add
torch.autograd.set_detect_anomaly(True)
import torch.nn as nn #add
import torch.optim as optim #add
import torch.nn.functional as F # add
import numpy as np
import Configurations as cfg
import traceback
import os
# from torch_ema import ExponentialMovingAverage # add
# from contextlib import contextmanager # add
import time
import matplotlib.pyplot as plt # add # for learn() # for plot gradient # for plot loss

# def move_to_gpu(*args): # for store_transition()
#     return [arg.to("cuda" if torch.cuda.is_available() else "cpu") for arg in args]

# def check_devices(*args): # for store_transition()
#     devices = [arg.device for arg in args]
#     unique_devices = set(devices)
    
#     if len(unique_devices) != 1:
#         #print("Variables are on different devices:", devices)
#         args = move_to_gpu(*args)
#         return args
#     #else:
#         #print("All variables are on the same device:", devices[0])

# @contextmanager
# def control_dependencies(control_inputs):
#     if torch.is_grad_enabled():
#         with torch.autograd.set_grad_enabled(False):
#             for control in control_inputs:
#                 if callable(control):
#                     control()
#     yield

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, action_bound, dropout_rate):
        super(Actor, self).__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Actor network architecture
        self.fc1 = torch.nn.Linear(state_dim, 64)
        self.fc2 = torch.nn.Linear(64, 64)
        self.fc3 = torch.nn.Linear(64, action_dim)
        self.action_bound = action_bound
        self.dropout = torch.nn.Dropout(p = dropout_rate, inplace = False)
        
    def forward(self, state):
        start_time = time.time()
        
        state = state.to(self.device)
        # Forward pass of the actor network
        # F.relu = torch.relu
        # print('state: ', hex(id(state)))
        # print('state front: ', state)
        x1 = torch.relu(self.fc1(state)) # TensorFlow: net1 = tf.keras.layers.Dense(64, activation=tf.nn.relu, name='l1', trainable=trainable)(s)
        # print('state back: ', state)
        # print('x1 front: ', x1)
        # print('fc1: ', hex(id(x1)))
        x1_drop = self.dropout(x1) # TensorFlow: net1 = tf.keras.layers.Dropout(rate=cfg.DDPG_DROP_RATE)(net1)
        # print('fc1 dropout: ', hex(id(x1_drop)))
        # print('x1 back: ', x1)
        # print('x1_drop front: ', x1_drop)
        x2 = torch.relu(self.fc2(x1_drop)) # TensorFlow: net2 = tf.keras.layers.Dense(64, activation=tf.nn.relu, name='l2', trainable=trainable)(net1)
        # print('x1_drop back: ', x1_drop)
        # print('x2 front: ', x2)
        # print('fc2: ', hex(id(x2)))
        x2_drop = self.dropout(x2) # TensorFlow: net2 = tf.keras.layers.Dropout(rate=cfg.DDPG_DROP_RATE)(net2)
        # print('fc2 dropout: ', hex(id(x2_drop)))
        # print('x2 back: ', x2)
        # print('x2_drop front: ', x2_drop)
        # x_clone = torch.clone(x2_drop) # avoid the inplace operation problem
        # print('x_clone: ', hex(id(x_clone)))
        # print('x_clone front: ', x_clone)
        actions = torch.tanh(self.fc3(x2_drop)) # TensorFlow: a = tf.keras.layers.Dense(self.a_dim, activation=tf.nn.tanh, name='a', trainable=trainable)(net2)
        # print('x2_drop back: ', x2_drop)
        # print('x_clone back: ', x_clone)
        # print('actions: ', hex(id(actions)))

        end_time = time.time()
        elapsed_time = end_time - start_time
        #print(f"Actor Execution time: {elapsed_time} seconds")
        
        return (actions * self.action_bound)

class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Critic network architecture
        self.w1_s = torch.nn.Parameter(torch.randn(state_dim, 64)) # Tensorflow: w1_s = tf.get_variable('w1_s', [self.s_dim, n_l1], trainable=trainable)
        self.w1_a = torch.nn.Parameter(torch.randn(action_dim, 64)) # Tensorflow: w1_a = tf.get_variable('w1_a', [self.a_dim, n_l1], trainable=trainable)
        self.b1 = torch.nn.Parameter(torch.randn(1, 64)) # Tensorflow: b1 = tf.get_variable('b1', [1, n_l1], trainable=trainable)

        self.fc = torch.nn.Linear(64, 1)

    def forward(self, state, action):
        start_time = time.time()
        
        state = state.to(self.device)
        action = action.to(self.device)
        # Forward pass of the critic network
        # state @ self.w1_s equivalent: torch.matmul(state, self.w1_s)
        x_state = torch.matmul(state, self.w1_s)
        # action @ self.w1_a equivalent: torch.matmul(action, self.w1_a)
        x_action = torch.matmul(action, self.w1_a)
        x = torch.relu(x_state + x_action + self.b1) # Tensorflow: net = tf.nn.relu(tf.matmul(s, w1_s) + tf.matmul(a, w1_a) + b1)
        q_value = self.fc(x)
        
        end_time = time.time()
        elapsed_time = end_time - start_time
        #print(f"Critic Execution time: {elapsed_time} seconds")
        
        return q_value
        '''
        x_s = torch.relu(self.fc1_s(s))
        x_a = torch.relu(self.fc1_a(a))
        x = torch.cat((x_s, x_a)) #modify x = torch.cat((x_s, x_a), dim=1)
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

        b1 = tf.get_variable('b1', [1, n_l1], trainable=trainable)
        net = tf.nn.relu(tf.matmul(s, w1_s) + tf.matmul(a, w1_a) + b1)
        '''

class Meta_DDPG(object):
    def __init__(self, a_dim, s_dim, s2_dim, onTrain):
        #tf.reset_default_graph() #cancel
        # Hyperparameters
        super(Meta_DDPG, self).__init__()

        # Setting a seed for reproducibility
        torch.manual_seed(0) # TensorFlow: tf.reset_default_graph()

        self.LR_A = cfg.META_LR_A  # learning rate for actor
        self.LR_C = cfg.META_LR_C  # learning rate for critic
        self.GAMMA = cfg.DDPG_GAMMA  # reward discount
        self.TAU = cfg.DDPG_TAU  # soft replacement
        self.MEMORY_CAPACITY = cfg.META_MEMORY_CAPACITY  # memory at last 5 sec
        self.BATCH_SIZE = cfg.META_BATCH_SIZE
        self.memory_full = False

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print("meta Device:", self.device)

        self.a_dim = a_dim
        self.s_dim = s_dim + s2_dim
        self.a_bound = 1

        #self.meta_graph_2 = tf.Graph() #cancel
        self.memory = torch.zeros((self.MEMORY_CAPACITY, self.s_dim * 2 + a_dim + 1), dtype = torch.float32).to(self.device)
        self.add_memory = torch.zeros((self.MEMORY_CAPACITY, self.s_dim * 2 + a_dim + 1), dtype = torch.float32).to(self.device)
        self.pointer = 0

        self.q_target = 0 # for learn() and estimate_reward()
        self.state_concatenate = torch.tensor([]) # for store_transition()
        self.next_state_concatenate = torch.tensor([]) # for store_transition()

        # Initialize lists to store losses and gradients # for learn()
        self.critic_losses = []
        self.actor_losses = []
        self.gradients = [] # List to store gradient values

        #add
        # Create an Actor network (define Actor class separately)
        # Move models to the specified device
        self.actor = Actor(self.s_dim, self.a_dim, self.a_bound, cfg.DDPG_DROP_RATE).to(self.device)
        self.actor_target = Actor(self.s_dim, self.a_dim, self.a_bound, cfg.DDPG_DROP_RATE).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        # Create critic networks
        self.critic = Critic(self.s_dim, self.a_dim).to(self.device) # Create a Critic network (define Critic class separately)
        self.critic_target = Critic(self.s_dim, self.a_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        # Extract actor parameters
        self.actor_params = list(self.actor.parameters())
        # Extract critic parameters
        self.critic_params = list(self.critic.parameters())
        
        # Define the Adam optimizers of Actor
        self.actor_optimizer = optim.Adam(self.actor_params, lr = cfg.DDPG_LR_A)
        # Define the Adam optimizers of Critic
        self.critic_optimizer = optim.Adam(self.critic_params, lr = cfg.DDPG_LR_C)

        # # Initialize EMA with the model actor&critic and a beta value (decay rate)
        # self.ema_actor = ExponentialMovingAverage(self.actor_params, decay = 1 - cfg.DDPG_TAU) # Tensorflow: ema = tf.train.ExponentialMovingAverage(decay=1 - cfg.DDPG_TAU)
        # self.ema_critic = ExponentialMovingAverage(self.critic_params, decay = 1 - cfg.DDPG_TAU)

        # # Update the moving averages to the model parameters
        # # Soft update operation for Actor
        # updated_actor_params = self.ema_actor.update(self.actor_params)
        # # Soft update operation for Critic
        # updated_critic_params = self.ema_critic.update(self.critic_params)

        # self.target_update = [updated_actor_params, updated_critic_params]

        # # Example of using the soft update operations during inference
        # # Copy the averaged parameters to the target networks
        # self.ema_actor.copy_to(self.actor_params) 
        # self.ema_critic.copy_to(self.critic_params)
        '''
        if ON_Train:
            self.actor.train()
            self.critic.train()
        '''
        '''
        self.a_dim, self.s_dim, self.a_bound = a_dim, s_dim, 1,
        with self.meta_graph_2.as_default():
            self.S = tf.placeholder(tf.float32, [None, s_dim], 's')
            self.S_ = tf.placeholder(tf.float32, [None, s_dim], 's_')
            self.R = tf.placeholder(tf.float32, [None, 1], 'r')

            self.a = self._build_a(self.S,)
            q = self._build_c(self.S, self.a, )
            a_params = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, scope='Actor')
            c_params = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, scope='Critic')
            ema = tf.train.ExponentialMovingAverage(decay=1 - cfg.DDPG_TAU)          # soft replacement

            def ema_getter(getter, name, *args, **kwargs):
                return ema.average(getter(name, *args, **kwargs))

            target_update = [ema.apply(a_params), ema.apply(c_params)]      # soft update operation
            a_ = self._build_a(self.S_, reuse=True, custom_getter=ema_getter)   # replaced target parameters
            q_ = self._build_c(self.S_, a_, reuse=True, custom_getter=ema_getter)

            a_loss = - tf.reduce_mean(q)  # maximize the q
            self.atrain = tf.train.AdamOptimizer(self.LR_A).minimize(a_loss, var_list=a_params)

            with tf.control_dependencies(target_update):    # soft replacement happened at here
                q_target = self.R + self.GAMMA * q_
                self.print_q = q_target
                td_error = tf.losses.mean_squared_error(labels=q_target, predictions=q)
                self.ctrain = tf.train.AdamOptimizer(self.LR_C).minimize(td_error, var_list=c_params)

            if ON_Train:
                self.sess.run(tf.global_variables_initializer())
        '''

    def choose_action(self, state, state_mcs):
        #s = torch.FloatTensor(s) # Convert the state to a PyTorch tensor
        #with torch.no_grad():
        # self.actor.train()
        if torch.cuda.is_available():
            state = state.to(self.device)
            state_mcs = state_mcs.to(self.device)
        
        self.state_concatenate = torch.cat((state, state_mcs))
        
        action = self.actor(self.state_concatenate)#.cpu().numpy()  # Forward pass through the actor network
        return action
        '''
        with self.meta_graph_2.as_default():
            return self.sess.run(self.a, {self.S: s[np.newaxis, :]})[0]
        '''

    def estimate_reward(self, state, state_mcs, action, reward, next_state, next_state_mcs):
        state_concatenate = torch.cat((state, state_mcs))
        next_state_concatenate = torch.cat((next_state, next_state_mcs))

        with torch.no_grad():
            self.q_target = reward + self.GAMMA * self.critic(next_state_concatenate, self.actor(next_state_concatenate))
            estimate_return = self.q_target # Tensorflow: estimate_return = self.sess.run(self.print_q, {self.S: s[np.newaxis, :], self.a: a[np.newaxis, :], self.R: r[np.newaxis, :], self.S_: s_[np.newaxis, :]})
        return estimate_return[0]

    def learn(self, t_slot): # t_slot is add for plot gradient and loss
        # if self.pointer < self.MEMORY_CAPACITY:
        #     return  # Wait until enough transitions are stored in memory
        
        critic_grad_norm = 0.0 # for plot gradient
        actor_grad_norm = 0.0 # for plot gradient

        memory_capacity = self.MEMORY_CAPACITY
        batch_size = self.BATCH_SIZE

        # Generate random indices for sampling a batch from the value of memory_capacity amount
        indices = np.random.choice(memory_capacity, batch_size)

        # Sample a batch of experiences from memory
        batch = self.memory[indices, :]

        # Split the batch into individual components (states, actions, rewards, next_states)
        batch_states = batch[:, :self.s_dim]
        batch_actions = batch[:, self.s_dim: self.s_dim + self.a_dim]
        batch_rewards = batch[:, -self.s_dim - 1: -self.s_dim]
        batch_next_states = batch[:, -self.s_dim:]

        # Compute target Q value
        target_action = self.actor_target(batch_next_states)
        target_q_value = self.critic_target(batch_next_states, target_action)
        target_q_value = batch_rewards + self.GAMMA * target_q_value

        # Update critic
        current_q_value = self.critic(batch_states, batch_actions)
        critic_loss = F.mse_loss(current_q_value, target_q_value) # td_error
        critic_loss.backward()
        self.critic_optimizer.step()
        for param in self.critic.parameters(): # for plot gradient
            if param.grad is not None:
                critic_grad_norm += param.grad.data.norm(2).item() ** 2
        self.critic_optimizer.zero_grad()

        # Update actor
        predicted_action = self.actor(batch_states)
        actor_loss = self.critic(batch_states, predicted_action)
        actor_loss = -torch.mean(actor_loss)
        actor_loss.backward() # start a new gradient
        self.actor_optimizer.step() # update gradient to actor from actor_optimizer
        for param in self.actor.parameters(): # for plot gradient
            if param.grad is not None:
                actor_grad_norm += param.grad.data.norm(2).item() ** 2
        self.actor_optimizer.zero_grad() # clear the gradient

        critic_grad_norm = np.sqrt(critic_grad_norm) # for plot gradient
        actor_grad_norm = np.sqrt(actor_grad_norm) # for plot gradient

        if t_slot % 5000 == 0 and t_slot != 0:
            # Track loss for plotting
            self.critic_losses.append(critic_loss.item())
            self.actor_losses.append(actor_loss.item())
            # Append the gradient values to the lists
            #self.episodes.append(self.global_step)  # Assuming global_step is episode number
            self.gradients.append((critic_grad_norm, actor_grad_norm)) # for plot gradient

        # Update target networks with soft updates
        self.soft_update(self.actor_target, self.actor)
        self.soft_update(self.critic_target, self.critic)

        # # Update the actor network
        # self.critic.eval()
        # q_values = self.critic(batch_states, batch_actions)
        # actor_loss = -torch.mean(q_values)
        
        # actor_loss.backward()
        # # self.ema_actor.update(self.actor_params)
        # self.actor_optimizer.step()
        # self.actor_optimizer.zero_grad()

        # self.actor.eval()
        # self.critic.train()
        # self.q_target = batch_rewards + self.GAMMA * self.critic(batch_next_states, self.actor(batch_next_states))

        # with control_dependencies(self.target_update):
        #     # Update the critic network
        #     critic_loss = F.mse_loss(q_values, self.q_target)
        #     critic_loss.backward()
        #     # self.ema_critic.update(self.critic_params)
        #     self.critic_optimizer.step()
        #     self.critic_optimizer.zero_grad()

        # Soft target network updates
        #self.soft_update(self.actor, self.actor_target, self.TAU)
        #self.soft_update(self.critic, self.critic_target, self.TAU)
        '''
        def learn(self):
            with self.meta_graph_2.as_default():
            indices = np.random.choice(cfg.META_MEMORY_CAPACITY, size=self.BATCH_SIZE)
            bt = self.memory[indices, :]
            bs = bt[:, :self.s_dim]
            ba = bt[:, self.s_dim: self.s_dim + self.a_dim]
            br = bt[:, -self.s_dim - 1: -self.s_dim]
            bs_ = bt[:, -self.s_dim:]

            self.sess.run(self.atrain, {self.S: bs})
            self.sess.run(self.ctrain, {self.S: bs, self.a: ba, self.R: br, self.S_: bs_})
        '''

    def soft_update(self, target, online):
        for target_param, online_param in zip(target.parameters(), online.parameters()):
            target_param.data = (1 - self.TAU) * target_param.data + self.TAU * online_param.data
            # target_param.data.copy_((1 - self.TAU) * target_param.data + self.TAU * online_param.data)    

    def plot_losses(self, save_path=None):
        plt.figure(figsize=(10, 5))
        plt.plot(self.critic_losses, label='Critic Loss', marker='o')
        plt.plot(self.actor_losses, label='Actor Loss', marker='o')
        plt.xlabel('Episode')
        plt.ylabel('Loss')
        plt.title('Critic and Actor Losses over Training')
        plt.legend()
        if save_path:
            plt.savefig(save_path + '_losses.png')  # Save plot if save_path is provided
        #plt.show()

    def plot_gradients(self, save_path=None):
        if not self.gradients:
            print("No gradients to plot.")
            return

        # Plot critic and actor gradient values against episodes
        critic_grad_norms, actor_grad_norms = zip(*self.gradients)
        plt.figure(figsize=(10, 5))
        plt.plot(critic_grad_norms, label='Critic Gradients', marker='o')
        plt.plot(actor_grad_norms, label='Actor Gradients', marker='o')
        plt.xlabel('Episode')
        plt.ylabel('Gradient Norm')
        plt.title('Gradient Norms vs. Episode')
        plt.legend()
        #plt.grid(True)
        if save_path:
            plt.savefig(save_path + '_gradients.png')  # Save plot if save_path is provided
        #plt.show()

    def store_transition(self, state, state_mcs, action, reward, next_state, next_state_mcs):
        with torch.no_grad():
            if torch.cuda.is_available():
                    state = state.to(self.device)
                    state_mcs = state_mcs.to(self.device)
                    action = action.to(self.device)
                    reward = reward.to(self.device)
                    next_state = next_state.to(self.device)
                    next_state_mcs = next_state_mcs.to(self.device)
            # state_concatenate, action, reward, next_state_concatenate = check_devices(state_concatenate, action, reward, next_state_concatenate)
            
            self.state_concatenate = torch.cat((state, state_mcs))
            self.next_state_concatenate = torch.cat((next_state, next_state_mcs))

            # Create a transition array
            transition = torch.hstack((self.state_concatenate, action, reward, self.next_state_concatenate)) # Tensorflow: transition = np.hstack((s, a, [r], s_))
            
            # Determine the index in the replay memory to store the transition
            index = self.pointer % cfg.META_MEMORY_CAPACITY  # replace the old memory with new memory

            # Assign the PyTorch tensor to the memory buffer
            self.memory[index, :] = transition
            # Update the pointer
            self.pointer += 1

            # Check if the memory buffer is full
            if self.pointer > self.MEMORY_CAPACITY:  # indicator for learning
                self.memory_full = True

    def store_add(self, state, state_mcs, action, reward, next_state, next_state_mcs): # not use
        with torch.no_grad():
            if torch.cuda.is_available():
                state = state.to(self.device)
                state_mcs = state_mcs.to(self.device)
                action = action.to(self.device)
                reward = reward.to(self.device)
                next_state = next_state.to(self.device)
                next_state_mcs = next_state_mcs.to(self.device)
            
            self.state_concatenate = torch.cat((state, state_mcs))
            self.next_state_concatenate = torch.cat((next_state, next_state_mcs))

            transition = np.hstack((self.state_concatenate, action, reward, self.next_state_concatenate))
            index = self.pointer % cfg.META_MEMORY_CAPACITY # replace the old memory with new memory
            self.add_memory[index, :] = transition

    # def _build_a(self, s, reuse=None, custom_getter=None):
    #     trainable = True if reuse is None else False
    #     with self.meta_graph_2.as_default():
    #         net = self.Actor(s)
    #         return net
    #         '''
    #         with tf.variable_scope('Actor', reuse=reuse, custom_getter=custom_getter):
    #             net1 = tf.keras.layers.Dense(64, activation=tf.nn.relu, name='l1', trainable=trainable)(s)
    #             # norm = 1
    #             # if norm:
    #             #     fc_mean, fc_var = tf.nn.moments(
    #             #         net1,
    #             #         axes=[0],
    #             #     )
    #             #     scale = tf.Variable(tf.ones([64]))
    #             #     shift = tf.Variable(tf.zeros([64]))
    #             #     epsilon = 0.001
    #             #     net1 = tf.nn.batch_normalization(net1, fc_mean, fc_var, shift, scale, epsilon)
    #             net1 = tf.keras.layers.Dropout(rate=cfg.DDPG_DROP_RATE)(net1)
    #             net2 = tf.keras.layers.Dense(64, activation=tf.nn.relu, name='l2', trainable=trainable)(s)
    #             net2 = tf.keras.layers.Dropout(rate=cfg.DDPG_DROP_RATE)(net1)
    #             a = tf.keras.layers.Dense(self.a_dim, activation=tf.nn.tanh, name='a', trainable=trainable)(net2)
    #             return tf.multiply(a, self.a_bound, name='scaled_a')
    #         '''

    # def _build_c(self, s, a, reuse=None, custom_getter=None):
    #     trainable = True if reuse is None else False
    #     with self.meta_graph_2.as_default():
    #         q_value = self.Critic(s, a)
    #         return q_value
    #         '''
    #         with tf.variable_scope('Critic', reuse=reuse, custom_getter=custom_getter):
    #             n_l1 = 64
    #             w1_s = tf.get_variable('w1_s', [self.s_dim, n_l1], trainable=trainable)
    #             w1_a = tf.get_variable('w1_a', [self.a_dim, n_l1], trainable=trainable)
    #             b1 = tf.get_variable('b1', [1, n_l1], trainable=trainable)
    #             net = tf.nn.relu(tf.matmul(s, w1_s) + tf.matmul(a, w1_a) + b1)
    #             return tf.keras.layers.Dense(1, trainable=trainable)(net)  # Q(s,a)
    #         '''

    def get_config_parameters(self):
        result = {
            'learning_rate_for_actor': self.LR_A,
            'learning_rate_for_critic': self.LR_C,
            'reward_discount': self.GAMMA,
            'soft_replacement': self.TAU,
            'memory_size': self.MEMORY_CAPACITY,
            'batch_size': self.BATCH_SIZE,
        }
        return result

    def clean_memory(self):
        self.memory = None
        self.memory = torch.full((self.MEMORY_CAPACITY, self.s_dim * 2 + self.a_dim + 1), -2 ** 31, dtype=torch.float32) #add
        #self.memory = np.ones((self.MEMORY_CAPACITY, self.s_dim * 2 + self.a_dim + 1), dtype=np.float32) #cancel
        #self.memory = self.memory * (-2 ** 31) #cancel
        self.pointer = 0
        self.memory_full = False

    def save(self, mode_):
        fd = cfg.DEFAULT_OUTPUT_FILE_PATH +'Meta_train/'
        if not os.path.exists(fd):
            os.mkdir(fd)

        file_path = fd + mode_
        if not os.path.exists(file_path):
            os.mkdir(file_path)     

        save_path = os.path.join(file_path, 'meta.pth')

        save_data = {
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic_optimizer_state_dict': self.critic_optimizer.state_dict(),
            # Add other necessary model components to save here
        }

        torch.save(save_data, save_path) # Tensorflow: save_path = saver.save(self.sess, path + '/meta')
        print('train model save path:\t', save_path)

    def restore(self, mode_, watch_=False):
        path = os.path.join(cfg.DEFAULT_OUTPUT_FILE_PATH, 'Meta_train', mode_)
        # path = 'Meta_train/'
        print('restore path\t', path)
    
        try:
            checkpoint = torch.load(os.path.join(path, 'meta.pth'))
        
            # Load actor and critic state dicts
            self.actor.load_state_dict(checkpoint['actor_state_dict'])
            self.critic.load_state_dict(checkpoint['critic_state_dict'])
        
            # Load actor and critic optimizer state dicts
            self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
            self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])
        
            # Optionally, load other model components from the checkpoint
            # Add the corresponding code here
        
            print('Restored model from:', os.path.join(path, 'meta.pth'))
        
        except Exception as e:
            traceback.print_exc()
        '''
        with self.meta_graph_2.as_default():
            path = 'Meta_train/'
            print('restore path\t', path)
            try:
                # saver = tf.train.import_meta_graph(path + '/rl_model.meta')
                saver = tf.train.Saver()
                saver.restore(self.sess, tf.train.latest_checkpoint(path))

                # method for watch the weights of tensor
                # test = np.array( [1,1,1,1,1,10,1,1,1,1,1,1,1] , dtype=np.float32 )
                # print('test :\t', test)
                # print( 'self.a:\t', self.sess.run( self.a, { self.S : test[None, ] } ) [0] )

            except:
                traceback.print_exc()
        '''
