import random # add
import torch # add
torch.autograd.set_detect_anomaly(True)
import torch.nn as nn # add
import torch.optim as optim # add
import torch.nn.functional as F # add
import numpy as np
import Configurations as cfg
import traceback
import os
# from torch_ema import ExponentialMovingAverage # add
# from contextlib import contextmanager # add
import time # add
import matplotlib.pyplot as plt # add # for learn()

# def move_to_gpu(*args): # for store_add()
#     return [arg.to("cuda" if torch.cuda.is_available() else "cpu") for arg in args]

# def check_devices(*args): # for store_add()
#     devices = [arg.device for arg in args]
#     unique_devices = set(devices)
    
#     if len(unique_devices) != 1:
#         #print("Variables are on different devices:", devices)
#         args = move_to_gpu(*args)
#         return args
#     #else:
#         #print("All variables are on the same device:", devices[0])
        
class Encoder(nn.Module):
    def __init__(self, vocabulary_size, embedding_dim, encoder_units, batch_size):
        super(Encoder, self).__init__() 
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        # Initialize self.hid with a tensor of ones with dimensions (1, 1, out)
        self.hid = torch.ones((1, batch_size, encoder_units)).to(self.device)  # Initialize hidden state # TensorFlow: self.hid = [tf.ones((1, out))] # self.enc_dim = 40
        self.batch_size = batch_size # TensorFlow: self.batch_sz = batch_sz
        self.encoder_units = encoder_units # TensorFlow: self.enc_units = enc_units
        self.vocabulary_size = vocabulary_size # TensorFlow: self.vocab_size =vocab_size

        # Define an embedding layer with vocab_size*2 tokens and embedding_dim dimensions
        self.embedding = nn.Embedding(vocabulary_size * 2, embedding_dim) # TensorFlow: self.embedding = tf.keras.layers.Embedding(vocab_size*2, embedding_dim)
        # Define a GRU layer with input size of embedding_dim and hidden size of enc_units
        self.gru = nn.GRU(input_size = embedding_dim, hidden_size = self.encoder_units, batch_first = True) # TensorFlow: self.gru = tf.keras.layers.GRU(self.enc_units, return_sequences=True, return_state=True, recurrent_initializer='glorot_uniform', activation=tf.keras.activations.sigmoid)
        
    def forward(self, x):
        start_time = time.time()
        
        x = x.to(self.device)  # Ensure x is on the same device as the model
        x = torch.clamp(x, -self.vocabulary_size, self.vocabulary_size - 1)
        x = torch.clamp(x, -self.vocabulary_size, self.vocabulary_size - 1)
        x = x + self.vocabulary_size # TensorFlow: x = x + self.vocab_sizenn.functional.tanh
        # onvert x to a integer (torch.int32) (equivalent to TensorFlow's int32)
        x = x.int() # TensorFlow: x = tf.cast(x,tf.int32)
        x = x.view(1, -1)
        # x = torch.tensor([x]) # TensorFlow: x = tf.convert_to_tensor([x])
        
        # Pass x through the embedding layer
        x_embedding = self.embedding(x) # TensorFlow: x = self.embedding(x)
        
        # Unpack the list of hidden states
        hidden = self.hid[0] if isinstance(self.hid, list) else self.hid
        # Pass the embedded input x through the GRU layer with initial hidden state 'hidden'
        output, state = self.gru(x_embedding, hidden) # TensorFlow: output, state = self.gru(x, initial_state=hidden)
        
        end_time = time.time()
        elapsed_time = end_time - start_time
        #print(f"ddpg Encoder Execution time: {elapsed_time} seconds")
        
        return state[0][0]
    
    def initialize_hidden_state(self):
        # PyTorch: Return a tensor of zeros with dimensions (self.batch_sz, 1, self.enc_units)
        return torch.zeros((1, self.batch_size, self.encoder_units)) # TensorFlow: return tf.zeros((self.batch_sz, self.enc_units))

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
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        # Actor network architecture
        self.fc1 = torch.nn.Linear(state_dim, 64)
        self.fc2 = torch.nn.Linear(64, 64)
        self.fc3 = torch.nn.Linear(64, action_dim)
        self.action_bound = action_bound
        self.dropout = torch.nn.Dropout(p = dropout_rate)
        
    def forward(self, state):
        start_time = time.time()
        
        state = state.to(self.device)
        # Forward pass of the actor network
        # F.relu = torch.relu
        x1 = torch.relu(self.fc1(state)) # TensorFlow: net1 = tf.keras.layers.Dense(64, activation=tf.nn.relu, name='l1', trainable=trainable)(s)
        x1_drop = self.dropout(x1) # TensorFlow: net1 = tf.keras.layers.Dropout(rate=cfg.DDPG_DROP_RATE)(net1)
        x2 = torch.relu(self.fc2(x1_drop)) # TensorFlow: net2 = tf.keras.layers.Dense(64, activation=tf.nn.relu, name='l2', trainable=trainable)(net1)
        x2_drop = self.dropout(x2) # TensorFlow: net2 = tf.keras.layers.Dropout(rate=cfg.DDPG_DROP_RATE)(net2)
        # x_clone = torch.clone(x) # avoid the inplace operation problem
        actions = torch.tanh(self.fc3(x2_drop)) # TensorFlow: a = tf.keras.layers.Dense(self.a_dim, activation=tf.nn.tanh, name='a', trainable=trainable)(net2)
        
        # Print intermediate outputs and actions for comparison
        print("DDPG Actor:")
        # print(f"Layer 1 output: {x1}")
        # print(f"Layer 2 output: {x2}")
        print(f"Actions: {actions}")
        
        end_time = time.time()
        elapsed_time = end_time - start_time
        #print(f"ddpg Actor Execution time: {elapsed_time} seconds")
        
        return actions * self.action_bound

class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        # Critic network architecture
        self.w1_s = torch.nn.Parameter(torch.randn(state_dim, 64)) # Tensorflow: w1_s = tf.get_variable('w1_s', [self.s_dim, n_l1], trainable=trainable)
        self.w1_a = torch.nn.Parameter(torch.randn(action_dim, 64)) # Tensorflow: w1_a = tf.get_variable('w1_a', [self.a_dim, n_l1], trainable=trainable)

        self.fc = torch.nn.Linear(64, 1)

    def forward(self, state, action):
        start_time = time.time()
        
        state = state.to(self.device)
        action = action.to(self.device)
        # Forward pass of the critic network
        # state @ self.w1_s equivalent: torch.matmul(state, self.w1_s)
        x_state = torch.matmul(state, self.w1_s) # Tensorflow: tf.matmul(s, w1_s)
        # action @ self.w1_a equivalent: torch.matmul(action, self.w1_a)
        x_action = torch.matmul(action, self.w1_a) # Tensorflow: tf.matmul(a, w1_a)
        x = torch.relu(x_state + x_action) # Tensorflow: net = tf.nn.relu(tf.matmul(s, w1_s) + tf.matmul(a, w1_a))
        q_value = self.fc(x) # Tensorflow: tf.keras.layers.Dense(1, trainable=trainable)(net)
        
        end_time = time.time()
        elapsed_time = end_time - start_time
        #print(f"ddpg Critic Execution time: {elapsed_time} seconds")
        
        return q_value

class DDPG(nn.Module):
    def __init__(self, a_dim, s_dim, s2_dim, onTrain):

        # Hyperparameters
        super(DDPG, self).__init__()
        # Setting a seed for reproducibility
        torch.manual_seed(0) # TensorFlow: tf.reset_default_graph()
        # Set onTrain or not
        self.is_training = onTrain # add # for not onTrain
        # Learning rate for actor
        self.LR_Actor = cfg.DDPG_LR_A
        # Learning rate for critic
        self.LR_Critic = cfg.DDPG_LR_C
        # Reward discount factor
        self.GAMMA = cfg.DDPG_GAMMA
        # Soft replacement rate
        self.TAU = cfg.DDPG_TAU
        # Memory capacity # memory at last 5 sec
        self.MEMORY_CAPACITY = cfg.DDPG_MEMORY_CAPACITY
        self.BATCH_SIZE = cfg.DDPG_BATCH_SIZE
        self.memory_full = False
        self.emb_dim = 64 # not use
        self.enc_dim = 40

        self.global_step = 0 # not use
        
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        print("ddpg Device:", self.device)  

        # Create a PyTorch tensor that filled with zeros to represent the memory buffer
        # memory: current state(s_dim + self.enc_dim) + next state(s_dim + self.enc_dim) + action(a_dim) + reward(1)
        self.memory = torch.zeros((self.MEMORY_CAPACITY, (s_dim + self.enc_dim) * 2 + a_dim + 1), dtype = torch.float32).to(self.device) # Tensorflow: self.memory = np.zeros((self.MEMORY_CAPACITY, (s_dim + self.enc_dim) * 2 + a_dim + 1), dtype=np.float32)
        self.meta_memory = torch.zeros((self.MEMORY_CAPACITY, (s_dim + self.enc_dim) * 2 + a_dim + 1), dtype = torch.float32).to(self.device) # Tensorflow: self.meta_memory = np.zeros((self.MEMORY_CAPACITY, (s_dim + self.enc_dim) * 2 + a_dim + 1), dtype=np.float32)
        self.pointer = 0
        self.meta_pointer = 0

        self.a_dim = a_dim
        self.s_dim = s_dim + self.enc_dim
        self.a_bound = 1

        self.q_target = 0 # for learn() and estimate_reward()
        self.state_concatenate = torch.tensor([]) # for store_transition() and store_add()
        self.next_state_concatenate = torch.tensor([]) # for store_transition() and store_add()  
        
        # Initialize lists to store losses and gradients # for learn()
        self.critic_losses = []
        self.actor_losses = []
        self.gradients = [] # List to store gradient values
        #self.episodes = []  # List to store episode numbers

        # Encoder initialization
        # Move models to the specified device
        self.encoder = Encoder(vocabulary_size = 100, embedding_dim = 64, encoder_units = 40, batch_size = 1).to(self.device)

        # Create actor networks
        self.actor = Actor(self.s_dim, self.a_dim, self.a_bound, cfg.DDPG_DROP_RATE).to(self.device)
        self.actor_target = Actor(self.s_dim, self.a_dim, self.a_bound, cfg.DDPG_DROP_RATE).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        # Create critic networks
        self.critic = Critic(self.s_dim, self.a_dim).to(self.device)
        self.critic_target = Critic(self.s_dim, self.a_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        # Extract actor parameters
        self.actor_params = list(self.actor.parameters()) # Tensorflow: a_params = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, scope='Actor')
        # Extract critic parameters
        self.critic_params = list(self.critic.parameters()) # Tensorflow: c_params = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, scope='Critic')

        # print('self.actor_params: ', next(self.actor.parameters()).device)
        # print('self.critic_params: ', next(self.critic.parameters()).device)
        
        # Conditionally initialize optimizers only if onTrain is True
        if onTrain: # for not onTrain
            # Define the Adam optimizers
            self.actor_optimizer = optim.Adam(self.actor_params, lr = self.LR_Actor) # Tensorflow: self.atrain = tf.train.AdamOptimizer(self.LR_Actor).minimize(a_loss, var_list=a_params)
            self.critic_optimizer = optim.Adam(self.critic_params, lr = self.LR_Critic) # Tensorflow: self.ctrain = tf.train.AdamOptimizer(self.LR_Critic).minimize(td_error, var_list=c_params)

        # actor_optimizer_params = self.actor_optimizer.param_groups[0]['params']
        # critic_optimizer_params = self.critic_optimizer.param_groups[0]['params']
        # print('self.actor_optimizer_params: ', next(iter(actor_optimizer_params)).device)
        # print('self.critic_optimizer_params: ', next(iter(critic_optimizer_params)).device)

        # # Initialize EMA with the model actor&critic and a beta value (decay rate)
        # self.ema_actor = ExponentialMovingAverage(self.actor_params, decay = 1 - self.TAU) # Tensorflow: ema = tf.train.ExponentialMovingAverage(decay=1 - cfg.DDPG_TAU)
        # self.ema_critic = ExponentialMovingAverage(self.critic_params, decay = 1 - self.TAU)

        # # Update the moving averages to the model parameters
        # # Soft update operation for Actor
        # updated_actor_params = self.ema_actor.update(self.actor_params) # Tensorflow: ema.apply(a_params)
        # # Soft update operation for Critic
        # updated_critic_params = self.ema_critic.update(self.critic_params) # Tensorflow: ema.apply(c_params)
        
        # # print('self.updated_actor_params: ', next(self.actor.parameters()).device)
        # # print('self.updated_critic_params: ', next(self.critic.parameters()).device)

        # self.target_update = [updated_actor_params, updated_critic_params] # Tensorflow: target_update = [ema.apply(a_params), ema.apply(c_params)] # soft update operation

        # # Example of using the soft update operations during inference
        # # Copy the averaged parameters to the target networks
        # self.ema_actor.copy_to(self.actor_params) 
        # self.ema_critic.copy_to(self.critic_params)

    def choose_action(self, state, state_mcs):
        #with torch.no_grad():
        state_mcs = self.encoder(state_mcs) # Tensorflow: s2 = self.sess.run(self.enc_state, {self.S2: s2})
        if torch.cuda.is_available() or torch.backends.mps.is_available():
            state = state.to(self.device)
            state_mcs = state_mcs.to(self.device)

        # concatenated
        self.state_concatenate = torch.cat((state, state_mcs)) # Tensorflow: self.s_con = np.concatenate((s, s2[0, :]))

        #self.actor.train() # add
        action = self.actor(self.state_concatenate) # Tensorflow: out = self.sess.run(self.a, {self.S: self.s_con[np.newaxis, :]})
        return action

    def estimate_reward(self, action, reward): # meta
        with torch.no_grad():
            next_actions = self.actor(self.next_state_concatenate) # Tensorflow: a_ = self._build_a(self.S_, reuse=True, custom_getter=ema_getter)
            q_values = self.critic(self.next_state_concatenate, next_actions) # Tensorflow: q_ = self._build_c(self.S_, a_, reuse=True, custom_getter=ema_getter)
            self.q_target = reward + self.GAMMA * q_values # Tensorflow: q_target = self.R + self.GAMMA * q_
            estimate_return = self.q_target # Tensorflow: estimate_return = self.sess.run(self.print_q, {self.S: self.s_con_[np.newaxis, :], self.a: a[np.newaxis, :], self.R: r[np.newaxis, :], self.S_: self.s_con_[np.newaxis, :]})
        return estimate_return[0]
    
    def learn(self, t_slot): # t_slot is add for plot gradient and loss
        if not self.is_training: # for not onTrain
            return  # Exit the function if not training
    
        critic_grad_norm = 0.0 # for plot gradient
        actor_grad_norm = 0.0 # for plot gradient
        
        self.global_step += 1 # not use

        memory_capacity = self.MEMORY_CAPACITY
        batch_size = self.BATCH_SIZE

        # Generate random indices for sampling a batch from the value of memory_capacity amount
        indices = np.random.choice(memory_capacity, batch_size)
        #indices = torch.randint(0, memory_capacity, (batch_size,))

        # Extract a batch of experiences from the replay memory buffer using random `indices`
        batch = self.memory[indices, :] # batch.shape = torch.Size([5000, 98]) # 98 = 47(current states) + 3(actions) + 1(rewards) + 47(next states)

        # Extract the current states from the batch
        batch_states = batch[:, :self.s_dim]
        # Extract the actions obtained after taking the current states from the batch
        batch_actions = batch[:, self.s_dim: self.s_dim + self.a_dim]
        # Extract the rewards obtained after taking the actions from the batch
        batch_rewards = batch[:, -self.s_dim - 1: -self.s_dim]
        # Extract the next states observed after taking the rewards from the batch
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
        # Print critic gradients
        # print("Critic Gradients:")
        # for name, param in self.critic.named_parameters():
        #     if param.grad is not None:
        #         print(name, param.grad)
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
        # Print actor gradients
        # print("\nActor Gradients:")
        # for name, param in self.actor.named_parameters():
        #     if param.grad is not None:
        #         print(name, param.grad)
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
        
        # # Track gradients for plotting
        # total_norm = 0.0 # Initialize total_norm here # add # for gradient #total_norm = []
        # for param in self.critic.parameters():
        #     if param.grad is not None:
        #         param_norm = param.grad.data.norm(2)
        #         total_norm = total_norm + param_norm.item() ** 2
        #         # gradients.extend(param.grad.data.cpu().numpy().flatten())
        # total_norm = total_norm ** (1. / 2)
        # #gradient_norms.append(total_norm)
        # self.gradients.append(total_norm)
        # # self.gradients.append(gradients)
        
        # Update target networks with soft updates
        self.soft_update(self.actor_target, self.actor)
        self.soft_update(self.critic_target, self.critic)

        # # Update actor # Train the Actor network
        # #self.critic.eval() # add
        # q_values = self.critic(batch_states, batch_actions) # Tensorflow: q = self._build_c(self.S, self.a, )
        # actor_loss = -torch.mean(q_values) # Tensorflow: a_loss = - tf.reduce_mean(q)  # maximize the q_values
        
        # # Compute the gradients of the loss with respect to the parameters
        # actor_loss.backward() # Tensorflow(self.atrain 2/3)
        # # Update EMA after gradients are computed
        # self.ema_actor.update(self.actor_params)
        # # Update the parameters based on the computed gradients
        # self.actor_optimizer.step() # Tensorflow(self.atrain 3/3)
        # # Zero the gradients
        # self.actor_optimizer.zero_grad() # Tensorflow(self.atrain 1/3): self.sess.run(self.atrain, {self.S: bs})

        # # Compute target Q value
        # #self.actor.eval() # add
        # next_batch_actions = self.actor_target(batch_next_states) # Tensorflow: a_ = self._build_a(self.S_, reuse=True, custom_getter=ema_getter) # replaced target parameters
        # #self.critic.train() # add
        # next_q_values = self.critic_target(batch_next_states, next_batch_actions) # Tensorflow: q_ = self._build_c(self.S_, a_, reuse=True, custom_getter=ema_getter)
        # self.q_target = batch_rewards + self.GAMMA * next_q_values # Tensorflow: q_target = self.R + self.GAMMA * q_

        # with control_dependencies(self.target_update): # Tensorflow: with tf.control_dependencies(target_update):  # soft replacement happened at here
        #     # Update critic # Train the Critic network
        #     critic_loss = F.mse_loss(q_values, self.q_target) # Tensorflow: td_error = tf.losses.mean_squared_error(labels=q_target, predictions=q)
        #     critic_loss.backward() # Tensorflow(self.ctrain 2/3)
        #     # retain_graph=True : 
        #     # reserve the parameters in the process of backpropagation 
        #     # when encountering two more outputs from the forward processing.
        #     self.ema_critic.update(self.critic_params)  # Update EMA after gradients are computed
        #     self.critic_optimizer.step() # Tensorflow(self.ctrain 3/3)
        #     self.critic_optimizer.zero_grad() # Tensorflow(self.ctrain 1/3): self.sess.run(self.ctrain, {self.S: bs, self.a: ba, self.R: br, self.S_: bs_})
        #     pass
        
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
    
        # Filter out zero-dimensional arrays (scalars)
        # filtered_gradients = [grad for grad in self.gradients if grad.ndim > 0]
        # if not filtered_gradients:
        #     print("No gradients with more than one dimension to plot.")
        #     return
        # gradients_flat = np.concatenate(filtered_gradients)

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
        
        # # Plot the total norm of gradients over iterations
        # plt.figure(figsize=(10, 5))
        # plt.plot(range(len(self.gradients)), self.gradients, marker='o')
        # # gradients_flat = np.concatenate(self.gradients)
        # # plt.hist(gradients_flat, bins=50, alpha=0.7, color='blue')
        # plt.xlabel('Iteration')
        # plt.ylabel('Norm')
        # plt.title('Gradient Norm')
        # if save_path:
        #     plt.savefig(save_path + '_gradients.png')  # Save plot if save_path is provided
        # #plt.show()
        
    """
    Store a transition in the replay memory.

    Parameters:
    - state (numpy.ndarray): The current state.
    - state_mcs (numpy.ndarray): Additional information about the current state.
    - action (numpy.ndarray): The action taken.
    - reward (float): The reward received.
    - next_state (numpy.ndarray): The next state.
    - next_state_mcs (numpy.ndarray): Additional information about the next state.

    Description:
    - Converts the input data into PyTorch tensors and concatenates them to form a transition.
    - Stores the transition in the replay memory, replacing old memory if the memory buffer is full.
    - Keeps track of the current position in the memory buffer.

    Returns:
    - None
    """
    def store_transition(self, state, state_mcs, action, reward, next_state, next_state_mcs):
        with torch.no_grad(): # add for encoder

            state_mcs = self.encoder(state_mcs) # TensorFlow: s2 = self.sess.run(self.enc_state, {self.S2: s2})
            next_state_mcs = self.encoder(next_state_mcs) # TensorFlow: s2_ = self.sess.run(self.enc_state, {self.S2: s2_})
            
            if torch.cuda.is_available() or torch.backends.mps.is_available():
                state = state.to(self.device)
                state_mcs = state_mcs.to(self.device)
                action = action.to(self.device)
                reward = reward.to(self.device)
                next_state = next_state.to(self.device)
                next_state_mcs = next_state_mcs.to(self.device)
                # state, state_mcs, action, reward, next_state, next_state_mcs = check_devices(state, state_mcs, action, reward, next_state, next_state_mcs)

            # Convert input data to PyTorch tensors
            # reward = torch.tensor([reward], dtype=torch.float32)

            # Concatenate state and additional information
            self.state_concatenate = torch.cat((state, state_mcs)) # TensorFlow: self.s_con = np.concatenate((s, s2[0, :]))
            # Concatenate next state and additional information
            self.next_state_concatenate = torch.cat((next_state, next_state_mcs)) # TensorFlow: self.s_con_ = np.concatenate((s_, s2_[0, :]))

            # Create a transition array
            transition = torch.hstack((self.state_concatenate, action, reward, self.next_state_concatenate))

            # Determine the index in the replay memory to store the transition
            index = self.pointer % cfg.DDPG_MEMORY_CAPACITY  # replace the old memory with new memory

            # Assign the PyTorch tensor to the memory buffer
            self.memory[index, :] = transition
            # Update the pointer
            self.pointer += 1

            # Check if the memory buffer is full
            if self.pointer > self.MEMORY_CAPACITY:
                self.memory_full = True # indicator for learning

    def add_memory(self, memory): # meta
        index = self.pointer % cfg.DDPG_MEMORY_CAPACITY

        for i in range(cfg.META_MEMORY_CAPACITY):
            self.memory[(index + i) % cfg.DDPG_MEMORY_CAPACITY, :] = memory[i]
        '''
        m_as_tensors = [torch.tensor(transition, dtype=torch.float32) for transition in memory]
        # Update the memory buffer with the PyTorch tensors
        for i, transition in enumerate(m_as_tensors):
            self.memory[(index + i) % cfg.DDPG_MEMORY_CAPACITY, :] = transition

        #for i in range(cfg.META_MEMORY_CAPACITY):
        #    self.memory[(index + i) % cfg.DDPG_MEMORY_CAPACITY, :] = m[i] #m[i] is transition
        '''
    '''
    def add_memory(self, m):
        index = self.pointer % cfg.DDPG_MEMORY_CAPACITY

        for i in range(cfg.META_MEMORY_CAPACITY):
            self.memory[(index + i) % cfg.DDPG_MEMORY_CAPACITY, :] = m[i]
    '''

    def store_add(self, state, state_mcs, action, reward, next_state, next_state_mcs): # meta
        with torch.no_grad():
            state_mcs = self.encoder(state_mcs) # TensorFlow: s2 = self.sess.run(self.enc_state, {self.S2: s2})
            next_state_mcs = self.encoder(next_state_mcs) # TensorFlow: s2_ = self.sess.run(self.enc_state, {self.S2: s2_})
            
            if torch.cuda.is_available() or torch.backends.mps.is_available():
                state = state.to(self.device)
                state_mcs = state_mcs.to(self.device)
                action = action.to(self.device)
                reward = reward.to(self.device)
                next_state = next_state.to(self.device)
                next_state_mcs = next_state_mcs.to(self.device)
                # state, state_mcs, action, reward, next_state, next_state_mcs = check_devices(state, state_mcs, action, reward, next_state, next_state_mcs)

            self.state_concatenate = torch.cat((state, state_mcs)) # TensorFlow: self.s_con = np.concatenate((s, s2[0, :]))
            self.next_state_concatenate = torch.cat((next_state, next_state_mcs)) # TensorFlow: self.s_con_ = np.concatenate((s_, s2_[0, :]))

            transition = torch.hstack((self.state_concatenate, action, reward, self.next_state_concatenate)) # TensorFlow: transition = np.hstack((self.s_con, a, [r], self.s_con_))

            index = self.meta_pointer % cfg.META_MEMORY_CAPACITY  # replace the old memory with new memory
            self.meta_memory[index, :] = transition

    def get_config_parameters(self): # not modify
        result = {
            'learning_rate_for_actor': self.LR_Actor,
            'learning_rate_for_critic': self.LR_Critic,
            'reward_discount': self.GAMMA,
            'soft_replacement': self.TAU,
            'memory_size': self.MEMORY_CAPACITY,
            'batch_size': self.BATCH_SIZE,
        }
        return result

    def clean_memory(self): # not use
        self.memory = None
        self.memory = torch.full((self.MEMORY_CAPACITY, self.s_dim * 2 + self.a_dim + 1), fill_value=-2**31, dtype=torch.float32) #add
        #self.memory = np.ones((self.MEMORY_CAPACITY, self.s_dim * 2 + self.a_dim + 1), dtype=np.float32) #cancel
        #self.memory = self.memory * (-2 ** 31) #cancel
        self.pointer = 0
        self.memory_full = False

    def save(self, mode_):
        """
        Cross-platform safe save:
        - Normalizes cfg.DEFAULT_OUTPUT_FILE_PATH (removes Windows backslashes on Linux)
        - Always saves to <DEFAULT_OUTPUT_FILE_PATH>/train/<mode_>/rl_model.pth
        """
        # Normalize base output directory (critical for Linux/WSL)
        base = os.path.normpath(str(cfg.DEFAULT_OUTPUT_FILE_PATH).replace('\\', '/'))

        # Build directories safely
        train_dir = os.path.join(base, "train")
        mode_dir  = os.path.join(train_dir, mode_)
        os.makedirs(mode_dir, exist_ok=True)

        # Create rl_model.pth path
        save_path = os.path.join(mode_dir, "rl_model.pth")

        # Pack checkpoint data
        if self.is_training:
            save_data = {
                "actor_state_dict": self.actor.state_dict(),
                "critic_state_dict": self.critic.state_dict(),
                "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
                "critic_optimizer_state_dict": self.critic_optimizer.state_dict(),
            }
        else:
            save_data = {
                "actor_state_dict": self.actor.state_dict(),
                "critic_state_dict": self.critic.state_dict(),
            }

        # Save
        torch.save(save_data, save_path)
        print("train model save path :\t", save_path)


    def restore(self, mode_, watch_=False):
        """
        Cross-platform safe restore:
        - Always restores from <DEFAULT_OUTPUT_FILE_PATH>/train/<mode_>/rl_model.pth
        - Prints ckpt path and provides fallback diagnostics if missing.
        """
        base = os.path.normpath(str(cfg.DEFAULT_OUTPUT_FILE_PATH).replace('\\', '/'))
        path = os.path.join(base, "train", mode_)
        ckpt_path = os.path.join(path, "rl_model.pth")

        print("restore path\t", path)
        print("[DEBUG] restore ckpt_path =", ckpt_path)

        try:
            if not os.path.exists(ckpt_path):
                print(f"[ERROR] checkpoint not found: {ckpt_path}")

                # Helpful diagnostics: show nearby candidates
                train_root = os.path.join(base, "train")
                print("[DEBUG] listing candidates under:", train_root)
                if os.path.exists(train_root):
                    # List a few candidates (avoid huge spam)
                    import glob
                    candidates = sorted(glob.glob(os.path.join(train_root, "**", "rl_model.pth"), recursive=True))
                    print(f"[DEBUG] found {len(candidates)} rl_model.pth candidates.")
                    for p in candidates[:20]:
                        print("  -", p)
                    if len(candidates) > 20:
                        print("  ... (more omitted)")
                else:
                    print("[DEBUG] train_root does not exist:", train_root)

                # Stop here so you see the error clearly
                raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")

            checkpoint = torch.load(ckpt_path, map_location="cpu")

            self.actor.load_state_dict(checkpoint["actor_state_dict"])
            self.critic.load_state_dict(checkpoint["critic_state_dict"])

            if self.is_training:
                # Only restore optimizers if they exist in checkpoint
                if "actor_optimizer_state_dict" in checkpoint:
                    self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer_state_dict"])
                if "critic_optimizer_state_dict" in checkpoint:
                    self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer_state_dict"])

        except Exception:
            traceback.print_exc()