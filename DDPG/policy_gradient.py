import numpy as np
#import tensorflow.compat.v1 as tf #cancel
#tf.disable_v2_behavior() #cancel
import torch #add
import torch.nn as nn #add
import torch.optim as optim #add
import torch.nn.functional as F #add
import Configurations as cfg

# reproducible
# np.random.seed(1)
# tf.set_random_seed(1)

'''
class Actor(nn.Module):
    def __init__(self, s_dim, a_dim):
        super(Actor, self).__init__()
        self.fc1 = nn.Linear(s_dim, 10)
        self.fc2 = nn.Linear(10, a_dim)
        self.tanh = nn.Tanh()

    def forward(self, state):
        x = self.fc1(state)
        x = self.tanh(x)  # tanh activation
        all_act = self.fc2(x)
        act_prob = torch.sigmoid(all_act)  # use sigmoid to convert to probability
        return act_prob
    
class Critic(nn.Module):
    def __init__(self, s_dim):
        super(Critic, self).__init__()
        self.fc1 = nn.Linear(s_dim, 10)
        self.fc2 = nn.Linear(10, 1)

    def forward(self, state):
        x = torch.tanh(self.fc1(state))
        value = self.fc2(x)
        return value
'''
class PolicyNetwork(nn.Module):
    def __init__(self, s_dim, a_dim, lr=0.00001):
        super(PolicyNetwork, self).__init__()
        self.s_dim = s_dim
        self.a_dim = a_dim
        self.lr = lr

        # Define the layers of the neural network
        self.fc1 = nn.Linear(s_dim, 10)
        self.fc2 = nn.Linear(10, a_dim)

    def forward(self, x):
        x = torch.tanh(self.fc1(x))
        x = self.fc2(x)
        return F.sigmoid(x)

class PolicyGradient(object):
    def __init__(self, a_dim, s_dim, ON_TRAIN):
        self.a_dim = 2
        self.s_dim = s_dim
        self.lr = 0.00001
        self.gamma = 0.95
        self.memory_full = True
        self.add_memory = np.zeros((cfg.META_MEMORY_CAPACITY, s_dim * 2 + 3 + 1), dtype=np.float32)
        self.pointer = 0

        self.ep_obs, self.ep_as, self.ep_rs = [], [], []

        self._build_net()

        #self.sess = tf.Session() #cancel

        #self.sess.run(tf.global_variables_initializer()) #cancel

    def _build_net(self):
        s_dim = self.s_dim  #state dimension
        a_dim = self.a_dim  #action dimension
        lr = self.lr  # Learning rate
        policy_network = PolicyNetwork(s_dim, a_dim, lr)
        optimizer = optim.Adam(policy_network.parameters(), lr=lr)
        '''
        with tf.name_scope('inputs'):
            self.tf_obs = tf.placeholder(tf.float32, [None, self.s_dim], name="observations")
            self.tf_acts = tf.placeholder(tf.float32, [None, self.a_dim], name="actions_num")
            self.tf_vt = tf.placeholder(tf.float32, [None, ], name="actions_value")
        # fc1
        layer = tf.keras.layers.Dense(
            inputs=self.tf_obs,
            units=10,
            activation=tf.nn.tanh,  # tanh activation
            kernel_initializer=tf.random_normal_initializer(mean=0, stddev=0.3),
            bias_initializer=tf.constant_initializer(0.1),
            name='fc1'
        )
        # fc2
        all_act = tf.keras.layers.Dense(
            inputs=layer,
            units=self.a_dim,
            activation=None,
            kernel_initializer=tf.random_normal_initializer(mean=0, stddev=0.3),
            bias_initializer=tf.constant_initializer(0.1),
            name='fc2'
        )

        self.all_act_prob = tf.nn.sigmoid(all_act, name='act_prob')  # use softmax to convert to probability


        with tf.name_scope('loss'):
            # to maximize total reward (log_p * R) is to minimize -(log_p * R), and the tf only have minimize(loss)
            # neg_log_prob = tf.nn.sparse_softmax_cross_entropy_with_logits(logits=all_act, labels=self.tf_acts)   # this is negative log of chosen action
            # or in this way:
            # neg_log_prob = tf.reduce_sum(-tf.log(self.all_act_prob)*tf.one_hot(self.tf_acts, self.a_dim), axis=1)
            loss = tf.reduce_mean(self.all_act_prob)  # reward guided loss

        with tf.name_scope('train'):
            self.train_op = tf.train.AdamOptimizer(self.lr).minimize(loss)
        '''

    def choose_action(self, observation):
        prob_weights = self.sess.run(self.all_act_prob, feed_dict={self.tf_obs: observation[np.newaxis, :]})
        # action = np.random.choice(range(prob_weights.shape[1]), p=prob_weights.ravel())  # select action w.r.t the actions prob
        # print(prob_weights)
        return prob_weights[0]

    def store_transition(self, s, a, r):
        self.ep_obs.append(s)
        self.ep_as.append(a)
        self.ep_rs.append(r)

    def store_add(self, s, a, r, s_):
        transition = np.hstack((s, a, [r], s_))
        index = self.pointer % cfg.META_MEMORY_CAPACITY  # replace the old memory with new memory
        self.add_memory[index, :] = transition

    def learn(self):
        # discount and normalize episode reward
        # discounted_ep_rs_norm = self._discount_and_norm_rewards()

        # train on episode
        # print('s', np.vstack(self.ep_obs))
        # print('a', np.array(self.ep_as))
        # print('r', self.ep_rs)
        self.sess.run(self.train_op, feed_dict={
             self.tf_obs: np.vstack(self.ep_obs),  # shape=[None, n_obs]
             self.tf_acts: np.array(self.ep_as),  # shape=[None, ]
             self.tf_vt: self.ep_rs,  # shape=[None, ]
        })

        self.ep_obs, self.ep_as, self.ep_rs = [], [], []    # empty episode data
        # return discounted_ep_rs_norm

    def _discount_and_norm_rewards(self):
        # discount episode rewards
        discounted_ep_rs = np.zeros_like(self.ep_rs)
        running_add = 0
        for t in reversed(range(0, len(self.ep_rs))):
            running_add = running_add * self.gamma + self.ep_rs[t]
            discounted_ep_rs[t] = running_add
            # print(discounted_ep_rs)

        # normalize episode rewards
        # print('dis', discounted_ep_rs)
        discounted_ep_rs -= np.mean(discounted_ep_rs)
        discounted_ep_rs /= np.std(discounted_ep_rs)

        return discounted_ep_rs