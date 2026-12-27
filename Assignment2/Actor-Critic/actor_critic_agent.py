import gymnasium as gym

import torch
from torch.distributions import Categorical
import torch.nn as nn
import torch.optim as optim

import numpy as np

from REINFORCE.reinforce_agents import REINFORCE_Baseline_Agent, ValueNetwork

class ActorCriticAgent(REINFORCE_Baseline_Agent):
    """Actor-Critic agent: REINFORCE with baseline (value function)"""
    def __init__(self, state_dim: int, 
                       action_dim: int, 
                       lr_policy: float = 1e-3, 
                       lr_value: float = 1e-3, 
                       gamma: float = 0.99):
        super().__init__(state_dim, action_dim, 
                         lr_policy=lr_policy, lr_value=lr_value, 
                         gamma=gamma)
        self.I = 1.0

    def reset_episode(self):
        self.I = 1.0

    # OVERRIDE
    def select_action(self, state: np.ndarray):
        """Select an action given a state"""
        s_t = torch.tensor(state, dtype=torch.float32)
        dist = torch.distributions.Categorical(self.policy(s_t))
        action = dist.sample()
        return action.item(), dist.log_prob(action)

    # Use the step-by-step update method instead of the episode-based update
    def update_step(self, state: np.ndarray,        # current state
                          log_prob_a: torch.Tensor,   # log probability of the action taken
                          reward: float,            # reward received after taking the action
                          next_state: np.ndarray,   # next state after taking the action
                          done: bool):
        """Update the actor and critic networks based on the current step"""

        v_s = self.value_net(torch.tensor(state, dtype=torch.float32))
        
        with torch.no_grad():
            v_next = torch.tensor(0.0) if done \
                        else self.value_net(torch.tensor(next_state, dtype=torch.float32))

            # compute TD-error: delta = r + gamma * V(S') - V(S)
            td_err = reward + self.gamma * v_next - v_s.detach()

        # Update the critic (value network): minimize the squared TD-error
        value_loss = -(self.I * td_err * v_s)
        self.value_optimizer.zero_grad()
        value_loss.backward()
        self.value_optimizer.step()

        # Update the actor (policy network): maximize the expected return
        policy_loss = self.I * td_err * log_prob_a
        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        self.policy_optimizer.step()

        # Update the discount factor 
        self.I *= self.gamma

        return policy_loss.item(), value_loss.item()

