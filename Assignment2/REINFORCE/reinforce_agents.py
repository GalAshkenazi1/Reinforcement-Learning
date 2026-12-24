import gymnasium as gym

import torch
from torch.distributions import Categorical
import torch.nn as nn
import torch.optim as optim

import numpy as np

# Helper classes: Policy and Value networks

class PolicyNetwork(nn.Module):
    """Return action probabilities given a state"""
    def __init__(self, state_dim: int,         # state representation dimension
                       action_dim: int,        # number of actions
                       hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        return self.net(x)

class ValueNetwork(nn.Module):
    """Return the value of a state"""
    def __init__(self, state_dim: int,         # state representation dimension
                       hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)

# Actual classes for REINFORCE + variant
class REINFORCE_Agent:
    """Raw REINFORCE agent"""
    def __init__(self, state_dim: int,         # state representation dimension
                       action_dim: int,        # number of actions
                       lr: float = 1e-3,       # learning rate
                       gamma: float = 0.99):   # discount factor
        
        self.gamma = gamma
        self.policy = PolicyNetwork(state_dim, action_dim)

        # Set optimizer to MAXIMIZE the objective
        self.policy_optimizer = optim.Adam(self.policy.parameters(), lr=lr, maximize=True)
        
        self.log_probs = []
        self.rewards = []
        self.states = []     # store states for baseline value function (inheritance)

    def select_action(self, state: np.ndarray) -> int:
        """Select an action given a state"""
        s_t = torch.tensor(state, dtype=torch.float32)
        dist = Categorical(self.policy(s_t))
        a = dist.sample()    # sample action from policy distribution
        
        self.states.append(s_t)
        self.log_probs.append(dist.log_prob(a)) 
        return a.item()

    def clear_episode_memory(self):
        """Clear the memory of the current episode"""
        self.log_probs.clear()
        self.rewards.clear()
        self.states.clear()

    def store_reward(self, reward: float):
        """Store the reward for the current timestep"""
        self.rewards.append(reward)

    def compute_returns(self) -> torch.Tensor:
        """Compute the discounted returns for the full episode"""
        returns = []
        G_t = 0.0

        # Compute from the last reward to the first, than reverse
        for r in reversed(self.rewards):
            G_t = r + self.gamma * G_t
            returns.append(G_t)
        returns.reverse()

        return torch.tensor(returns, dtype=torch.float32)

    def update(self):
        """Update the policy network using the REINFORCE algorithm"""
        returns = self.compute_returns()
        log_probs = torch.stack(self.log_probs)

        # Compute all gamma^t for algebraic simplicity
        gammas = torch.tensor([self.gamma ** t for t in range(len(returns))], dtype=torch.float32)
        
        # torch optim
        objective = (gammas * returns * log_probs).sum()

        self.policy_optimizer.zero_grad()
        objective.backward()
        self.policy_optimizer.step()
        
        self.clear_episode_memory()
        return objective.item()

class REINFORCE_Baseline_Agent(REINFORCE_Agent):
    """REINFORCE agent with a value function baseline"""

    def __init__(self, state_dim: int, 
                       action_dim: int, 
                       lr_policy: float = 1e-3, 
                       lr_value: float = 1e-3, 
                       gamma: float = 0.99):
        
        super().__init__(state_dim, action_dim, lr=lr_policy, gamma=gamma)

        self.value_net = ValueNetwork(state_dim)
        self.value_optimizer = optim.Adam(self.value_net.parameters(), lr=lr_value)

    def update(self):
        returns = self.compute_returns()
        states = torch.stack(self.states)
        log_probs = torch.stack(self.log_probs)
        
        # Eval using Baseline(S_t) = V(S_t)
        values = self.value_net(states)
        
        # 'detach()' - the value network is not updated during policy update!
        advantage = returns - values.detach()
        
        gammas = torch.tensor([self.gamma ** t for t in range(len(returns))], dtype=torch.float32)
        
        # Policy net update (maximise advantage-weighted log-probs)
        policy_loss = (gammas * advantage * log_probs).sum()
        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        self.policy_optimizer.step()
        
        # Value net update (minimise prediciton MSE)
        value_loss = nn.functional.mse_loss(values, returns)
        self.value_optimizer.zero_grad()
        value_loss.backward()
        self.value_optimizer.step()
        
        self.clear_episode_memory()
        return policy_loss.item(), value_loss.item()