import os
import sys

import torch
from torch.distributions import Categorical

import numpy as np

# reinforce_agents.py is in the neighboring REINFORCE folder, which Python does not search by default
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "REINFORCE"))
from reinforce_agents import REINFORCE_Baseline_Agent

class ActorCriticAgent(REINFORCE_Baseline_Agent):
    """One-step Actor-Critic agent. Same networks, optimizers and initial weights (for the same seed) as
    REINFORCE with baseline, but both networks are updated after every environment step"""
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
        dist = Categorical(self.policy(s_t))
        action = dist.sample()
        return action.item(), dist.log_prob(action)

    # Use the step-by-step update method instead of the episode-based update
    def update_step(self, state: np.ndarray,        # current state
                          log_prob_a: torch.Tensor,   # log probability of the action taken
                          reward: float,            # reward received after taking the action
                          next_state: np.ndarray,   # next state after taking the action
                          terminated: bool):        # next state is terminal (the pole fell)
        """Update the actor and critic networks based on the current step.
        Reaching the 500-step limit is NOT terminal: the episode is only cut there, so V(S') still counts.
        Returns the policy objective, the value loss, the TD-error and the policy gradient norm"""

        v_s = self.value_net(torch.tensor(state, dtype=torch.float32))
        
        with torch.no_grad():
            v_next = torch.tensor(0.0) if terminated \
                        else self.value_net(torch.tensor(next_state, dtype=torch.float32))

            # compute TD-error: delta = r + gamma * V(S') - V(S)
            td_err = reward + self.gamma * v_next - v_s.detach()

        # Update the critic (value network): minimize the squared TD-error.
        # The gradient of this loss is -I * delta * grad V(S), the semi-gradient of I * delta^2 / 2
        value_loss = -(self.I * td_err * v_s)
        self.value_optimizer.zero_grad()
        value_loss.backward()
        self.value_optimizer.step()

        # Update the actor (policy network): maximize the expected return
        policy_loss = self.I * td_err * log_prob_a
        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        grad_norm = torch.sqrt(sum((p.grad ** 2).sum() for p in self.policy.parameters()))
        self.policy_optimizer.step()

        # Update the discount factor 
        self.I *= self.gamma

        return policy_loss.item(), value_loss.item(), td_err.item(), grad_norm.item()
