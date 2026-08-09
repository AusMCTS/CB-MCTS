"""
Abstract agent implementations for graph problems.
Author: Nhat Nguyen (School of Computer Science - University of Adelaide)

"""


from envs.graph import Graph
from envs.prm import Euclindean_dist, minDistance
from abc import abstractmethod
from copy import deepcopy
import numpy as np


class Graph_Agent():
    """
    ## Description
    An abstract agent class for graph problems.

    Args:
        env (Graph): model of the graph.
        observing_range (float): range of rewards observation.
        rewards (np.array): true rewards distribution.
    """
    def __init__(self, env:Graph, observing_range:float, rewards:np.array):
        self.env = env
        self.obs_range = observing_range
        self.rewards = rewards
        # Number of rewards.
        self.n_rewards = len(self.rewards)
        # Belief of the environment.
        self.belief_rewards = np.zeros_like(rewards)
        # Observed rewards distrbution.
        self.observed_rewards = np.zeros_like(rewards)
        self.observed_rewards[:] = np.nan

    def update_position(self):
        '''Update the current position on the graph.'''
        latest_action = self.actions_sequence[-1]
        current_node = self.env.edges_list[int(latest_action)][1]
        self.position = self.env.find_coordinates(current_node)

    def f_reward(self, edge_history):
        '''Global objective function.'''
        return sum(self.env.evaluate_traj_reward(edge_history))/self.n_rewards

    def f_score(self, edge_history):
        '''Utility is the joint reward minus other robots' reward.'''
        other_robots_reward = self.f_reward(self.best_response)
        # Update the agent's action choice.
        joint_policy = deepcopy(self.best_response)
        joint_policy.update({self.index: edge_history})
        return self.f_reward(joint_policy) - other_robots_reward

    def f_actions(self, edge_history):
        '''Available functions are listed of successor nodes.'''
        return self.env.find_edge(edge_history[-1])

    def f_terminal(self, edge_history):
        '''Terminal condition is when the travelling budget expires.'''
        return self.env.evaluate_traj_cost(edge_history) > self.budget

    def f_sampler(self, available_actions):
        '''Pick next action based on its immediate reward (greedy random).'''
        pb = list()
        for i in range(len(available_actions)):
            pb.append(1 + sum(self.env.evaluate_edge_reward(available_actions[i])))
        return np.random.choice(a=available_actions, p=pb/sum(pb))
    
    @abstractmethod
    def sample_reward(self):
        '''Method to sample a reward position.'''
        pass

    def update_belief(self):
        '''Method to update belief about the environment.'''
        if np.isnan(self.observed_rewards).any():
            if self.logger:
                self.logger.info("Agent {} updating...".format(self.index))
            # If the agent has not moved.
            if len(self.actions_sequence) == 0:
                # Rewards that within obseration range from the starting position.
                for idx, r in enumerate(self.rewards):
                    if Euclindean_dist(r, self.position) <= self.obs_range:
                        self.observed_rewards[idx] = r
                        self.belief_rewards[idx] = r
                    else:
                        # Sample randome reward that are not in observable range.
                        while True:
                            sampled_r = self.sample_reward()
                            if Euclindean_dist(sampled_r, self.position) > self.obs_range:
                                break
                        self.belief_rewards[idx] = sampled_r
            else:
                # Rewards that within observation range from the last traversed edge.
                last_action = self.actions_sequence[-1]
                start =  self.env.edges_list[int(last_action)][0]
                end =  self.env.edges_list[int(last_action)][1]
                for idx, r in enumerate(self.rewards):
                    if minDistance(self.env.nodes[start], self.env.nodes[end], r) <= self.obs_range:
                        self.observed_rewards[idx] = r
                        self.belief_rewards[idx] = r
                # Sample randome reward that are not in observable range.
                for idx, r in enumerate(self.observed_rewards):
                    if np.isnan(r).all():
                        # Make sure to check every traversed edges.
                        while True:
                            count = 0
                            sampled_r = self.sample_reward()
                            for action in self.actions_sequence:
                                start =  self.env.edges_list[int(action)][0]
                                end =  self.env.edges_list[int(action)][1]
                                if minDistance(self.env.nodes[start], self.env.nodes[end], r) <= self.obs_range:
                                    break
                                else:
                                    count += 1
                            if count == len(self.actions_sequence):
                                break
                        self.belief_rewards[idx] = sampled_r

            # Update the true locations of observed rewards.
            self.env.reset_reward(self.n_rewards)
            self.env.add_reward(self.belief_rewards)

