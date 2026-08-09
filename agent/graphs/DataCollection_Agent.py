"""
Abstract agent implementations for data collection problems.
Author: Nhat Nguyen (School of Computer Science - University of Adelaide)

"""


from agent.graphs.Graph_Agent import Graph_Agent
from envs.graph import Graph
import numpy as np


class DataCollection_Agent(Graph_Agent):
    """
    ## Description
    An abstract agent class for data collection problems.

    Args:
        env (Graph): model of the graph.
        observing_range (float): range of rewards observation.
        rewards (np.array): true rewards distribution.
    """
    def __init__(self, env: Graph, observing_range: float, rewards: np.array):
        super().__init__(env, observing_range, rewards)

    def sample_reward(self):
        '''Randomly sample a reward position.'''
        return np.array([np.random.uniform(self.env.xL, self.env.xH), np.random.uniform(self.env.yL, self.env.yH)])

