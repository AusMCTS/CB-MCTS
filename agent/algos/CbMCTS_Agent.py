"""
CB-MCTS agent implementations.
Author: Nhat Nguyen (School of Computer Science - University of Adelaide)

"""


from algos.dents import AR_DENTS
from algos.bts import AR_BTS
from algos.tree import Tree
from agent.algos.DENTS_Agent import DENTS_Agent
from agent.algos.DecMCTS_Agent import DecMCTS_Agent
import numpy as np
import logging


class CbMCTS_Agent(DENTS_Agent):
    """
    ## Description
    An abstract implementation of CB-MCTS agent.

    Args:
        initial_state (float): starting state of agent.
        initial_actions (list): actions at the starting state.
        initial_position (tuple[int][int]): starting position of agent.
        i (int): index of agent.
        n_agents (int): number of agents.
        alpha (float): search temperature of DENST.
        c_p (float): exploration parameter.
        gamma (float): discount factor.
        budget (float): action contrainst budet.
        planning_time (float): planning time budget.
        N_components (int): number of exchanged components.
        N_com_every (int): tree compression cycle.
        logger (logging): logger file for debugging.
    
    """
    def __init__(self, initial_state:float, initial_actions: list, initial_position:list, i: int, n_agents: int, alpha:float, c_p: float, gamma:float, budget: float, planning_time: float, N_components: int, N_com_every: int, logger: logging = None):
        super().__init__(initial_state, initial_actions, initial_position, i, n_agents, alpha, c_p, budget, planning_time, N_components, N_com_every, logger)
        # Forgetting factor.
        self.forgetting_factor = gamma

    def set_tree(self, state, action):
        '''Boltzmann tree have Q value and entropy of Q value.'''
        self.tree = Tree(state=state,
                    actions_to_try=[action],
                    score=0.0,
                    entropy_score=0.0,
                    N=0.0,
                    last_backdrop_epoch=np.nan,
                    best_rollout_path=[list()])

    def f_backprop(self, tree:Tree, tree_idx:int, f_score, current_path:list):
        '''Backpropagation for decentralised AR-DENTS.'''
        return DecMCTS_Agent.f_backprop(self, tree, tree_idx, f_score, current_path)

    def f_growTree(self):
        '''Method to grow the search tree.'''
        # Reinitialise the decaying alpha function to deal with N_s -> 1/(1-gamma)
        # AR_DENTS.f_alpha = lambda N_s: max(1e-6, np.exp(-(N_s+1)/(1/(1-self.forgetting_factor)-N_s)))
        return AR_DENTS.growTree(tree=self.tree, tree_idx=self.root_idx, epsilon=self.c_p, alpha=self.alpha, f_score=self.f_score, f_actions=self.f_actions, f_terminal=self.f_terminal, f_sampler=self.f_sampler, f_backprop=self.f_backprop)


class CbMCTS_Agent_Ne(CbMCTS_Agent):
    """
    ## Description
    An abstract implementation of CB-MCTS agent with no entropy.

    Args:
        initial_state (float): starting state of agent.
        initial_actions (list): actions at the starting state.
        initial_position (tuple[int][int]): starting position of agent.
        i (int): index of agent.
        n_agents (int): number of agents.
        alpha (float): search temperature of DENST.
        c_p (float): exploration parameter.
        gamma (float): discount factor.
        budget (float): action contrainst budet.
        planning_time (float): planning time budget.
        N_components (int): number of exchanged components.
        N_com_every (int): tree compression cycle.
        logger (logging): logger file for debugging.
    
    """
    def __init__(self, initial_state:float, initial_actions: list, initial_position:list, i: int, n_agents: int, alpha:float, c_p: float, gamma:float, budget: float, planning_time: float, N_components: int, N_com_every: int, logger: logging = None):
        super().__init__(initial_state, initial_actions, initial_position, i, n_agents, alpha, c_p, gamma, budget, planning_time, N_components, N_com_every, logger)

    def set_tree(self, state, action):
        '''Boltzmann tree.'''
        self.tree = Tree(state=state,
                    actions_to_try=[action],
                    score=0.0,
                    N=0.0,
                    last_backdrop_epoch=np.nan,
                    best_rollout_path=[list()])

    def f_growTree(self):
        '''Method to grow the search tree.'''
        return AR_BTS.growTree(tree=self.tree, tree_idx=self.root_idx, epsilon=self.c_p, alpha=self.alpha, f_score=self.f_score, f_actions=self.f_actions, f_terminal=self.f_terminal, f_sampler=self.f_sampler, f_backprop=self.f_backprop)

