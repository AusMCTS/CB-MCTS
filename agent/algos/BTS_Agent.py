"""
Dec-BTS agent implementations.
Author: Nhat Nguyen (School of Computer Science - University of Adelaide)

"""


from algos.bts import BTS
from algos.tree import Tree
from agent.algos.DENTS_Agent import DENTS_Agent
import numpy as np
import logging


class BTS_Agent(DENTS_Agent):
    """
    ## Description
    An abstract implementation of Dec-BTS agent.

    Args:
        initial_state (float): starting state of agent.
        initial_actions (list): actions at the starting state.
        initial_position (tuple[int][int]): starting position of agent.
        i (int): index of agent.
        n_agents (int): number of agents.
        alpha (float): search temperature of BTS.
        c_p (float): exploration parameter.
        budget (float): action contrainst budet.
        planning_time (float): planning time budget.
        N_components (int): number of exchanged components.
        N_com_every (int): tree compression cycle.
        logger (logging): logger file for debugging.
    
    """
    def __init__(self, initial_state: float, initial_actions: list, initial_position: list, i: int, n_agents: int, alpha: float, c_p: float, budget: float, planning_time: float, N_components: int, N_com_every: int, logger: logging = None):
        super().__init__(initial_state, initial_actions, initial_position, i, n_agents, alpha, c_p, budget, planning_time, N_components, N_com_every, logger)

    def set_tree(self, state, action):
        '''Boltzmann tree have both Q and V values.'''
        self.tree = Tree(state=state,
                    actions_to_try=[action],
                    score=0.0,
                    value=0.0,
                    N=0.0,
                    last_backdrop_epoch=np.nan,
                    best_rollout_path=[list()])

    def f_backprop(self, tree:Tree, tree_idx:int, f_score, current_path:list):
        '''Backpropagation for decentralised BTS.'''
        # Node sequences to be backpropagated.
        backtrace = tree.get_seq_indice(tree_idx, self.root_idx)
        current_score = f_score(current_path)
        BTS.backprop(tree=tree, tree_idx=tree_idx, f_score=f_score, rollout_history=current_path)

        # Update best score, best path and current epoch.
        for i in backtrace:
            if current_score > f_score(tree.data.loc[i, 'best_rollout_path']) or tree.data.loc[i, 'best_rollout_path'] == [] or tree.data.loc[i, 'best_rollout_path'] == [[]]:
                tree.data.at[i, 'best_rollout_path'] = current_path
        tree.data.loc[backtrace, 'last_backdrop_epoch'] = self.iter

    def f_growTree(self):
        '''Method to grow the search tree.'''
        return BTS.growTree(tree=self.tree, tree_idx=self.root_idx, epsilon=self.c_p, alpha=self.alpha, f_score=self.f_score, f_actions=self.f_actions, f_terminal=self.f_terminal, f_sampler=self.f_sampler, f_backprop=self.f_backprop)

