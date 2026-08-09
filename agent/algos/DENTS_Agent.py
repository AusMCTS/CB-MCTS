"""
Dec-DENTS agent implementations.
Author: Nhat Nguyen (School of Computer Science - University of Adelaide)

"""


from algos.dents import DENTS
from algos.tree import Tree
from agent.algos.Base_Agent import Base_Agent
import numpy as np
import logging


class DENTS_Agent(Base_Agent):
    """
    ## Description
    An abstract implementation of Dec-DENTS agent.

    Args:
        initial_state (float): starting state of agent.
        initial_actions (list): actions at the starting state.
        initial_position (tuple[int][int]): starting position of agent.
        i (int): index of agent.
        n_agents (int): number of agents.
        alpha (float): search temperature of DENST.
        c_p (float): exploration parameter.
        budget (float): action contrainst budet.
        planning_time (float): planning time budget.
        N_components (int): number of exchanged components.
        N_com_every (int): tree compression cycle.
        logger (logging): logger file for debugging.
    
    """
    def __init__(self, initial_state:float, initial_actions: list, initial_position:list, i: int, n_agents: int, alpha:float, c_p: float, budget: float, planning_time: float, N_components: int, N_com_every: int, logger: logging = None):
        super().__init__(initial_position, i, n_agents, c_p, budget, planning_time, N_components, N_com_every, logger)
        # Each robot holds a MCTS.
        self.set_tree(initial_state, initial_actions)
        # Search temperature.
        self.alpha = alpha

    def set_tree(self, state, action):
        '''Boltzmann tree have Q value, V value, and entropy of Q value.'''
        self.tree = Tree(state=state,
                    actions_to_try=[action],
                    score=0.0,
                    value=0.0,
                    entropy_score=0.0,
                    N=0.0,
                    last_backdrop_epoch=np.nan,
                    best_rollout_path=[list()])

    def sort_node(self, immediate_children, n):
        '''Choose the leaf nodes with highest score.'''
        leaf_node = [i for i in self.tree.children.keys() if len(self.tree.children[i]) == 0]
        leaf_node = set(leaf_node).intersection(set(immediate_children.index))
        return immediate_children.loc[list(leaf_node)].nlargest(n, 'score')

    def f_backprop(self, tree:Tree, tree_idx:int, f_score, current_path:list):
        '''Backpropagation for decentralised DENTS.'''
        # Node sequences to be backpropagated.
        backtrace = tree.get_seq_indice(tree_idx, self.root_idx)
        current_score = f_score(current_path)
        DENTS.backprop(tree=tree, tree_idx=tree_idx, f_score=f_score, rollout_history=current_path)

        # Update best score, best path and current epoch.
        for i in backtrace:
            if current_score > f_score(tree.data.loc[i, 'best_rollout_path']) or tree.data.loc[i, 'best_rollout_path'] == [] or tree.data.loc[i, 'best_rollout_path'] == [[]]:
                tree.data.at[i, 'best_rollout_path'] = current_path
        tree.data.loc[backtrace, 'last_backdrop_epoch'] = self.iter

    def f_growTree(self):
        '''Method to grow the search tree.'''
        return DENTS.growTree(tree=self.tree, tree_idx=self.root_idx, epsilon=self.c_p, alpha=self.alpha, f_score=self.f_score, f_actions=self.f_actions, f_terminal=self.f_terminal, f_sampler=self.f_sampler, f_backprop=self.f_backprop)

