"""
Boltzmann Tree Search (BTS) implementaion.
Author: Nhat Nguyen (School of Computer Science - University of Adelaide)

"""


from algos.tree import Tree
from algos.dents import DENTS
from algos.mcts import MCTS
import numpy as np


class BTS(DENTS):
    @staticmethod
    def get_q_values(tree: Tree, tree_idx: int):
        '''Return Q values of the children nodes.'''
        # Indices of available children nodes.
        children_idx = tree.get_child_idx(tree_idx)
        # Q values of children nodes.
        return np.array(tree.data.score[children_idx])

    def get_policy(tree:Tree, tree_idx:int, epsilon: float, alpha: float):
        '''Calculate the pocily at a given node using Boltzman distribution.'''
        return DENTS.get_policy(tree=tree, tree_idx=tree_idx, epsilon=epsilon, alpha=alpha, f_Q=BTS.get_q_values)
    
    def select(tree: Tree, tree_idx: int, epsilon: float, alpha: float, f_policy=get_policy):
        '''Returns the index of a child node using stochastic Boltzmann search policy.'''
        return DENTS.select(tree, tree_idx, epsilon, alpha, f_policy=f_policy)

    def growTree(tree: Tree, tree_idx: int, epsilon: float, alpha: float, f_score, f_actions, f_terminal, f_sampler, f_backprop):
        return DENTS.growTree(tree=tree, tree_idx=tree_idx, epsilon=epsilon, alpha=alpha, f_score=f_score, f_actions=f_actions, f_terminal=f_terminal, f_sampler=f_sampler, f_select=BTS.select, f_backprop=f_backprop, f_soft_backprop=None)


class AR_BTS(BTS):
    '''Boltzmann Tree Search with Average Return (AR-BTS) implementaion.'''
    def f_alpha(N_s:float):
        '''Alpha decaying function.'''
        # return 1/np.sqrt(N_s)
        return 1/np.log(np.e+N_s-1)

    def get_policy(tree: Tree, tree_idx: int, epsilon: float, alpha: float):
        '''Calculate the pocily at a given node using Boltzman distribution with decaying search temperature.'''
        # Decaying search temperature.
        parent_N = tree.data.N[tree_idx]
        alpha *= AR_BTS.f_alpha(parent_N)
        return BTS.get_policy(tree=tree, tree_idx=tree_idx, epsilon=epsilon, alpha=alpha)

    def select(tree: Tree, tree_idx: int, epsilon: float, alpha: float, f_policy=get_policy):
        '''Returns the index of a child node using stochastic Boltzmann search policy.'''
        return BTS.select(tree, tree_idx, epsilon, alpha, f_policy=f_policy)

    def backprop(tree: Tree, tree_idx: int, f_score, rollout_history):
        '''Backpropagation with average returns.'''
        return MCTS.backprop(tree_idx, f_score, rollout_history)

    def growTree(tree: Tree, tree_idx: int, epsilon: float, alpha: float, f_score, f_actions, f_terminal, f_sampler, f_backprop=backprop):
        return DENTS.growTree(tree=tree, tree_idx=tree_idx, epsilon=epsilon, alpha=alpha, f_score=f_score, f_actions=f_actions, f_terminal=f_terminal, f_sampler=f_sampler, f_select=AR_BTS.select, f_backprop=f_backprop, f_soft_backprop=None)

