"""
Decaying ENtropy Tree Search (DENTS) implementaion.
Author: Nhat Nguyen (School of Computer Science - University of Adelaide)

"""


from algos.mcts import MCTS
from algos.tree import Tree
import numpy as np


class DENTS(MCTS):
    @staticmethod
    def f_beta(N_s):
        '''Beta decaying function.'''
        # return 1/np.sqrt(N_s)
        return 1/np.log(np.e+N_s-1)

    @staticmethod
    def get_soft_q_values(tree:Tree, tree_idx:int, f_beta=f_beta):
        '''Calculate the soft Q values at a given node.'''
        # Indices of available children nodes.
        children_idx = tree.get_child_idx(tree_idx)
        # Q values of children nodes.
        children_score = np.array(tree.data.score[children_idx])
        # Q entropy of children nodes.
        children_entropy = np.array(tree.data.entropy_score[children_idx])
        # Number of visisted.
        parent_N = tree.data.N[tree_idx]
        # Q(s,a) + beta(N(s))*H_Q(s,a).
        return children_score + np.multiply(f_beta(parent_N), children_entropy)

    @staticmethod
    def get_policy(tree:Tree, tree_idx:int, epsilon: float, alpha: float, f_Q=get_soft_q_values):
        '''Calculate the pocily at a given node using Boltzman distribution with decaying entropy.'''
        # Indices of available children nodes.
        children_idx = tree.get_child_idx(tree_idx)
        # Number of children nodes.
        n_children = len(children_idx)
        # Number of visisted.
        parent_N = tree.data.N[tree_idx]

        # Soft Q values.
        soft_children_score = f_Q(tree=tree, tree_idx=tree_idx)
        # Normalization term.
        norm_term = np.max(np.divide(soft_children_score, alpha))

        # Boltzman probabilities.
        parent_lamda = min(1, np.divide(epsilon, np.log(np.e+parent_N)))
        children_rho = np.exp((np.divide(soft_children_score, alpha) - norm_term))
        children_prob = np.multiply((1-parent_lamda)/sum(children_rho), children_rho) + np.divide(parent_lamda, n_children)
        
        return children_prob

    def select(tree: Tree, tree_idx: int, epsilon: float, alpha: float, f_policy=get_policy):
        '''Returns the index of a child node using stochastic Boltzmann search policy.'''
        # Indices of available children nodes.
        children_idx = tree.get_child_idx(tree_idx)
        # Boltzman probabilities.
        children_prob = f_policy(tree=tree, tree_idx=tree_idx, epsilon=epsilon, alpha=alpha)
        return np.random.choice(a=children_idx, replace=False, p=children_prob)
    
    @staticmethod
    def soft_backprop(tree:Tree, tree_idx:int, epsilon:float, alpha:float, f_policy=get_policy):
        '''Entropy backpropagation.'''
        # Node sequences to be backpropagated.
        backtrace = tree.get_seq_indice(tree_idx)

        # Walk backwards from the leaf.
        for node in backtrace[::-1]:
            # Index of the children.
            children_idx = tree.get_child_idx(node)
            if len(children_idx) > 0:
                # Policy at current node pi(s).
                children_prob = f_policy(tree=tree, tree_idx=node, epsilon=epsilon, alpha=alpha)
                # H_Q(s,a).
                children_entropy_score = tree.data.entropy_score[children_idx]
                # H_V(s) = H(pi(s)) + sum(pi(a|s)*H_Q(s,a)).
                # Deterministic transition so H_Q = H_V
                tree.data.loc[node, 'entropy_score'] = -np.sum(children_prob*np.log(children_prob)) + np.sum(children_prob*children_entropy_score)

    def backprop(tree:Tree, tree_idx:int, f_score, rollout_history):
        '''Backpropagation using Bellman backups.'''
        # Node sequences to be backpropagated.
        backtrace = tree.get_seq_indice(tree_idx)
        if np.isnan(rollout_history[0]):
            del rollout_history[0]

        # Walk backwards from the leaf.
        for node in backtrace[::-1]:
            # Depth of the node.
            depth = int(tree.data.depth[node])
            # Number of visited times.
            n = tree.data.N[node]
            # Index of the children.
            children_idx = tree.get_child_idx(node)
            # children_value = np.array(tree.data.value[children_idx])
            # children_N = np.array(tree.data.N[children_idx])

            # Action value R(s,a).
            immediate_reward = f_score(rollout_history[:depth]) - f_score(rollout_history[:depth-1])
            # Q value Q(s,a).
            tree.data.loc[node, 'score'] = immediate_reward
            # Increment number of visited N(s).
            tree.data.loc[node, 'N'] = n+1

            # State value V(s).
            if n == 0:
                # V(s) = V_init(s).
                tree.data.loc[node, 'value'] = f_score(rollout_history) - f_score(rollout_history[:depth])
            else:
                if len(children_idx) > 0:
                    # V(s) = max(Q(s,a)).
                    tree.data.loc[node, 'value'] = np.max(tree.data.score[children_idx])
                    # Q(s,a) = R(s,a) + E_{s'}[V(s')] with s' \in children of (s,a).
                    # tree.data.loc[node, 'score'] += np.sum(np.multiply(children_value, children_N))/sum(children_N)
            # Deterministic transition so each state only as one successor.
            tree.data.loc[node, 'score'] += tree.data.loc[node, 'value']

    def growTree(tree:Tree, tree_idx:int, epsilon:float, alpha:float, f_score, f_actions, f_terminal, f_sampler, f_select=select, f_backprop=backprop, f_soft_backprop=soft_backprop):
        '''Return the rollout score and history.'''
        # If the node has been fully explored, select the best successor node.
        while not tree.data.actions_to_try[tree_idx] and len(tree.get_child_idx(tree_idx)) != 0:
            tree_idx = f_select(tree, tree_idx, epsilon, alpha)

        # If reach a non-fully explored node, select a successor node to expand.
        if tree.data.actions_to_try[tree_idx]:
            tree_idx = DENTS.expand(tree, tree_idx, f_actions, f_terminal)

        # Perform rollout until the end of the episode.
        rollout_history = DENTS.roll_out(tree, tree_idx, f_actions, f_sampler, f_terminal)

        # Backpropagate to evaluate the selected nodes.
        f_backprop(tree, tree_idx, f_score, rollout_history)
        if f_soft_backprop:
            f_soft_backprop(tree, tree_idx, epsilon, alpha)

        return f_score(rollout_history), rollout_history


class AR_DENTS(DENTS):
    '''Decaying ENtropy Tree Search with Average Return (AR-DENTS) implementaion.'''
    def f_alpha(N_s:float):
        '''Alpha decaying function.'''
        # return 1/np.sqrt(N_s)
        return 1/np.log(np.e+N_s-1)

    def get_policy(tree:Tree, tree_idx:int, epsilon: float, alpha: float):
        '''Calculate the pocily at a given node using Boltzman distribution with decaying entropy and search temperature.'''
        # Decaying search temperature.
        parent_N = tree.data.N[tree_idx]
        alpha *= AR_DENTS.f_alpha(parent_N)
        return DENTS.get_policy(tree=tree, tree_idx=tree_idx, epsilon=epsilon, alpha=alpha)
    
    def select(tree: Tree, tree_idx: int, epsilon: float, alpha: float, f_policy=get_policy):
        '''Returns the index of a child node using stochastic Boltzmann search policy.'''
        return DENTS.select(tree=tree, tree_idx=tree_idx, epsilon=epsilon, alpha=alpha, f_policy=f_policy)

    def soft_backprop(tree:Tree, tree_idx:int, epsilon:float, alpha:float, f_policy=get_policy):
        '''Entropy backup.'''
        return DENTS.soft_backprop(tree=tree, tree_idx=tree_idx, epsilon=epsilon, alpha=alpha, f_policy=f_policy)

    def backprop(tree: Tree, tree_idx: int, f_score, rollout_history):
        '''Backpropagation with average returns.'''
        return MCTS.backprop(tree=tree, tree_idx=tree_idx, f_score=f_score, rollout_history=rollout_history)

    def growTree(tree: Tree, tree_idx: int, epsilon: float, alpha: float, f_score, f_actions, f_terminal, f_sampler, f_backprop=backprop):
        return DENTS.growTree(tree=tree, tree_idx=tree_idx, epsilon=epsilon, alpha=alpha, f_score=f_score, f_actions=f_actions, f_terminal=f_terminal, f_sampler=f_sampler, f_select=AR_DENTS.select, f_backprop=f_backprop, f_soft_backprop=AR_DENTS.soft_backprop)

