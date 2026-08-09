"""
MCTS abtract implementation.
Author: Nhat Nguyen (School of Computer Science - University of Adelaide)

"""


from algos.tree import Tree
import numpy as np


class MCTS(object):
    @staticmethod
    def select(tree:Tree, tree_idx:int, epsilon: float):
        '''Return the index of the selected nodes.'''
        # Indices of available children nodes.
        children_idx = tree.get_child_idx(tree_idx)

        # Choose the child with highest UCB score.
        children_score = np.array(tree.data.score[children_idx])
        children_N = np.array(tree.data.N[children_idx])
        ucb_score = children_score + 2 * epsilon * np.sqrt(np.divide(np.log(tree.data.N[tree_idx]), children_N))
        max_idx = np.argmax(ucb_score)

        return children_idx[max_idx]

    @staticmethod
    def expand(tree:Tree, tree_idx:int, f_actions, f_terminal):
        '''Return the index of the randomly expanded nodes.'''
        # Randomly choose a node (action) from the available options.
        available_actions = tree.data.actions_to_try[tree_idx]
        next_state = np.random.choice(available_actions)

        # Remove that option.
        available_actions.remove(next_state)
        tree.data.at[tree_idx, 'actions_to_try'] = available_actions

        total_history = tree.get_state_history(tree_idx)
        total_history.append(next_state)

        # If not terminal, add selected node to the search tree.
        if not f_terminal(total_history):
            tree_idx = tree.add_leaf(tree_idx,
                                    state=next_state, 
                                    actions_to_try=f_actions(total_history),
                                    score=0,
                                    N=0)
        return tree_idx

    @staticmethod
    def roll_out(tree:Tree, tree_idx:int, f_actions, f_sampler, f_terminal):
        '''Return the rollout history.'''
        rollout_history = tree.get_state_history(tree_idx)

        # While not terminated, keep randomly choose an action.
        while True:
            available_rollout_actions = f_actions(rollout_history)
            if len(available_rollout_actions) == 0:
                break
            next_rollout_state = f_sampler(available_rollout_actions)

            # If met terminal condition, stop roll out.
            if f_terminal(rollout_history + [next_rollout_state]):
                break
            else:
                # Else append to rollout history and continue.
                rollout_history.append(next_rollout_state)

        return rollout_history

    @staticmethod
    def backprop(tree:Tree, tree_idx:int, f_score, rollout_history):
        '''Backpropagate to evaluate the selected nodes.'''
        # Node sequences to be backpropagated.
        backtrace = tree.get_seq_indice(tree_idx)

        # Retrieve current info.
        old_score = np.array(tree.data.score[backtrace])
        n = np.array(tree.data.N[backtrace])

        # Update new score.
        tree.data.loc[backtrace, 'score'] = np.divide((np.multiply(old_score, n) + f_score(rollout_history)), (n + 1))
        tree.data.loc[backtrace, 'N'] = n + 1

    @staticmethod
    def growTree(tree:Tree, tree_idx:int, epsilon:float, f_score, f_actions, f_terminal, f_sampler, f_select=select, f_backprop=backprop):
        '''MCTS growTree. Return the rollout score and history.'''
        # If the node has been fully explored, select the best successor node.
        while not tree.data.actions_to_try[tree_idx] and len(tree.get_child_idx(tree_idx)) != 0:
            tree_idx = f_select(tree, tree_idx, epsilon)

        # If reach a non-fully explored node, select a successor node to expand.
        if tree.data.actions_to_try[tree_idx]:
            tree_idx = MCTS.expand(tree, tree_idx, f_actions, f_terminal)

        # Perform rollout until the end of the episode.
        rollout_history = MCTS.roll_out(tree, tree_idx, f_actions, f_sampler, f_terminal)

        # Backpropagate to evaluate the selected nodes.
        f_backprop(tree, tree_idx, f_score, rollout_history)

        return f_score(rollout_history), rollout_history

