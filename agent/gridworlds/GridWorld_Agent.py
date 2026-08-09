"""
Abstract agent implementations for Grid World problems.
Author: Nhat Nguyen (School of Computer Science - University of Adelaide)

"""


from agent.algos.Base_Agent import TreeExhaustedException
from copy import deepcopy
from abc import abstractmethod
import numpy as np


class GridWorld_Agent():
    """
    ## Description
    An abstract implementation for agent in Grid World games.

    Args:
        N_evaluate (int): policy evalutaion cycle.
        N_traj (int): number of trajectories to evaluate.
    """
    def __init__(self, N_evaluate:int, N_traj:int):
        self.N_evaluate = N_evaluate
        self.N_traj = N_traj
        self.sampling_policy = list()
        self.max_policy = list()

    def update_belief(self):
        pass

    def update_position(self, new_position):
        self.position = new_position

    @abstractmethod
    def f_reward(self):
        pass

    def f_score(self, action_history):
        '''Utility is the joint reward minus other robots' reward.'''
        # Update the agent's action choice.
        other_robots_reward = self.f_reward(self.best_response)
        # Update the agent's action choice.
        joint_policy = deepcopy(self.best_response)
        joint_policy.update({self.index: action_history})
        return self.f_reward(joint_policy) - other_robots_reward

    def f_terminal(self, action_history):
        if action_history:
            if np.isnan(action_history[0]):
                del action_history[0]
            if len(action_history) > self.budget:
                return True
        return False

    def f_sampler(self, available_actions):
        return np.random.choice(available_actions)

    def planning(self):
        '''Planning method.'''
        # Planning start.
        stop = False
        while not stop:
            for _ in range(self.N_com_every):
                # Rollout some simulations.
                for _ in range(self.N_components):
                    self.iter += 1
                    # Simulate other robots actions.
                    self.simulate_other_robots()
                    # Grow the tree search.
                    _, rollout_path = self.f_growTree()
                    self.rollout_history.append(rollout_path)
                    # Evaluate the policies.
                    if (self.iter%self.N_evaluate) == 0:
                        for _ in range(self.N_traj):
                            self.sampling_policy.append(self.get_actions_sequence())
                            self.max_policy.append(self.get_best_nodes_sequence())
                    # Stop planning.
                    if self.iter >= self.planning_time:
                        stop = True
                # Update the distribution and share with others.
                self.updateDistribution(alpha=1, beta=max(np.power(0.95, self.iter), 0.001))
                self.communicate()

            # Compress the tree into product distribution.
            try:
                self.compress_tree(self.N_components)
            except TreeExhaustedException:
                self.communicate()
                break

    def get_best_nodes_sequence(self):
        '''Return the sequence of nodes with highest score.'''
        child_sequence = list()
        idx = self.root_idx
        while True:
            idx = self.get_best_child(idx)
            if idx:
                child_sequence.append(self.tree.data.state[idx])
            else:
                break
        # If not terminated, keep randomly choose an action.
        while True:
            available_rollout_actions = self.f_actions(child_sequence)
            if len(available_rollout_actions) == 0:
                break
            next_rollout_state = self.f_sampler(available_rollout_actions)
            # If met terminal condition, stop roll out.
            if self.f_terminal(child_sequence + [next_rollout_state]):
                break
            else:
                # Else append to rollout history and continue.
                child_sequence.append(next_rollout_state)
        return child_sequence

    def get_best_child(self, tree_idx:int):
        '''Index of the child with best Q values.'''
        # Indices of available children nodes.
        children_idx = self.tree.get_child_idx(tree_idx)
        # Return child with highest Q value.
        if len(children_idx) > 0:
            children_score = np.array(self.tree.data.score[children_idx])
            max_id = np.argmax(children_score)
            return children_idx[max_id]
        # No children to choose.
        else:
            return []

    def run(self):
        return self.planning()

