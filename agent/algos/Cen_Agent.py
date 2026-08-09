"""
Centralised MCTS planner for multi-agent.
Author: Nhat Nguyen (School of Computer Science - University of Adelaide)

"""


from algos.tree import Tree
from algos.mcts import MCTS
from algos.dents import AR_DENTS
from envs.graph import Graph
from envs.frozenlake import FrozenLake
from abc import ABC, abstractmethod
from copy import deepcopy
import numpy as np


class Cen_Agent(ABC):
    """
    ## Description
    An abstract implementation of centralised MCTS planning for multi-agent.

    Args:
        initial_state (float): starting state of agent.
        actions_to_try (dict): actions to try for each agent.
        n_agents (int): number of agents.
        c_p (float): exploration parameter.
        budget (float): action contrainst budet.
        planning_time (float): planning time budget.
    """
    def __init__(self, initial_state:float, actions_to_try:dict, n_agents:int, c_p:float, budget:float, planning_time:float):
        self.actions_to_try = actions_to_try
        self.n_agents = n_agents
        self.c_p = c_p
        self.budget = budget
        self.planning_time = planning_time
        # Index of the current root node.
        self.root_idx = 0
        # Single tree for every agents.
        self.set_tree(initial_state)

    def set_tree(self, initial_state):
        '''Set up the initial search tree.'''
        self.tree = Tree(state=initial_state,
                        actions_to_try=[self.actions_to_try[0]],
                        score=0.0,
                        N=0.0,
                        best_rollout_score=-np.inf,
                        best_rollout_path=[list()])

    @abstractmethod
    def f_score(self):
        '''Utility function.'''
        pass

    @abstractmethod
    def f_actions(self):
        '''Available functions to take.'''
        pass

    @abstractmethod
    def f_terminal(self):
        '''Terminal condition.'''
        pass

    @abstractmethod
    def f_sampler(self):
        '''Random rollout policy.'''
        pass

    def f_joint(self, edge_history:list):
        '''Joint path histories of all robots.'''
        edge_history_robots = dict()
        for i in range(self.n_agents):
            edge_history_robots[i] = list()
        for i in range(1, len(edge_history)):
            edge_history_robots[(i - 1) % self.n_agents].append(edge_history[i])
        return edge_history_robots

    def f_growTree(self):
        '''Build the search tree iteratively.'''
        return MCTS.growTree(tree=self.tree, tree_idx=self.root_idx, epsilon=self.c_p, f_score=self.f_score, f_actions=self.f_actions, f_terminal=self.f_terminal, f_sampler=self.f_sampler)

    def planning(self):
        '''Planning method.'''
        # Planning start.
        for _ in range(self.planning_time):
            # Grow the tree search.
            rollout_score, rollout_path = self.f_growTree()
            if rollout_score > self.tree.data.at[0, 'best_rollout_score']:
                self.tree.data.at[0, 'best_rollout_score'] = rollout_score
                self.tree.data.at[0, 'best_rollout_path'] = self.f_joint(rollout_path)


class Cen_Dents_Agent(Cen_Agent):
    """
    ## Description
    An abstract implementation of centralised AR-DENTS planning for multi-agent.

    Args:
        initial_state (float): starting state of agent.
        actions_to_try (dict): actions to try for each agent.
        n_agents (int): number of agents.
        c_p (float): exploration parameter.
        budget (float): action contrainst budet.
        planning_time (float): planning time budget.
        alpha (float): search temperature of DENST.
    """
    def __init__(self, initial_state:float, actions_to_try:dict, n_agents:int, c_p:float, budget:float, planning_time:float, alpha:float):
        super().__init__(initial_state, actions_to_try, n_agents, c_p, budget, planning_time)
        self.alpha = alpha

    def set_tree(self, initial_state):
        '''Boltzmann tree have Q value and entropy of Q value.'''
        self.tree = Tree(state=initial_state,
                    actions_to_try=[self.actions_to_try[0]],
                    score=0.0,
                    entropy_score=0.0,
                    N=0.0,
                    best_rollout_score=-np.inf,
                    best_rollout_path=[list()])

    def f_growTree(self):
        '''Method to grow the search tree.'''
        return AR_DENTS.growTree(tree=self.tree, tree_idx=self.root_idx, epsilon=self.c_p, alpha=self.alpha, f_score=self.f_score, f_actions=self.f_actions, f_terminal=self.f_terminal, f_sampler=self.f_sampler)

class CAR_OR_Agent(Cen_Dents_Agent):
    """
    ## Description
    An implementation of Cetralised AR-DENTS planner for oil rig inspection problem.

    Args:
        initial_state (float): starting state of agent.
        actions_to_try (dict): actions at the starting state.
        n_agents (int): number of agents.
        c_p (float): exploration parameter.
        budget (float): action contrainst budet.
        planning_time (float): planning time budget.
        alpha (float): search temperature of DENST.
        env (Graph): model of the graph.
        n_rewards (int): number of rewards in the graph.
    """
    def __init__(self, initial_state: float, actions_to_try: dict, n_agents: int, c_p: float, budget: float, alpha:float, planning_time: float, env: Graph, n_rewards:int):
        super().__init__(initial_state, actions_to_try, n_agents, c_p, budget, planning_time, alpha)
        self.env = env
        self.n_rewards = n_rewards

    def f_score(self, edge_history):
        '''Global objective function.'''
        actions_sequence = self.f_joint(edge_history)
        # Ensure the budget constrain is satisfied.
        for key in actions_sequence.keys():
            while self.env.evaluate_traj_cost(actions_sequence[key]) > self.budget:
                actions_sequence[key].pop()
        return sum(self.env.evaluate_traj_reward(actions_sequence))/self.n_rewards

    def f_actions(self, edge_history):
        '''Available functions are listed of successor nodes.'''
        return deepcopy(self.actions_to_try[len(edge_history)-1]) if len(edge_history) <= self.n_agents else self.env.find_edge(edge_history[-self.n_agents])

    def f_terminal(self, edge_history):
        '''Terminal condition is when the travelling budget of all agent expires.'''
        edge_history_robots = self.f_joint(edge_history)
        count = 0
        for robot_history in edge_history_robots.values():
            if self.env.evaluate_traj_cost(robot_history) > self.budget:
                count += 1
        return True if count == self.n_agents else False

    def f_sampler(self, available_actions):
        '''Pick next action based on its immediate reward (greedy random).'''
        pb = list()
        for i in range(len(available_actions)):
            pb.append(1 + sum(self.env.evaluate_edge_reward(available_actions[i])))
        return np.random.choice(a=available_actions, p=pb/sum(pb))


class CAR_FL_Agent(Cen_Dents_Agent):
    """
    ## Description
    An implementation of Cetralised AR-DENTS planner for frozen lake problem.

    Args:
        initial_state (float): starting state of agent.
        actions_to_try (dict): actions at the starting state.
        n_agents (int): number of agents.
        c_p (float): exploration parameter.
        budget (float): action contrainst budet.
        planning_time (float): planning time budget.
        alpha (float): search temperature of DENST.
        N_evaluate (int): policy evalutaion cycle.
        env (FrozenLakeEnv): model of the frozen lake environment.
    """
    def __init__(self, initial_state: float, actions_to_try: dict, n_agents: int, c_p: float, budget: float, alpha:float, planning_time: float, N_evaluate:int, env: FrozenLake):
        super().__init__(initial_state, actions_to_try, n_agents, c_p, budget, planning_time, alpha)
        self.N_evaluate = N_evaluate
        self.env = env
        self.sampling_policy = list()
        # Initial position of the agent.
        self.position = [0, 0]

    def f_score(self, edge_history):
        '''Global objective function.'''
        if type(edge_history) is not dict:
            # Seperate actions of each robot.
            action_history = self.f_joint(edge_history)
        else:
            action_history = edge_history
        reward = 0
        obtainted_rewards = set()
        for key in action_history.keys():
            # Pass if no info.
            if len(action_history[key]) == 0:
                continue
            # Pass if empty actions.
            if type(action_history[key][0]) is list:
                continue
            # Remove the invalid state.
            action_history[key][:] = [i for i in action_history[key] if i != -1]
            # Walk through the environment.
            position, score, _ = self.env.walk(self.position, action_history[key])
            if position not in obtainted_rewards:
                obtainted_rewards.add(position)
                reward += score
        return reward/self.n_agents

    def f_actions(self, edge_history):
        if len(edge_history) <= self.n_agents:
            return deepcopy(self.actions_to_try[len(edge_history)-1])
        else:
            # Seperate actions of each robot.
            edge_history_robots = self.f_joint(edge_history)
            # Get the index of the robot to move.
            idx = (len(edge_history)+1) % self.n_agents
            action_history = edge_history_robots[idx]
            # Remove the invalid state.
            action_history[:] = [i for i in action_history if i != -1]
            # If the robot has no more budget, return empty.
            if len(action_history) >= self.budget:
                return []
            else:
                position, _, terminated = self.env.walk(self.position, action_history)
                actions = deepcopy(self.env.action_space)
                if terminated:
                    return [-1]
                # Remove impossible actions.
                if position[0] == 0:
                    actions.remove(0)
                if position[0] == self.env.nrow - 1:
                    actions.remove(1)
                if position[1] == 0:
                    actions.remove(2)
                if position[1] == self.env.ncol - 1:
                    actions.remove(3)
                return actions

    def f_terminal(self, edge_history):
        '''Terminal condition is when the travelling budget of the agent expires.'''
        # Seperate actions of each robot.
        edge_history_robots = self.f_joint(edge_history)
        count = 0
        for idx in edge_history_robots.keys():
            if edge_history_robots[idx]:
                # Terminate if the robot has no more budget.
                if len(edge_history_robots[idx]) > self.budget:
                    count += 1
                else:
                    if edge_history_robots[idx][-1] == -1:
                        count += 1
        return True if count == self.n_agents else False

    def f_sampler(self, available_actions):
        return np.random.choice(available_actions)

    def planning(self):
        '''Planning method.'''
        # Planning start.
        for iter in range(self.planning_time):
            # Grow the tree search.
            rollout_score, rollout_path = self.f_growTree()
            if rollout_score > self.tree.data.at[0, 'best_rollout_score']:
                self.tree.data.at[0, 'best_rollout_score'] = rollout_score
                rollout_histories = self.f_joint(rollout_path)
                # Remove the invalid state.
                for idx in rollout_histories.keys():
                    rollout_histories[idx][:] = [i for i in rollout_histories[idx] if i != -1]
                self.tree.data.at[0, 'best_rollout_path'] = rollout_histories
            # Evaluate the policies.
            if ((iter+1)%self.N_evaluate) == 0:
                self.sampling_policy.append(self.tree.data.at[0, 'best_rollout_path'])

