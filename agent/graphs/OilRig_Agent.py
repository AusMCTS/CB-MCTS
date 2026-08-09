"""
Abstract agent implementations for oil rig inspection problems.
Author: Nhat Nguyen (School of Computer Science - University of Adelaide)

"""


from agent.graphs.Graph_Agent import Graph_Agent
from agent.algos.DecMCTS_Agent import DecMCTS_Agent
from agent.algos.CbMCTS_Agent import CbMCTS_Agent, CbMCTS_Agent_Ne
from agent.algos.Base_Agent import TreeExhaustedException
from envs.graph import Graph
from copy import deepcopy
import numpy as np


class OilRig_Agent(Graph_Agent):
    """
    ## Description
    An abstract agent class for oil rig inspection problems.

    Args:
        env (Graph): model of the graph.
        observing_range (float): range of rewards observation.
        rewards (np.array): true rewards distribution.
        locs (np.array): posistions of every oil rigs.
    """
    def __init__(self, env: Graph, observing_range: float, rewards: np.array, locs: np.array):
        super().__init__(env, observing_range, rewards)
        self.locs = locs

    def sample_reward(self):
        '''Randomly choose a reward position.'''
        while True:
            selected_indices = np.random.choice(len(self.locs))
            sample_r = self.locs[selected_indices]
            if sample_r not in self.belief_rewards:
                break
        return sample_r


class Dec_OR_Agent(OilRig_Agent, DecMCTS_Agent):
    """
    ## Description
    An implementation of Dec-MCTS agent for oil rig inspection problems.

    Args:
        initial_state (float): starting state of agent.
        initial_actions (list): actions at the starting state.
        initial_position (tuple[int][int]): starting position of agent.
        i (int): index of agent.
        n_agents (int): number of agents.
        gamma (float): discount factor of Dec-MCTS.
        c_p (float): exploration parameter.
        budget (float): action contrainst budet.
        planning_time (float): planning time budget.
        N_components (int): number of exchanged components.
        N_com_every (int): tree compression cycle.
        env (Graph): model of the graph.
        observing_range (float): range of rewards observation.
        rewards (np.array): true rewards distribution.
        locs (np.array): posistions of every oil rigs.
        logger (logging): logger file for debugging.
    """
    def __init__(self, initial_state: float, initial_actions: list, initial_position: list, i: int, n_agents: int, gamma: float, c_p: float, budget: float, planning_time: float, N_components: int, N_com_every: int, env: Graph, observing_range: float, rewards: np.array, locs: np.array, logger: any = None):
        OilRig_Agent.__init__(self, env=env, observing_range=observing_range, rewards=rewards, locs=locs)
        DecMCTS_Agent.__init__(self, initial_state, initial_actions, initial_position, i, n_agents, gamma, c_p, budget, planning_time, N_components, N_com_every, logger)


class CB_OR_Agent(OilRig_Agent, CbMCTS_Agent):
    """
    ## Description
    An implementation of CB-MCTS agent for oil rig inspection problems.

    Args:
        initial_state (float): starting state of agent.
        initial_actions (list): actions at the starting state.
        initial_position (tuple[int][int]): starting position of agent.
        i (int): index of agent.
        n_agents (int): number of agents.
        gamma (float): discount factor.
        alpha (float): search temperature.
        c_p (float): exploration parameter.
        budget (float): action contrainst budet.
        planning_time (float): planning time budget.
        N_components (int): number of exchanged components.
        N_com_every (int): tree compression cycle.
        env (Graph): model of the graph.
        observing_range (float): range of rewards observation.
        rewards (np.array): true rewards distribution.
        locs (np.array): posistions of every oil rigs.
        logger (logging): logger file for debugging.
    """
    def __init__(self, initial_state: float, initial_actions: list, initial_position: list, i: int, n_agents: int, gamma: float, c_p: float, alpha: float, budget: float, planning_time: float, N_components: int, N_com_every: int, env: Graph, observing_range: float, rewards: np.array, locs: np.array, logger: any = None):
        OilRig_Agent.__init__(self, env, observing_range, rewards, locs)
        CbMCTS_Agent.__init__(self, initial_state, initial_actions, initial_position, i, n_agents, alpha, c_p, gamma, budget, planning_time, N_components, N_com_every, logger)


class CB_OR_Agent_Ne(OilRig_Agent, CbMCTS_Agent_Ne):
    """
    ## Description
    An implementation of CB-MCTS agent with no entropy for oil rig inspection problems.

    Args:
        initial_state (float): starting state of agent.
        initial_actions (list): actions at the starting state.
        initial_position (tuple[int][int]): starting position of agent.
        i (int): index of agent.
        n_agents (int): number of agents.
        gamma (float): discount factor.
        alpha (float): search temperature.
        c_p (float): exploration parameter.
        budget (float): action contrainst budet.
        planning_time (float): planning time budget.
        N_components (int): number of exchanged components.
        N_com_every (int): tree compression cycle.
        env (Graph): model of the graph.
        observing_range (float): range of rewards observation.
        rewards (np.array): true rewards distribution.
        locs (np.array): posistions of every oil rigs.
        logger (logging): logger file for debugging.
    """
    def __init__(self, initial_state: float, initial_actions: list, initial_position: list, i: int, n_agents: int, gamma: float, c_p: float, alpha: float, budget: float, planning_time: float, N_components: int, N_com_every: int, env: Graph, observing_range: float, rewards: np.array, locs: np.array, logger: any = None):
        OilRig_Agent.__init__(self, env=env, observing_range=observing_range, rewards=rewards, locs=locs)
        CbMCTS_Agent_Ne.__init__(self, initial_state, initial_actions, initial_position, i, n_agents, alpha, c_p, gamma, budget, planning_time, N_components, N_com_every, logger)


class CB_OR_Agent_Global(OilRig_Agent, CbMCTS_Agent):
    """
    ## Description
    An implementation of CB-MCTS agent without marginal contribution.

    Args:
        initial_state (float): starting state of agent.
        initial_actions (list): actions at the starting state.
        initial_position (tuple[int][int]): starting position of agent.
        i (int): index of agent.
        n_agents (int): number of agents.
        gamma (float): discount factor.
        alpha (float): search temperature.
        c_p (float): exploration parameter.
        budget (float): action contrainst budet.
        planning_time (float): planning time budget.
        N_components (int): number of exchanged components.
        N_com_every (int): tree compression cycle.
        env (Graph): model of the graph.
        observing_range (float): range of rewards observation.
        rewards (np.array): true rewards distribution.
        locs (np.array): posistions of every oil rigs.
        logger (logging): logger file for debugging.
    """
    def __init__(self, initial_state: float, initial_actions: list, initial_position: list, i: int, n_agents: int, gamma: float, c_p: float, alpha: float, budget: float, planning_time: float, N_components: int, N_com_every: int, env: Graph, observing_range: float, rewards: np.array, locs: np.array, logger: any = None):
        OilRig_Agent.__init__(self, env=env, observing_range=observing_range, rewards=rewards, locs=locs)
        CbMCTS_Agent.__init__(self, initial_state, initial_actions, initial_position, i, n_agents, alpha, c_p, gamma, budget, planning_time, N_components, N_com_every, logger)

    def f_score(self, edge_history):
        '''Utility is the global reward.'''
        # Update the agent's action choice.
        joint_policy = deepcopy(self.best_response)
        joint_policy.update({self.index: edge_history})
        return self.f_reward(joint_policy)


class CB_OR_Agent_Ind(OilRig_Agent, CbMCTS_Agent):
    """
    ## Description
    An implementation of CB-MCTS agent without coordination.

    Args:
        initial_state (float): starting state of agent.
        initial_actions (list): actions at the starting state.
        initial_position (tuple[int][int]): starting position of agent.
        i (int): index of agent.
        n_agents (int): number of agents.
        alpha (float): search temperature.
        c_p (float): exploration parameter.
        budget (float): action contrainst budet.
        planning_time (float): planning time budget.
        env (Graph): model of the graph.
        observing_range (float): range of rewards observation.
        rewards (np.array): true rewards distribution.
        locs (np.array): posistions of every oil rigs.
        logger (logging): logger file for debugging.
    """
    def __init__(self, initial_state: float, initial_actions: list, initial_position: list, i: int, n_agents: int, c_p: float, alpha: float, budget: float, planning_time: float, env: Graph, observing_range: float, rewards: np.array, locs: np.array, logger: any = None):
        gamma = 1
        N_components = 0
        N_com_every = 0
        OilRig_Agent.__init__(self, env=env, observing_range=observing_range, rewards=rewards, locs=locs)
        CbMCTS_Agent.__init__(self, initial_state, initial_actions, initial_position, i, n_agents, alpha, c_p, gamma, budget, planning_time, N_components, N_com_every, logger)

    def planning(self):
        '''Planning method.'''
        # Planning start.
        if self.logger:
            self.logger.info("Agent {} planning...".format(self.index))
        # Grow the tree search.
        for _ in range(self.planning_time):
            self.iter += 1
            _, rollout_path = self.f_growTree()
            self.rollout_history.append(rollout_path)
        try:
            self.compress_tree(1)
        except TreeExhaustedException:
            pass

