"""
D-Chain problem agent implementations.
Author: Nhat Nguyen (School of Computer Science - University of Adelaide)

"""


from agent.gridworlds.GridWorld_Agent import GridWorld_Agent
from agent.algos.DecMCTS_Agent import DecMCTS_Agent
from agent.algos.BTS_Agent import BTS_Agent
from agent.algos.DENTS_Agent import DENTS_Agent
from agent.algos.CbMCTS_Agent import CbMCTS_Agent, CbMCTS_Agent_Ne
from envs.dchain import DChain
import numpy as np


class DChain_Agent(GridWorld_Agent):
    """
    ## Description
    An implementation for agent for D-chian problem.

    Args:
        N_evaluate (int): policy evalutaion cycle.
        N_traj (int): number of trajectories to evaluate.
        env (DChain): model of the D-chain.
    """
    def __init__(self, N_evaluate: int, N_traj: int, env:DChain):
        super().__init__(N_evaluate, N_traj)
        self.env = env

    def f_reward(self, action_history):
        if type(action_history) is dict:
            reward = set()
            for key in action_history.keys():
                if len(action_history[key]) == 0:
                    continue
                col = action_history[key].count(0) % self.budget
                row_count = dict()
                for action in range(1, self.env.action_space):
                    row_count[action] = action_history[key].count(action)
                row = sum(row_count.values())
                if row:
                    row = max(row_count, key=row_count.get)
                reward.add((row, col))
            a = 0
            for r in reward:
                a += self.env.desc[r[0], r[1]]
            return a/self.env.max_reward
        else:
            if len(action_history) == 0:
                return 0
            col = action_history.count(0) % self.budget
            row_count = dict()
            for action in range(1, self.env.action_space):
                row_count[action] = action_history.count(action)
            row = sum(row_count.values())
            if row:
                row = max(row_count, key=row_count.get)
            return self.env.desc[row, col]/self.env.max_reward

    def f_actions(self, action_history):
        if np.isnan(action_history[0]):
            del action_history[0]
        if action_history[-1] != 0 or len(action_history) >= self.budget:
            return []
        return list(range(self.env.action_space))


class Dec_DChain_Agent(DChain_Agent, DecMCTS_Agent):
    """
    ## Description
    An implementation of Dec-MCTS agent for D-chain problem.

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
        env (DChain): model of the D-chain.
        logger (logging): logger file for debugging.
    """
    def __init__(self, initial_state: float, initial_actions: list, initial_position: list, i: int, n_agents: int, gamma: float, c_p: float, budget: float, planning_time: float, N_components: int, N_com_every: int, env:DChain, N_evaluate:int, N_traj:int, logger: any = None):
        DChain_Agent.__init__(self, N_evaluate, N_traj, env)
        DecMCTS_Agent.__init__(self, initial_state, initial_actions, initial_position, i, n_agents, gamma, c_p, budget, planning_time, N_components, N_com_every, logger)


class BTS_DChain_Agent(DChain_Agent, BTS_Agent):
    """
    ## Description
    An implementation of Dec-BTS agent for D-chain problem.

    Args:
        initial_state (float): starting state of agent.
        initial_actions (list): actions at the starting state.
        initial_position (tuple[int][int]): starting position of agent.
        i (int): index of agent.
        n_agents (int): number of agents.
        alpha (float): search temperature for BTS.
        c_p (float): exploration parameter.
        budget (float): action contrainst budet.
        planning_time (float): planning time budget.
        N_components (int): number of exchanged components.
        N_com_every (int): tree compression cycle.
        env (DChain): model of the D-chain.
        logger (logging): logger file for debugging.
    """
    def __init__(self, initial_state: float, initial_actions: list, initial_position: list, i: int, n_agents: int, alpha: float, c_p: float, budget: float, planning_time: float, N_components: int, N_com_every: int, env:DChain, N_evaluate:int, N_traj:int, logger: any = None):
        DChain_Agent.__init__(self, N_evaluate, N_traj, env)
        BTS_Agent.__init__(self, initial_state, initial_actions, initial_position, i, n_agents, alpha, c_p, budget, planning_time, N_components, N_com_every, logger)


class DENTS_DChain_Agent(DChain_Agent, DENTS_Agent):
    """
    ## Description
    An implementation of Dec-DENTS agent for D-chain problem.

    Args:
        initial_state (float): starting state of agent.
        initial_actions (list): actions at the starting state.
        initial_position (tuple[int][int]): starting position of agent.
        i (int): index of agent.
        n_agents (int): number of agents.
        alpha (float): search temperature for DENTS.
        c_p (float): exploration parameter.
        budget (float): action contrainst budet.
        planning_time (float): planning time budget.
        N_components (int): number of exchanged components.
        N_com_every (int): tree compression cycle.
        env (DChain): model of the D-chain.
        logger (logging): logger file for debugging.
    """
    def __init__(self, initial_state: float, initial_actions: list, initial_position: list, i: int, n_agents: int, alpha: float, c_p: float, budget: float, planning_time: float, N_components: int, N_com_every: int, env:DChain, N_evaluate:int, N_traj:int, logger: any = None):
        DChain_Agent.__init__(self, N_evaluate, N_traj, env)
        DENTS_Agent.__init__(self, initial_state, initial_actions, initial_position, i, n_agents, alpha, c_p, budget, planning_time, N_components, N_com_every, logger)


class CB_DChain_Agent(DChain_Agent, CbMCTS_Agent):
    """
    ## Description
    An implementation of CB-MCTS agent for D-chain problem.

    Args:
        initial_state (float): starting state of agent.
        initial_actions (list): actions at the starting state.
        initial_position (tuple[int][int]): starting position of agent.
        i (int): index of agent.
        n_agents (int): number of agents.
        alpha (float): search temperature for DENTS.
        c_p (float): exploration parameter.
        gamma (float): exploration parameter.
        budget (float): action contrainst budet.
        planning_time (float): planning time budget.
        N_components (int): number of exchanged components.
        N_com_every (int): tree compression cycle.
        env (DChain): model of the D-chain.
        logger (logging): logger file for debugging.
    """
    def __init__(self, initial_state: float, initial_actions: list, initial_position: list, i: int, n_agents: int, alpha: float, c_p: float, gamma:float, budget: float, planning_time: float, N_components: int, N_com_every: int, env:DChain, N_evaluate:int, N_traj:int, logger: any = None):
        DChain_Agent.__init__(self, N_evaluate, N_traj, env)
        CbMCTS_Agent.__init__(self, initial_state, initial_actions, initial_position, i, n_agents, alpha, c_p, gamma, budget, planning_time, N_components, N_com_every, logger)


class CB_DChain_Agent_Ne(DChain_Agent, CbMCTS_Agent_Ne):
    """
    ## Description
    An implementation of CB-MCTS agent with no entropy for D-chain problem.

    Args:
        initial_state (float): starting state of agent.
        initial_actions (list): actions at the starting state.
        initial_position (tuple[int][int]): starting position of agent.
        i (int): index of agent.
        n_agents (int): number of agents.
        alpha (float): search temperature for DENTS.
        c_p (float): exploration parameter.
        gamma (float): exploration parameter.
        budget (float): action contrainst budet.
        planning_time (float): planning time budget.
        N_components (int): number of exchanged components.
        N_com_every (int): tree compression cycle.
        env (DChain): model of the D-chain.
        logger (logging): logger file for debugging.
    """
    def __init__(self, initial_state: float, initial_actions: list, initial_position: list, i: int, n_agents: int, alpha: float, c_p: float, gamma:float, budget: float, planning_time: float, N_components: int, N_com_every: int, env:DChain, N_evaluate:int, N_traj:int, logger: any = None):
        DChain_Agent.__init__(self, N_evaluate, N_traj, env)
        CbMCTS_Agent_Ne.__init__(self, initial_state, initial_actions, initial_position, i, n_agents, alpha, c_p, gamma, budget, planning_time, N_components, N_com_every, logger)

