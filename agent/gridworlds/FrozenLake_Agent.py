"""
Frozen lake problem agent implementations.
Author: Nhat Nguyen (School of Computer Science - University of Adelaide)

"""


from agent.gridworlds.GridWorld_Agent import GridWorld_Agent
from agent.algos.DecMCTS_Agent import DecMCTS_Agent
from agent.algos.BTS_Agent import BTS_Agent
from agent.algos.DENTS_Agent import DENTS_Agent
from agent.algos.CbMCTS_Agent import CbMCTS_Agent, CbMCTS_Agent_Ne
from envs.frozenlake import FrozenLake
from copy import deepcopy
import numpy as np


class FrozenLake_Agent(GridWorld_Agent):
    """
    ## Description
    An implementation for agent for frozen lake problem.

    Args:
        N_evaluate (int): policy evalutaion cycle.
        N_traj (int): number of trajectories to evaluate.
        env (FrozenLake): model of the Frozen Lake game.
    """
    def __init__(self, N_evaluate: int, N_traj: int, env:FrozenLake):
        super().__init__(N_evaluate, N_traj)
        self.env = env

    def f_reward(self, action_history):
        if type(action_history) is dict:
            reward = 0
            obtainted_rewards = set()
            for key in action_history.keys():
                # Pass if no info.
                if len(action_history[key]) == 0:
                    continue
                # Pass if empty actions.
                if type(action_history[key][0]) is list:
                    continue
                # Remove the nan state.
                if np.isnan(action_history[key][0]):
                    del action_history[key][0]
                position, score, _ = self.env.walk(self.position, action_history[key])
                if position not in obtainted_rewards:
                    obtainted_rewards.add(position)
                    reward += score
        else:
            if len(action_history) == 0:
                return 0
            if np.isnan(action_history[0]):
                del action_history[0]
            position, reward, _ = self.env.walk(self.position, action_history)
        return reward/self.n_agents

    def f_actions(self, action_history):
        if np.isnan(action_history[0]):
            del action_history[0]
        if len(action_history) >= self.budget:
            return []
        else:
            position, _, terminated = self.env.walk(self.position, action_history)
            actions = deepcopy(self.env.action_space)
            if terminated:
                return []
            if position[0] == 0:
                actions.remove(0)
            if position[0] == self.env.nrow - 1:
                actions.remove(1)
            if position[1] == 0:
                actions.remove(2)
            if position[1] == self.env.ncol - 1:
                actions.remove(3)
            return actions


class Dec_FL_Agent(FrozenLake_Agent, DecMCTS_Agent):
    """
    ## Description
    An implementation of Dec-MCTS agent for frozen lake problem.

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
        env (FrozenLake): model of the frozen lake.
        logger (logging): logger file for debugging.
    """
    def __init__(self, initial_state: float, initial_actions: list, initial_position: list, i: int, n_agents: int, gamma: float, c_p: float, budget: float, planning_time: float, N_components: int, N_com_every: int, env:FrozenLake, N_evaluate:int, N_traj:int, logger: any = None):
        FrozenLake_Agent.__init__(self, N_evaluate, N_traj, env)
        DecMCTS_Agent.__init__(self, initial_state, initial_actions, initial_position, i, n_agents, gamma, c_p, budget, planning_time, N_components, N_com_every, logger)


class BTS_FL_Agent(FrozenLake_Agent, BTS_Agent):
    """
    ## Description
    An implementation of Dec-BTS agent for frozen lake problem.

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
        env (FrozenLake): model of the frozen lake.
        logger (logging): logger file for debugging.
    """
    def __init__(self, initial_state: float, initial_actions: list, initial_position: list, i: int, n_agents: int, alpha: float, c_p: float, budget: float, planning_time: float, N_components: int, N_com_every: int, env:FrozenLake, N_evaluate:int, N_traj:int, logger: any = None):
        FrozenLake_Agent.__init__(self, N_evaluate, N_traj, env)
        BTS_Agent.__init__(self, initial_state, initial_actions, initial_position, i, n_agents, alpha, c_p, budget, planning_time, N_components, N_com_every, logger)


class DENTS_FL_Agent(FrozenLake_Agent, DENTS_Agent):
    """
    ## Description
    An implementation of Dec-DENTS agent for frozen lake problem.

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
        env (FrozenLake): model of the frozen lake.
        logger (logging): logger file for debugging.
    """
    def __init__(self, initial_state: float, initial_actions: list, initial_position: list, i: int, n_agents: int, alpha: float, c_p: float, budget: float, planning_time: float, N_components: int, N_com_every: int, env:FrozenLake, N_evaluate:int, N_traj:int, logger: any = None):
        FrozenLake_Agent.__init__(self, N_evaluate, N_traj, env)
        DENTS_Agent.__init__(self, initial_state, initial_actions, initial_position, i, n_agents, alpha, c_p, budget, planning_time, N_components, N_com_every, logger)


class CB_FL_Agent(FrozenLake_Agent, CbMCTS_Agent):
    """
    ## Description
    An implementation of CB-MCTS agent for frozen lake problem.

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
        env (FrozenLake): model of the frozen lake.
        logger (logging): logger file for debugging.
    """
    def __init__(self, initial_state: float, initial_actions: list, initial_position: list, i: int, n_agents: int, alpha: float, c_p: float, gamma:float, budget: float, planning_time: float, N_components: int, N_com_every: int, env:FrozenLake, N_evaluate:int, N_traj:int, logger: any = None):
        FrozenLake_Agent.__init__(self, N_evaluate, N_traj, env)
        CbMCTS_Agent.__init__(self, initial_state, initial_actions, initial_position, i, n_agents, alpha, c_p, gamma, budget, planning_time, N_components, N_com_every, logger)


class CB_FL_Agent_Ne(FrozenLake_Agent, CbMCTS_Agent_Ne):
    """
    ## Description
    An implementation of CB-MCTS agent for frozen lake problem with no entropy.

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
        env (FrozenLake): model of the frozen lake.
        logger (logging): logger file for debugging.
    """
    def __init__(self, initial_state: float, initial_actions: list, initial_position: list, i: int, n_agents: int, alpha: float, c_p: float, gamma:float, budget: float, planning_time: float, N_components: int, N_com_every: int, env:FrozenLake, N_evaluate:int, N_traj:int, logger: any = None):
        FrozenLake_Agent.__init__(self, N_evaluate, N_traj, env)
        CbMCTS_Agent_Ne.__init__(self, initial_state, initial_actions, initial_position, i, n_agents, alpha, c_p, gamma, budget, planning_time, N_components, N_com_every, logger)


class CB_FL_Agent_Global(FrozenLake_Agent, CbMCTS_Agent):
    """
    ## Description
    An implementation of CB-MCTS agent for frozen lake problem without marginal contribution.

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
        env (FrozenLake): model of the frozen lake.
        logger (logging): logger file for debugging.
    """
    def __init__(self, initial_state: float, initial_actions: list, initial_position: list, i: int, n_agents: int, alpha: float, c_p: float, gamma:float, budget: float, planning_time: float, N_components: int, N_com_every: int, env:FrozenLake, N_evaluate:int, N_traj, logger: any = None):
        FrozenLake_Agent.__init__(self, N_evaluate, N_traj, env)
        CbMCTS_Agent.__init__(self, initial_state, initial_actions, initial_position, i, n_agents, alpha, c_p, gamma, budget, planning_time, N_components, N_com_every, logger)

    def f_score(self, action_history):
        '''Utility is the global reward.'''
        # Update the agent's action choice.
        joint_policy = deepcopy(self.best_response)
        joint_policy.update({self.index: action_history})
        return self.f_reward(joint_policy)


class CB_FL_Agent_Ind(FrozenLake_Agent, CbMCTS_Agent):
    """
    ## Description
    An abstract implementation for independent agent in frozen lake problem without coordination.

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
        env (FrozenLake): model of the frozen lake.
        logger (logging): logger file for debugging.
    """
    def __init__(self, initial_state: float, initial_actions: list, initial_position: list, i: int, n_agents: int, alpha: float, c_p: float, budget: float, planning_time: float, env:FrozenLake, N_evaluate:int, N_traj:int, logger: any = None):
        gamma = 1
        N_components = 0
        N_com_every = 0
        FrozenLake_Agent.__init__(self, N_evaluate, N_traj, env)
        CbMCTS_Agent.__init__(self, initial_state, initial_actions, initial_position, i, n_agents, alpha, c_p, gamma, budget, planning_time, N_components, N_com_every, logger)

    def planning(self):
        '''Planning method.'''
        # Planning start.
        stop = False
        while not stop:
            # Rollout some simulations.
            self.iter += 1
            # Grow the tree search.
            _, rollout_path = self.f_growTree()
            self.rollout_history.append(rollout_path)
            # Evaluate the policies.
            if (self.iter%self.N_evaluate) == 0:
                self.compress_tree(1)
                for _ in range(self.N_traj):
                    self.sampling_policy.append(self.get_actions_sequence())
                    self.max_policy.append(self.get_best_nodes_sequence())
            # Stop planning.
            if self.iter >= self.planning_time:
                stop = True

