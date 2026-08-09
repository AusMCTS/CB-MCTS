"""
D-chain problem simulation.
Author: Nhat Nguyen (School of Computer Science - University of Adelaide)

"""


import sys; sys.path.append("../")
from agent.gridworlds.DChain_Agent import Dec_DChain_Agent, BTS_DChain_Agent, DENTS_DChain_Agent, CB_DChain_Agent, CB_DChain_Agent_Ne
from envs.dchain import DChain
from copy import deepcopy
import shared_info
import numpy as np
import pandas as pd
import argparse
import os


if __name__ == '__main__':

    # Parsing the input options.
    parser = argparse.ArgumentParser(description="Simulate the D-chain problem")
    parser.add_argument("-m", "--mode", help="Agent mode", choices=['b', 'd', 'den', 'ar', 'near'], required=True)
    parser.add_argument("-a", "--agent", help="Number of agent", default=2)
    parser.add_argument("-b", "--branch", help="Tree branch", default=2)
    parser.add_argument("-d", "--depth", help="Tree depth", default=10)
    parser.add_argument("-p", "--ar", help="Gamma for AR", default=0.99)
    parser.add_argument("-f", "--folder", help="Folder name", default="../../Data")
    args = parser.parse_args()

    # Number of trials.
    n_trial = 10
    # Number of planning iters.
    n_iters = 10000
    # Number of trajectories and iters per test.
    N_evaluate = 100
    N_traj = 1
    # Number of agents.
    n_agents = int(args.agent)
    # Depth of tree.
    depth = int(args.depth)
    # Branch per depth.
    branch = int(args.branch)
    # Tree.
    env = DChain(depth=depth, branch=branch)

    # Dataframe to store values.
    df_sample = pd.DataFrame()
    df_max = pd.DataFrame()

    # Values to tested.
    epsilon = [0.5, 1, 10, 20]
    if args.mode == 'd':
        # Gamma of Dec-MCTS.
        param = [0.7, 0.9, 0.95, 0.99]
        param_name = 'gamma'
    else:
        # Alpha of BTS and DENTS.
        param = [0.01, 0.1, 0.5, 1]
        param_name = 'alpha'

    directory = os.path.join("../../Data/", args.folder)
    if not os.path.isdir(directory):
        try:
            os.mkdir(directory)
        except:
            pass

    for g in param:
        for e in epsilon:
            for _ in range(n_trial):
                shared_info.init()
                robots = list()
                # Create agents.
                for i in range(n_agents):
                    if args.mode == 'd':
                        robots.append(Dec_DChain_Agent(initial_state=np.nan, initial_actions=[i for i in range(env.action_space)], initial_position=[0, 0], i=i, n_agents=n_agents, gamma=g, c_p=e, budget=env.max_depth, planning_time=n_iters, N_components=10, N_com_every=10, env=deepcopy(env), N_evaluate=N_evaluate, N_traj=N_traj))
                    elif args.mode == 'b':
                        robots.append(BTS_DChain_Agent(initial_state=np.nan, initial_actions=[i for i in range(env.action_space)], initial_position=[0, 0], i=i, n_agents=n_agents, alpha=g, c_p=e, budget=env.max_depth, planning_time=n_iters, N_components=10, N_com_every=10, env=deepcopy(env), N_evaluate=N_evaluate, N_traj=N_traj))
                    elif args.mode == 'den':
                        robots.append(DENTS_DChain_Agent(initial_state=np.nan, initial_actions=[i for i in range(env.action_space)], initial_position=[0, 0], i=i, n_agents=n_agents, alpha=g, c_p=e, budget=env.max_depth, planning_time=n_iters, N_components=10, N_com_every=10, env=deepcopy(env), N_evaluate=N_evaluate, N_traj=N_traj))
                    elif args.mode == 'ar':
                        robots.append(CB_DChain_Agent(initial_state=np.nan, initial_actions=[i for i in range(env.action_space)], initial_position=[0, 0], i=i, n_agents=n_agents, alpha=g, c_p=e, gamma=float(args.ar), budget=env.max_depth, planning_time=n_iters, N_components=10, N_com_every=10, env=deepcopy(env), N_evaluate=N_evaluate, N_traj=N_traj))
                    elif args.mode == 'near':
                        robots.append(CB_DChain_Agent_Ne(initial_state=np.nan, initial_actions=[i for i in range(env.action_space)], initial_position=[0, 0], i=i, n_agents=n_agents, alpha=g, c_p=e, gamma=float(args.ar), budget=env.max_depth, planning_time=n_iters, N_components=10, N_com_every=10, env=deepcopy(env), N_evaluate=N_evaluate, N_traj=N_traj))

                for robot in robots:
                    shared_info.global_pos[robot.index] = deepcopy(robot.position)
                    shared_info.global_distribution[robot.index] = deepcopy(robot.distribution)
                    shared_info.joint_path[robot.index] = list()

                # Distributed planning.
                for robot in robots:
                    robot.start()
                for robot in robots:
                    robot.join()

                # Get data.
                n_policies = len(robots[0].max_policy)
                x = [i*N_evaluate for i in range(1 ,n_policies+1)]
                optimal = env.get_optimal(n_agents)

                # Sampling policy.
                sampling_policy = list()
                for i in range(n_policies):
                    policies = dict()
                    for robot in robots:
                        policies[robot.index] = robot.sampling_policy[i]
                    sampling_policy.append(policies)

                # Max policy.
                max_policy = list()
                for i in range(n_policies):
                    policies = dict()
                    for robot in robots:
                        policies[robot.index] = robot.max_policy[i]   
                    max_policy.append(policies)

                score = []
                for p in sampling_policy:
                    score.append(robot.f_reward(p)*env.max_reward/optimal)
                df_sample = pd.concat([df_sample, pd.DataFrame(data={'iter': x, 'c_p': [e for _ in range(n_policies)], '{}'.format(param_name): [g for _ in range(n_policies)], 'score': score})], ignore_index=True)
                score = []
                for p in max_policy:
                    score.append(robot.f_reward(p)*env.max_reward/optimal)
                df_max = pd.concat([df_max, pd.DataFrame(data={'iter': x, 'c_p': [e for _ in range(n_policies)], '{}'.format(param_name): [g for _ in range(n_policies)], 'score': score})], ignore_index=True)

            df_sample.sort_values(['iter', 'c_p', '{}'.format(param_name)], inplace=True)
            df_max.sort_values(['iter', 'c_p', '{}'.format(param_name)], inplace=True)
            df_sample.to_csv("{}/{}{}{}s{}.csv".format(args.folder, depth, args.mode, n_agents, branch), index=False)
            df_max.to_csv("{}/{}{}{}m{}.csv".format(args.folder, depth, args.mode, n_agents, branch), index=False)

