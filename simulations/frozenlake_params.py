"""
Frozen Lake params search.
Author: Nhat Nguyen (School of Computer Science - University of Adelaide)

"""


import sys; sys.path.append("../")
from envs.frozenlake import FrozenLake
from agent.gridworlds.FrozenLake_Agent import Dec_FL_Agent, CB_FL_Agent, CB_FL_Agent_Ne, CB_FL_Agent_Global, CB_FL_Agent_Ind
from agent.algos.Cen_Agent import CAR_FL_Agent
from copy import deepcopy
import numpy as np
import pandas as pd
import shared_info
import argparse
import os


if __name__ == '__main__':
    # Parsing the input options.
    parser = argparse.ArgumentParser(description="Perform parameters search for the Frozen Lake problem")
    parser.add_argument("-m", "--mode", help="Agent mode", choices=['d', 'ar', 'ne-ar', 'global', 'ind', 'car'], required=True)
    parser.add_argument("-g", "--gamma", help="Discount factor", default=0.7)
    parser.add_argument("-a", "--alpha", help="Search temp", default=0.01)
    parser.add_argument("-c", "--cp", help="Exploration bias", default=0.5)
    args = parser.parse_args()

    # Number of trials.
    n_trials = 10
    # Number of agents.
    n_agents = 2
    # Planning iteration.
    planning = 100000
    # Trajectories and iterations per evaluation.
    N_evaluate = 250
    N_traj = 1

    # Params for testing.
    gamma = float(args.gamma)   # [0.6, 0.7, 0.9, 0.99]
    epsilon = float(args.cp)    # [0.5, 1, 10, 100]
    alpha = float(args.alpha)   # [0.01, 0.1, 1, 10]

    # Dataframe to store values.
    df_sample = pd.DataFrame()
    if args.mode == 'd':
        folder = "{}-gamma={}-epsilon={}".format(args.mode, args.gamma, args.cp)
    elif args.mode == 'ind' or args.mode == 'car':
        folder = "{}-alpha={}-epsilon={}".format(args.mode, args.alpha, args.cp)
    else:
        folder = "{}-gamma={}-epsilon={}-alpha={}".format(args.mode, args.gamma, args.cp, args.alpha)
    directory = os.path.join("../../Data/frozenlake", folder)
    if not os.path.isdir(directory):
        try:
            os.mkdir(directory)
        except:
            pass

    # Generate environment.
    desc = []
    with open("../../Data/frozenlake/config/desc0.txt", 'r') as file:
        for line in file:
            desc.append(line[:-1])
    env = FrozenLake(desc=desc)

    # Perform simulations.
    for trial in range(n_trials):
        print('{}/{}'.format(trial+1, n_trials))

        # Centralised planning
        if args.mode == "car":
            actions_to_try = dict()
            for i in range(n_agents):
                actions_to_try[i] = [1, 3]
            # Create centralised planner.
            robot = CAR_FL_Agent(initial_state=np.nan, actions_to_try=actions_to_try, n_agents=n_agents, c_p=epsilon, budget=100, alpha=alpha, planning_time=planning, N_evaluate=N_evaluate, env=deepcopy(env))
            robot.planning()
        # Distributed planning.
        else:
            # Create agents.
            robots = list()
            for i in range(n_agents):
                if args.mode == 'd':
                    robots.append(Dec_FL_Agent(initial_state=np.nan, initial_actions=[1, 3], initial_position=[0, 0], i=i, n_agents=n_agents, gamma=gamma, c_p=epsilon, budget=100, planning_time=planning, N_components=10, N_com_every=10, env=deepcopy(env), N_evaluate=N_evaluate, N_traj=N_traj))
                elif args.mode == 'ar':
                    robots.append(CB_FL_Agent(initial_state=np.nan, initial_actions=[1, 3], initial_position=[0, 0], i=i, n_agents=n_agents, alpha=alpha, c_p=epsilon, gamma=gamma, budget=100, planning_time=planning, N_components=10, N_com_every=10, env=deepcopy(env), N_evaluate=N_evaluate, N_traj=N_traj))
                elif args.mode == 'ne-ar':
                    robots.append(CB_FL_Agent_Ne(initial_state=np.nan, initial_actions=[1, 3], initial_position=[0, 0], i=i, n_agents=n_agents, alpha=alpha, c_p=epsilon, gamma=gamma, budget=100, planning_time=planning, N_components=10, N_com_every=10, env=deepcopy(env), N_evaluate=N_evaluate, N_traj=N_traj))
                elif args.mode == 'global':
                    robots.append(CB_FL_Agent_Global(initial_state=np.nan, initial_actions=[1, 3], initial_position=[0, 0], i=i, n_agents=n_agents, alpha=alpha, c_p=epsilon, gamma=gamma, budget=100, planning_time=planning, N_components=10, N_com_every=10, env=deepcopy(env), N_evaluate=N_evaluate, N_traj=N_traj))
                elif args.mode == 'ind':
                    robots.append(CB_FL_Agent_Ind(initial_state=np.nan, initial_actions=[1, 3], initial_position=[0, 0], i=i, n_agents=n_agents, alpha=alpha, c_p=epsilon, budget=100, planning_time=planning, N_components=10, N_com_every=10, env=deepcopy(env), N_evaluate=N_evaluate, N_traj=N_traj))
            # Set up shared information.
            shared_info.init()
            for robot in robots:
                shared_info.global_pos[robot.index] = deepcopy(robot.position)
                shared_info.global_distribution[robot.index] = deepcopy(robot.distribution)
                shared_info.joint_path[robot.index] = list()
            # Parallel planning and execution.
            for robot in robots:
                robot.start()
            for robot in robots:
                robot.join()

        # Evaluate policies
        score = []
        sampling_policy = list()
        if args.mode == "car":
            for p in robot.sampling_policy:
                sampling_policy.append(p)
                score.append(robot.f_score(p))
        else:
            n_policies = len(robots[0].sampling_policy)
            for i in range(n_policies):
                policies = dict()
                for robot in robots:
                    policies[robot.index] = robot.sampling_policy[i]
                sampling_policy.append(policies)
            for p in sampling_policy:
                score.append(robot.f_reward(p))
        df_sample = pd.concat([df_sample, pd.DataFrame(data={'iter': [i*N_evaluate for i in range(1, int(planning/N_evaluate)+1)], 'score': score})], ignore_index=True)

        # Store rollout and scores for analytics.
        pd.DataFrame(data=sampling_policy).to_csv("{}/{}{}.csv".format(directory, args.mode, trial), index=False)
        df_sample.sort_values(['iter'], inplace=True)
        df_sample.to_csv("{}/{}_score.csv".format(directory, args.mode), index=False)

