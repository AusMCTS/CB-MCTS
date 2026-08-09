"""
Frozen Lake problem simulation.
Author: Nhat Nguyen (School of Computer Science - University of Adelaide)

"""


import sys; sys.path.append("../")
from envs.frozenlake import FrozenLake, generate_random_map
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
    parser = argparse.ArgumentParser(description="Simulate the Frozen Lake problem")
    parser.add_argument("-m", "--mode", help="Agent mode", choices=['d', 'ar', 'ne-ar', 'global', 'ind', 'car'], required=True)
    parser.add_argument("-a", "--agent", help="Number of agent", default=2)
    parser.add_argument("-n", "--new_desc", help="Generate new desc", action='store_true', default=False)
    parser.add_argument("-f", "--folder", help="Folder desc", required=True)
    args = parser.parse_args()

    # Number of trials.
    n_trials = 10
    # Number of agents.
    n_agents = int(args.agent)
    planning = 100000
    N_evaluate = 250
    N_traj = 1

    # Dataframe to store values.
    df_sample = pd.DataFrame()

    directory = os.path.join("../../Data/frozenlake", args.folder)
    if not os.path.isdir(directory):
        try:
            os.mkdir(directory)
        except:
            pass

    if args.new_desc:
        # Generate new environment.
        env = FrozenLake(desc=generate_random_map(size=[8, 12], n_goals=n_agents))
    else:
        # Read from file.
        desc = []
        with open("../../Data/frozenlake/config/{}.txt".format(args.folder), 'r') as file:
            for line in file:
                desc.append(line[:-1])
        env = FrozenLake(desc=desc)

    for trial in range(n_trials):
        print('{}/{}'.format(trial+1, n_trials))

        # Centralised planning
        if args.mode == "car":
            actions_to_try = dict()
            for i in range(n_agents):
                actions_to_try[i] = [1, 3]
            # Create centralised planner.
            robot = CAR_FL_Agent(initial_state=np.nan, actions_to_try=actions_to_try, n_agents=n_agents, c_p=0.5, budget=100, alpha=1, planning_time=planning, N_evaluate=N_evaluate, env=deepcopy(env))
            robot.planning()
        # Distributed planning.
        else:
            # Create agents.
            robots = list()
            for i in range(n_agents):
                if args.mode == 'd':
                    robots.append(Dec_FL_Agent(initial_state=np.nan, initial_actions=[1, 3], initial_position=[0, 0], i=i, n_agents=n_agents, gamma=0.99, c_p=100, budget=100, planning_time=planning, N_components=10, N_com_every=10, env=deepcopy(env), N_evaluate=N_evaluate, N_traj=N_traj))
                elif args.mode == 'ar':
                    robots.append(CB_FL_Agent(initial_state=np.nan, initial_actions=[1, 3], initial_position=[0, 0], i=i, n_agents=n_agents, alpha=1, c_p=0.5, gamma=0.9, budget=100, planning_time=planning, N_components=10, N_com_every=10, env=deepcopy(env), N_evaluate=N_evaluate, N_traj=N_traj))
                elif args.mode == 'ne-ar':
                    robots.append(CB_FL_Agent_Ne(initial_state=np.nan, initial_actions=[1, 3], initial_position=[0, 0], i=i, n_agents=n_agents, alpha=1, c_p=100, gamma=0.6, budget=100, planning_time=planning, N_components=10, N_com_every=10, env=deepcopy(env), N_evaluate=N_evaluate, N_traj=N_traj))
                elif args.mode == 'global':
                    robots.append(CB_FL_Agent_Global(initial_state=np.nan, initial_actions=[1, 3], initial_position=[0, 0], i=i, n_agents=n_agents, alpha=1, c_p=0.5, gamma=0.9, budget=100, planning_time=planning, N_components=10, N_com_every=10, env=deepcopy(env), N_evaluate=N_evaluate, N_traj=N_traj))
                elif args.mode == 'ind':
                    robots.append(CB_FL_Agent_Ind(initial_state=np.nan, initial_actions=[1, 3], initial_position=[0, 0], i=i, n_agents=n_agents, alpha=1, c_p=0.5, budget=100, planning_time=planning, N_components=10, N_com_every=10, env=deepcopy(env), N_evaluate=N_evaluate, N_traj=N_traj))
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
        df_sample = pd.concat([df_sample, pd.DataFrame(data={'iter': [i*N_evaluate for i in range(1, int(planning/N_evaluate)+1) for _ in range(N_traj)], 'score': score})], ignore_index=True)

        # Store rollout for analytics.
        pd.DataFrame(data=sampling_policy).to_csv("{}/{}{}.csv".format(directory, args.mode, trial), index=False)
        # Store desc if newly generated.
        if args.new_desc:
            with open("{}/desc{}.txt".format(directory, args.mode), 'w') as file:
                for i in env.desc:
                    file.write("{}\n".format(i.tobytes().decode("utf-8")))
        # Store scores for analytics.
        df_sample.sort_values(['iter'], inplace=True)
        df_sample.to_csv("{}/{}_score.csv".format(directory, args.mode), index=False)

