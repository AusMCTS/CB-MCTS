"""
Oil rig inspection params search.
Author: Nhat Nguyen (School of Computer Science - University of Adelaide)

"""


import sys; sys.path.append("../")
from envs.graph import Graph
from envs.graph_helper import import_oil_graph
from agent.graphs.OilRig_Agent import Dec_OR_Agent, CB_OR_Agent, CB_OR_Agent_Ne, CB_OR_Agent_Global, CB_OR_Agent_Ind
from agent.algos.Cen_Agent import CAR_OR_Agent
from copy import deepcopy
import shared_info
import numpy as np
import logging
import argparse
import os
import csv


if __name__ == '__main__':
    # Parsing the input options.
    parser = argparse.ArgumentParser(description="Perform parameters search for oil rig inspection tasks")
    parser.add_argument("-m", "--mode", help="Agent mode", choices=['d', 'ar', 'near', 'global', 'ind', 'car'], required=True)
    parser.add_argument("-v", "--verbose", help="Print details", action='store_true', default=False)
    parser.add_argument("-g", "--gamma", help="Discount factor", default=0.8)
    parser.add_argument("-a", "--alpha", help="Search temp", default=1)
    parser.add_argument("-c", "--cp", help="Exploration bias", default=1)
    parser.add_argument("-f", "--folder", help="Folder name", default=None)
    args = parser.parse_args()

    # Params for testing.
    gamma = float(args.gamma)   # [0.6, 0.7, 0.8, 0.9]
    epsilon = float(args.cp)    # [0.5, 1, 10, 100]
    alpha = float(args.alpha)   # [0.01, 0.1, 1, 10]

    # System parameters.
    xL = 0                                           # min of the x-axis.
    xH = 200                                         # max of the x-axis.
    yL = 0                                           # min of the y-axis.
    yH = 100                                         # max of the y-axis.
    obsMask=np.array([[1,1,1,1,1,1,1,1],
                    [0,1,1,1,1,1,1,1],
                    [0,0,0,1,1,1,1,0],
                    [0,0,0,0,0,0,0,0],
                    [0,0,0,0,0,0,0,0],
                    [0,0,0,0,0,0,0,0],
                    [0,0,0,0,0,0,0,0]])
    agents = [100, 70]                                # agent starting position.
    reward_radius = 2.5                               # reward disk radius (km).
    n_rewards = 200                                   # number of rewards.

    # Parse the motion graph files.
    G = Graph(xL, xH, yL, yH, reward_radius, obsMask)
    G.add_node(agents[0], agents[1])
    G, locs = import_oil_graph(G, n_rewards)
    rewards = np.genfromtxt('../../Data/oilrig/config/rewards0.csv', delimiter=',')
    G.reset_reward(n_rewards=len(rewards))
    G.add_reward(rewards)

    # Fixed parameters.
    N_trials = 10
    N_components = 10                                 # number of components to be communicated.
    N_comms_every = 10                                # period of tree compression.
    budget = 200                                      # km.
    planning_time = 100                               # (iters).
    n_agents = 3                                      # number of agents.
    obs_range = 200                                   # observation range (km).

    # Directory to store values.
    scores = np.array(np.zeros([1, N_trials]))
    if args.folder:
        folder = args.folder
    else:
        if args.mode == 'd':
            folder = "d-gamma={}-epsilon={}".format(args.gamma, args.cp)
        elif args.mode == 'ind' or args.mode == 'car':
            folder = "{}-alpha={}-epsilon={}".format(args.mode, args.alpha, args.cp)
        else:
            folder = "{}-gamma={}-epsilon={}-alpha={}".format(args.mode, args.gamma, args.cp, args.alpha)
    directory = os.path.join("../../Data/oilrig/", folder)
    if not os.path.isdir(directory):
        try:
            os.mkdir(directory)
        except:
            pass

    if args.verbose:
        # Log file for printing output.
        print_output = logging.getLogger('print_output')
        print_output.setLevel(logging.INFO)
        formatter = logging.Formatter('%(message)s')
        file_handler = logging.FileHandler('{}/{}.txt'.format(directory, args.mode))
        file_handler.setFormatter(formatter)
        print_output.addHandler(file_handler)
        if args.mode == 'd':
            print_output.info("gamma = {} epsilon = {}".format(args.gamma, args.cp))
            print("gamma = {} epsilon = {}".format(args.gamma, args.cp))
        elif args.mode == 'ind' or args.mode == 'car':
            print_output.info("alpha = {} epsilon = {}".format(args.alpha, args.cp))
            print("alpha = {} epsilon = {}".format(args.alpha, args.cp))
        else:
            print_output.info("gamma = {}, epsilon = {}, alpha = {}".format(args.gamma, args.cp, args.alpha))
            print("gamma = {}, epsilon = {}, alpha = {}".format(args.gamma, args.cp, args.alpha))
    else:
        print_output = None

    # Start simulation.
    for trial in range(N_trials):
        if args.verbose:
            print("Trial {}/{}".format(trial+1, N_trials))
            print_output.info("Trial {}/{}".format(trial+1, N_trials))

        # Initial available actions.
        initial_actions = []
        for j in range(len(G.edges_list)):
            if G.edges_list[j][0] == 0:
                initial_actions.append(j)

        # Centralised planning
        if args.mode == "car":
            actions_to_try = dict()
            for i in range(n_agents):
                actions_to_try[i] = deepcopy(initial_actions)
            # Create centralised planner.
            robot = CAR_OR_Agent(initial_state=np.nan, actions_to_try=actions_to_try, n_agents=n_agents, c_p=epsilon, budget=budget, planning_time=3000, alpha=alpha, env=deepcopy(G), n_rewards=n_rewards)
            robot.planning()
        # Distributed planning.
        else:
            # Create robots.
            robots = list()
            for i in range(n_agents):
                if args.mode == "d":
                    robots.append(Dec_OR_Agent(initial_state=np.nan, initial_actions=deepcopy(initial_actions), initial_position=deepcopy(agents), i=i, n_agents=n_agents, gamma=gamma, c_p=epsilon, budget=budget, planning_time=planning_time, N_components=N_components, N_com_every=N_comms_every, env=deepcopy(G), observing_range=obs_range, rewards=deepcopy(rewards), locs=deepcopy(locs), logger=print_output))
                elif args.mode == "ar":
                    robots.append(CB_OR_Agent(initial_state=np.nan, initial_actions=deepcopy(initial_actions), initial_position=deepcopy(agents), i=i, n_agents=n_agents, gamma=gamma, c_p=epsilon, alpha=alpha, budget=budget, planning_time=planning_time, N_components=N_components, N_com_every=N_comms_every, env=deepcopy(G), observing_range=obs_range, rewards=deepcopy(rewards), locs=deepcopy(locs), logger=print_output))
                elif args.mode == "near":
                    robots.append(CB_OR_Agent_Ne(initial_state=np.nan, initial_actions=deepcopy(initial_actions), initial_position=deepcopy(agents), i=i, n_agents=n_agents, gamma=gamma, c_p=epsilon, alpha=alpha, budget=budget, planning_time=planning_time, N_components=N_components, N_com_every=N_comms_every, env=deepcopy(G), observing_range=obs_range, rewards=deepcopy(rewards), locs=deepcopy(locs), logger=print_output))
                elif args.mode == "global":
                    robots.append(CB_OR_Agent_Global(initial_state=np.nan, initial_actions=deepcopy(initial_actions), initial_position=deepcopy(agents), i=i, n_agents=n_agents, gamma=gamma, c_p=epsilon, alpha=alpha, budget=budget, planning_time=planning_time, N_components=N_components, N_com_every=N_comms_every, env=deepcopy(G), observing_range=obs_range, rewards=deepcopy(rewards), locs=deepcopy(locs), logger=print_output))
                elif args.mode == "ind":
                    robots.append(CB_OR_Agent_Ind(initial_state=np.nan, initial_actions=deepcopy(initial_actions), initial_position=deepcopy(agents), i=i, n_agents=n_agents, c_p=epsilon, alpha=alpha, budget=budget, planning_time=planning_time, N_components=N_components, N_com_every=N_comms_every, env=deepcopy(G), observing_range=obs_range, rewards=deepcopy(rewards), locs=deepcopy(locs), logger=print_output))
            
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

        # Save values for analytics.
        final_paths = dict()
        if args.mode == "car":
            for idx in range(n_agents):
                final_paths[idx] = robot.tree.data.at[0, 'best_rollout_path'][idx]
                while G.evaluate_traj_cost(final_paths[idx]) > budget:
                    final_paths[idx].pop()
        else:
            for idx in shared_info.joint_path.keys():
                final_paths[idx] = shared_info.joint_path[idx]
        score = sum(G.evaluate_traj_reward(final_paths))/n_rewards
        if args.verbose:
            for path in final_paths.values():
                print(path)
            print(score)
        scores[0][trial] = score
        np.savetxt("{}/{}_score.csv".format(directory, args.mode), scores, delimiter=",")
        with open("{}/{}{}.csv".format(directory, args.mode, trial+1), "w", newline='') as f:
            write = csv.writer(f)
            for path in final_paths.values():
                write.writerow([path])

