# Adversarial MCTS - agent/

This directory contains all of the implementations of standard agents.

## algos/

Contains the abstract `Base_Agent` class for decentralised tree search and different algorithmatic implementations:
  1. Dec-MCTS
  2. BTS
  3. DENTS
  4. CB-MCTS

## graphs/

Contains the implementations of agent classes for graph-based problems:
  - `Graph_Agent`: abstract agent class graph problems
  - `DataCollection_Agent`: agent implementation for data collection problem
  - `OilRig_Agent`: agent implementation for oil rigs inspection problem

## gridworlds/

Contains the implementations of agent classes for grid-world-based problems:
  - `GridWorld_Agent`: abstract agent class grid world problems
  - `DChain_Agent`: agent implementation for D-chain problem
  - `FrozenLake_Agent`: agent implementation for Frozen Lake problem